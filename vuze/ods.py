"""Depth-based omnidirectional stereo (ODS) rendering.

For each output pixel and eye, the ray starts on the viewing circle (radius IPD/2, in the output
frame, so levelling/aiming keeps the eyes horizontal for the viewer) and travels in the pixel's
direction. It is intersected with the fused 360 range panorama, and the resulting 3D point is looked
up in the source cameras whose centres lie closest to that ray. With correct depth every camera
agrees; with imperfect depth the nearest-camera choice keeps the error small.

For level, axis-aligned VR180, native_pair can keep each physical eye in the
centre of the view and move the ray origin to the ODS circle towards the edges.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from .gpu import DEV, TILE_H, TILE_W, View, project_dirs, to_grid
from .rig import Rig


def _smoothstep(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _seam_switch(weight: torch.Tensor, radius: int) -> torch.Tensor:
    """Feather over a few output pixels when aligned views disagree.

    A fixed 40–60% interval can span 75 pixels where the cameras' weights
    change slowly. Estimate the local change over the feather diameter and
    shrink that interval on broad seams. Keep steeper transitions intact.
    """
    x = weight[None, None]
    high = F.max_pool2d(x, 2 * radius + 1, 1, radius)
    low = -F.max_pool2d(-x, 2 * radius + 1, 1, radius)
    half = ((high - low)[0, 0] * 0.5).clamp(1e-3, 0.1)
    return _smoothstep(0.5 - half, 0.5 + half, weight)


class OdsRenderer:
    FOOT_CELL = 16
    # Preserve the middle third of an aligned VR180 view. Finish changing viewpoint
    # before the short side of a Vuze sensor runs out (roughly 57 degrees).
    PAIR_CORE = math.radians(30)
    PAIR_OUTER = math.radians(52)

    def __init__(self, rig: Rig, width: int, height: int, view: View = View(),
                 lon_range=(-math.pi, math.pi), ipd_mm: float = 64.0, sigma_mm: float = 18.0,
                 pole_fade=(50.0, 85.0), chunk_rows: int = 1024, occlusion: bool = True,
                 native_pair: bool = False):
        self.rig, self.width, self.height = rig, width, height
        self.occlusion = occlusion
        self.used: set[int] = set()        # cameras that contributed to any render so far
        self.used_frac: dict[int, float] = {}   # camera -> largest share of output pixels it weighted > 5%
        self._wcount: dict = {}                  # (pass, camera) -> pixel count this render (GPU tensors)
        # set to {} to record, per camera, which of its stream pixels any render samples with real weight:
        # a coarse map of FOOT_CELL-pixel cells (for cropping a video-SR pre-pass to what is used)
        self.footprint: dict[int, torch.Tensor] | None = None
        self.lowfreq_blend = os.environ.get("VUZE_LOWFREQ", "1") == "1"
        self.quality_k = float(os.environ.get("VUZE_QK", "3"))
        self.consensus_tau = float(os.environ.get("VUZE_CONSENSUS", "0.12"))
        # off-axis falloff: lens sharpness and colour fall off strongly towards the fisheye edge
        tf = os.environ.get("VUZE_THETA", "60,90").split(",")
        self.theta_fade = (math.radians(float(tf[0])), math.radians(float(tf[1])))
        self.sigma, self.chunk = sigma_mm, chunk_rows
        lon0, lon1 = lon_range
        self.wrap = math.isclose(lon1 - lon0, 2 * math.pi)
        lon = lon0 + (torch.arange(width, device=DEV, dtype=torch.float32) + 0.5) / width * (lon1 - lon0)
        lat = math.pi / 2 - (torch.arange(height, device=DEV, dtype=torch.float32) + 0.5) / height * math.pi
        self.lon, self.lat = lon, lat
        self.M = torch.as_tensor(view.matrix(), device=DEV, dtype=torch.float32)
        self.r = ipd_mm / 2
        self.fade = (math.radians(pole_fade[0]), math.radians(pole_fade[1]))
        self.centres = torch.stack([torch.as_tensor(c.C, device=DEV, dtype=torch.float32) for c in rig.cams])
        self.pair = None
        if (native_pair and ipd_mm > 0 and (lon0, lon1) == (-math.pi / 2, math.pi / 2)
                and view.yaw % 90 == 0 and view.pitch == view.roll == 0):
            # Pair axes in camera index order are 0, -90, 180, +90. Odd = left.
            right = 2 * (round(-view.yaw / 90) % 4)
            self.pair = {"L": right + 1, "R": right}

    def _regions(self):
        """Split out the direct rectangle so it needs neither ray marching nor a second SR pass.
        Use the actual axes, also when lens_regions subsamples this renderer for a video pre-pass.
        """
        if self.pair is None:
            bands = [(0, self.height, [(slice(None), False)])]
        else:
            def bounds(axis):
                idx = torch.nonzero(axis.abs() <= self.PAIR_CORE).flatten()
                return (int(idx[0]), int(idx[-1]) + 1) if idx.numel() else (0, 0)

            x0, x1 = bounds(self.lon)
            y0, y1 = bounds(self.lat)
            middle = [(slice(0, x0), False), (slice(x0, x1), True), (slice(x1, self.width), False)]
            bands = [(0, y0, [(slice(None), False)]), (y0, y1, middle), (y1, self.height, [(slice(None), False)])]
        for start, stop, strips in bands:
            for y in range(start, stop, self.chunk):
                for cols, direct in strips:
                    if cols.start is None or cols.start < cols.stop:
                        yield slice(y, min(stop, y + self.chunk)), cols, direct

    def _rays(self, rows: slice, eye: str, cols: slice = slice(None)):
        lat = self.lat[rows][:, None]
        lon = self.lon[cols][None]
        cl = torch.cos(lat)
        d_out = torch.stack([cl * torch.sin(lon), (-torch.sin(lat)).expand_as(cl * lon), cl * torch.cos(lon)], -1)
        right = torch.stack([torch.cos(lon), torch.zeros_like(lon), -torch.sin(lon)], -1).expand_as(d_out)
        r = self.r * (1 - _smoothstep(self.fade[0], self.fade[1], lat.abs()))
        sign = -1.0 if eye == "L" else 1.0
        o_out = right * (sign * r)[..., None]
        return d_out @ self.M.T, o_out @ self.M.T, r.expand(-1, lon.shape[1])

    @torch.no_grad()
    def render(self, streams: list[torch.Tensor], range_pano: torch.Tensor, eye: str, iters: int = 3,
               photometric=None, detail: list[torch.Tensor] | None = None, detail_strength: float = 1.0,
               flow_refine: bool = False, layers=None, test_views=None, seam_history=None) -> torch.Tensor:
        """detail: optional per-stream SR detail layers (any resolution). Share centre-ray
        detail where views agree. Direct and flow-corrected samples use their own aligned detail.
        flow_refine: after the depth warp, align each pair of blended cameras with optical flow and
        morph between them across the overlap (removes residual misalignment from depth errors)."""
        inv = (1000.0 / range_pano.clamp(min=50.0))[None, None]       # inverse range (1/m), (1,1,h,w)
        if self.occlusion:
            self._prepare_occlusion(range_pano)
        H, W = self.height, self.width
        imgs: dict[int, torch.Tensor] = {}
        ws: dict[int, torch.Tensor] = {}
        det = torch.zeros((3, H, W), device=DEV) if detail is not None and detail_strength > 0 else None
        # Keep individual SR residuals for the final flow warp. Half precision is
        # sufficient for the residuals, but coordinates and base colours stay float.
        lens_detail = {} if det is not None and flow_refine else None
        conf = torch.zeros((H, W), device=DEV)      # absolute quality of the best camera per pixel
        self._wcount = {}
        primary = self.pair[eye] if self.pair else None
        extra = detail if det is not None else None
        if primary is not None:
            nx = _smoothstep(self.PAIR_OUTER, self.PAIR_CORE, self.lon.abs())
            ny = _smoothstep(self.PAIR_OUTER, self.PAIR_CORE, self.lat.abs())

        def store_view(ci, rows, cols, img, w, residual):
            if ci not in imgs:
                imgs[ci] = torch.zeros((3, H, W), device=DEV)
                ws[ci] = torch.zeros((H, W), device=DEV)
                if lens_detail is not None:
                    lens_detail[ci] = torch.zeros_like(det, dtype=torch.float16)
            imgs[ci][:, rows, cols] = img
            ws[ci][rows, cols] = w
            if lens_detail is not None:
                lens_detail[ci][:, rows, cols] = residual

        for rows, cols, direct in self._regions():
            # Include the support of both box filters across render chunk boundaries.
            radius = max(2, round(H / 180))
            band = rows
            if layers is not None and not direct:
                halo = 2 * radius + 1   # two neighbourhood votes and the final 3x3 agreement
                band = slice(max(0, rows.start - halo), min(H, rows.stop + halo))
            d, o, _ = self._rays(band, eye, cols)
            if direct:
                cam = self.rig.cams[primary]
                gx, gy, theta, valid = project_dirs(self.rig, cam, d)
                img, w, ext = self._sample_camera(cam, gx, gy, theta, valid, streams, photometric, extra)
                store_view(primary, rows, cols, img, w, ext)
                conf[rows, cols] = valid
                if det is not None:
                    det[:, rows, cols] = ext
                continue
            # Change the origin of a single ray continuously from the physical lens to
            # the ODS eye. Cross-fading two independently projected pictures doubles edges.
            native = None
            if primary is not None:
                native = ny[band, None] * nx[None, cols]
                o = torch.lerp(o, self.centres[primary], native[..., None])
            t = self._intersect(inv, o, d)
            visibility = None
            if layers is not None:
                from .layers import resolve
                inner = slice(rows.start - band.start, rows.stop - band.start)
                def eye_views(points, y, x):
                    # Test only proposed moves, with exactly the weights, colour
                    # calibration and sampling used for this eye in the final pass.
                    rgb = points.new_zeros(len(self.rig.cams), 3, *points.shape[:2])
                    weights = points.new_zeros(len(self.rig.cams), *points.shape[:2])
                    blend = None if native is None else native[y, x]
                    for ci, img, wt, _ in self._samples(streams, points, o[y, x], d[y, x],
                                                       photometric, track=False, primary=primary, native=blend):
                        rgb[ci], weights[ci] = img, wt
                    return rgb, weights

                t, visibility = resolve(layers, test_views, self.rig, self.centres, photometric,
                                        o, d, t, radius, inner, self.wrap, eye_views)
                t, d, o = t[inner], d[inner], o[inner]
                if native is not None:
                    native = native[inner]
            P = o + d * t[..., None]
            shp = P.shape[:2]
            e_num, e_det, e_w = torch.zeros((3,) + shp, device=DEV), torch.zeros((3,) + shp, device=DEV), torch.zeros(shp, device=DEV)
            for ci, img, w, dimg in self._samples(streams, P, o, d, photometric, extra=extra,
                                                  primary=primary, native=native, visibility=visibility):
                store_view(ci, rows, cols, img, w, dimg)
                e_num += img * w; e_w += w
                if dimg is not None:
                    e_det += dimg * w
            conf[rows, cols] = self._emax
            if det is not None:
                # Detail shared by both eyes: from the cameras nearest the *centre* ray through the 3D point,
                # so invented texture is identical in L and R and sits at the right depth. Where the centre
                # view disagrees with what this eye sees (depth edges, where a slightly wrong depth would put
                # the centre cameras on the other side of a silhouette) use this eye's own, aligned detail.
                dc = P / P.norm(dim=-1, keepdim=True)
                c_num, c_det, c_w = torch.zeros((3,) + shp, device=DEV), torch.zeros((3,) + shp, device=DEV), torch.zeros(shp, device=DEV)
                for ci, img, w, dimg in self._samples(streams, P, torch.zeros_like(P), dc, photometric,
                                                      sigma=self.sigma * 0.6, extra=detail, tag="centre",
                                                      visibility=visibility):
                    c_num += img * w; c_det += dimg * w; c_w += w
                ew, cw = e_w.clamp(min=1e-6), c_w.clamp(min=1e-6)
                diff = ((e_num / ew - c_num / cw).abs().amax(0))[None, None]
                diff = F.max_pool2d(diff, 5, 1, 2)[0, 0]                  # be conservative right at the edge
                g = torch.exp(-(diff / 0.035) ** 2)
                if native is not None:
                    g = g * (1 - native)
                det[:, rows, cols] = g * (c_det / cw) + (1 - g) * (e_det / ew)
        if self._wcount:                          # one sync per render
            ks = list(self._wcount)
            vals = torch.stack([self._wcount[k] for k in ks]).tolist()
            for (_, ci), v in zip(ks, vals):
                self.used_frac[ci] = max(self.used_frac.get(ci, 0.0), v / (H * W))
        keys = sorted(imgs)
        if getattr(self, "keep_debug", False):
            self.debug = {**getattr(self, "debug", {}), eye: {"imgs": imgs, "ws": ws}}
        Wst = torch.stack([ws[k] for k in keys])
        num = sum(imgs[k] * ws[k] for k in keys)
        out = num / Wst.sum(0).clamp(min=1e-6)
        del num
        bias = None
        if seam_history is not None:
            from .stability import visibility as track_visibility
            seam_history[eye], bias = track_visibility(seam_history.get(eye), out, keys, Wst, self.wrap)
        if flow_refine and len(keys) > 1:
            # flow alignment only around the horizon band; near the poles every camera converges and
            # textureless ceiling/floor makes flow unreliable
            band = 1 - _smoothstep(math.radians(50), math.radians(65), self.lat.abs())[:, None]
            self._flow_blend(out, keys, imgs, Wst * (band > 0), band, det, lens_detail, bias=bias)
        del lens_detail
        if self.lowfreq_blend and len(keys) > 1:
            correction = self._lowfreq_correction(keys, imgs, Wst)
            if primary is not None:
                # The coarse colour pyramid can straddle the boundary of the
                # direct region. Exclude neighbouring lenses there too.
                correction *= (1 - ny[:, None] * nx[None])
            out += correction
            del correction
        # fill directions no camera sees (nadir under the rig) smoothly from their surroundings
        # Directions seen only by the outermost sensor-edge pixels of a camera (the zenith: the tile crops
        # the image circle there) get dark, purple-fringed colour; fade those into a smooth fill too.
        cover = Wst.sum(0)
        alpha = _smoothstep(0.004, 0.03, conf) * (cover > 1e-4)
        if bool((alpha < 1).any()):
            from .depth import fill_holes
            k = (alpha > 0.5).float()[None, None]
            filled = fill_holes(out[None] * k, k, levels=9)[0]
            out = alpha[None] * out + (1 - alpha[None]) * filled
        if det is not None:
            out = out + detail_strength * det * alpha[None]
        return out.clamp_(0, 1)

    def _lowfreq_correction(self, keys, imgs, Wst, down: int = 8, sigma_deg: float = 6.0):
        """Two-band blending: the low frequencies (colour, brightness, flare) of the cameras are blended
        with much wider transitions than the detail, so lens-to-lens differences the global photometric
        model can't explain (sun glare, local vignetting error) fade out smoothly instead of forming an
        edge. Returns the change to apply to the sharp blend."""
        H, W = Wst.shape[-2:]
        h, w = max(8, H // down), max(8, W // down)
        px_per_deg = w / max(1e-6, math.degrees(float(self.lon[-1] - self.lon[0])))
        sig = max(1.0, sigma_deg * px_per_deg)
        k = int(3 * sig) | 1
        def blur(x):                                       # separable Gaussian, x (N,C,h,w)
            g = torch.exp(-((torch.arange(k, device=DEV) - k // 2) ** 2) / (2 * sig * sig)); g = g / g.sum()
            C = x.shape[1]
            x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k).expand(C, 1, 1, k), groups=C)
            return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1).expand(C, 1, k, 1), groups=C)
        small_w = F.interpolate(Wst[:, None], size=(h, w), mode="area")            # (n,1,h,w)
        cov = (small_w > 1e-4).float()
        small_i = torch.stack([F.interpolate(imgs[kk][None], size=(h, w), mode="area")[0] for kk in keys])  # (n,3,h,w)
        wn = small_w / small_w.sum(0, keepdim=True).clamp(min=1e-6)
        sharp = (wn * small_i).sum(0, keepdim=True)
        # each camera's colour *offset* from the composite, estimated only where the difference is smooth:
        # content differences (parallax around near objects) are high-frequency and are excluded, so a
        # neighbour's view of a person can't bleed in as a soft glow
        d = (small_i - sharp) * cov
        hp = (d - F.avg_pool2d(d, 5, 1, 2)).abs().amax(1, keepdim=True)
        g = torch.exp(-(hp / 0.03) ** 2) * cov * (d.abs().amax(1, keepdim=True) < 0.2).float()
        bias = blur(d * g) / blur(g).clamp(min=1e-3)
        wide_w = blur(small_w) * cov
        wide_n = wide_w / wide_w.sum(0, keepdim=True).clamp(min=1e-6)
        delta = ((wide_n - wn) * bias).sum(0)
        delta = torch.where(small_w.sum(0) > 1e-4, delta, torch.zeros_like(delta))
        return F.interpolate(delta[None], size=(H, W), mode="bilinear", align_corners=False)[0]

    def _flow_blend(self, out, keys, imgs, Wst, band, det, lens_detail,
                    max_side: int = 1024, margin: int = 64, max_flow_px: float = 40.0, bias=None):
        """Refine colour and detail in place, using the same sampling grids and seam."""
        from .depth import flow
        top_v, top_i = Wst.topk(2, dim=0)
        tb_all = top_v[1] / (top_v[0] + top_v[1]).clamp(min=1e-6)
        ring = _ring_neighbours(self.rig)
        H, W = out.shape[-2:]
        for ia in range(len(keys)):
            for ib in range(ia + 1, len(keys)):
                a, b = keys[ia], keys[ib]
                if frozenset((a, b)) not in ring:
                    continue
                zone = (((top_i[0] == ia) & (top_i[1] == ib)) | ((top_i[0] == ib) & (top_i[1] == ia))) & (tb_all > 0.03)
                if zone.sum() < 2000:
                    continue
                ys, xs = torch.nonzero(zone, as_tuple=True)
                y0, y1 = max(0, int(ys.min()) - margin), min(H, int(ys.max()) + margin + 1)
                x0, x1 = max(0, int(xs.min()) - margin), min(W, int(xs.max()) + margin + 1)
                wa, wb = Wst[ia, y0:y1, x0:x1], Wst[ib, y0:y1, x0:x1]
                Ia, Ib = imgs[a][:, y0:y1, x0:x1], imgs[b][:, y0:y1, x0:x1]
                base = out[:, y0:y1, x0:x1]
                Ia_f = torch.where(wa[None] > 0, Ia, torch.where(wb[None] > 0, Ib, base))
                Ib_f = torch.where(wb[None] > 0, Ib, torch.where(wa[None] > 0, Ia, base))
                h, w = y1 - y0, x1 - x0
                f = max(1.0, max(h, w) / max_side)
                sh, sw = max(128, int(round(h / f / 8)) * 8), max(128, int(round(w / f / 8)) * 8)
                A = F.interpolate(Ia_f[None], size=(sh, sw), mode="area")
                B = F.interpolate(Ib_f[None], size=(sh, sw), mode="area")
                fab, fba = flow(torch.cat([A, B]), torch.cat([B, A]))       # a -> b and b -> a
                # forward-backward check: keep the flow only where both directions agree
                gy_s, gx_s = torch.meshgrid(torch.arange(sh, device=DEV, dtype=torch.float32),
                                            torch.arange(sw, device=DEV, dtype=torch.float32), indexing="ij")
                g = torch.stack([(gx_s + fab[0] + 0.5) / sw * 2 - 1, (gy_s + fab[1] + 0.5) / sh * 2 - 1], -1)[None]
                back = F.grid_sample(fba[None], g, mode="bilinear", padding_mode="border", align_corners=False)[0]
                err = (fab + back).norm(dim=0)
                conf = torch.exp(-(err / 1.0) ** 2)
                conf = F.avg_pool2d(conf[None, None], 5, 1, 2)[0, 0]
                fl = torch.nan_to_num(fab * conf[None])
                mag = fl.norm(dim=0, keepdim=True)
                fl = fl * (max_flow_px / f / mag.clamp(min=1e-6)).clamp(max=1.0)
                fl = F.interpolate(fl[None], size=(h, w), mode="bilinear", align_corners=False)[0]
                fl[0] *= w / sw; fl[1] *= h / sh
                tb = (wb / (wa + wb).clamp(min=1e-6))
                if bias is not None:
                    from .stability import seam_weight
                    tb = seam_weight(tb, bias, a, b, x0, y0, W, H)
                gy, gx = torch.meshgrid(torch.arange(h, device=DEV, dtype=torch.float32),
                                        torch.arange(w, device=DEV, dtype=torch.float32), indexing="ij")
                def grid(scale):
                    sx, sy = gx + scale * fl[0], gy + scale * fl[1]
                    return torch.stack([(sx + 0.5) / w * 2 - 1, (sy + 0.5) / h * 2 - 1], -1)[None]

                def warp(img, g):
                    return F.grid_sample(img[None].float(), g, mode="bilinear", padding_mode="border", align_corners=False)[0]

                ga, gb = grid(-tb), grid(1 - tb)
                Iaw, Ibw = warp(Ia_f, ga), warp(Ib_f, gb)
                # Where the aligned cameras still disagree (disocclusion at a silhouette: one sees the person,
                # the other the background behind its edge; flow can't match those) averaging gives a
                # see-through ghost. There, narrow the transition to a short switch at the middle of the
                # overlap instead (each side shows its own, parallax-correct camera).
                mix = tb
                if self.consensus_tau > 0:
                    dis = F.avg_pool2d((Iaw - Ibw).abs().amax(0)[None, None], 7, 1, 3)[0, 0]
                    agree = torch.exp(-(dis / self.consensus_tau) ** 2)
                    switch = _seam_switch(tb, radius=max(1, round(H / 1800)))
                    mix = torch.lerp(switch, tb, agree)
                blended = torch.lerp(Iaw, Ibw, mix[None])
                z = zone[y0:y1, x0:x1]
                # Fade in the correction at the edge of each flow zone.
                strength = z * band[y0:y1] * _smoothstep(0.03, 0.08, tb_all[y0:y1, x0:x1])
                base.lerp_(blended, strength[None])
                if lens_detail is not None:
                    da = warp(lens_detail[a][:, y0:y1, x0:x1], ga)
                    db = warp(lens_detail[b][:, y0:y1, x0:x1], gb)
                    # Keep the stereo-shared detail where the eyes already agree.
                    # Switch to aligned detail if the warp or seam moved the edge.
                    changed = _smoothstep(0.0, 1.0, fl.norm(dim=0))
                    changed = torch.maximum(changed, _smoothstep(0.0, 0.1, (mix - tb).abs()))
                    det[:, y0:y1, x0:x1].lerp_(torch.lerp(da, db, mix[None]), (strength * changed)[None])

    def _intersect(self, inv, o, d, steps: int | None = None, refine: int = 6,
                   t_near: float = 120.0, t_far: float = 60000.0):
        """First surface along o + t*d. March AND bisect in inverse distance.

        Linear bisection spent the same six iterations on the last 4.35–60 m
        interval as on the first 3 mm. Inverse distance bounds the angular error
        instead. The centre guide has no parallax and needs just one lookup.
        """
        if self.r == 0:
            return self._lookup(inv, d).clamp(t_near, t_far)
        u0, u1 = 1.0 / t_near, 1.0 / t_far
        if steps is None:
            # About one panorama texel of horizontal parallax per step at the equator.
            steps = max(40, 1 + math.ceil(self.r * (u0 - u1) * inv.shape[-1] / (2 * math.pi)))
        du = (u0 - u1) / (steps - 1)
        padded = F.pad(inv, (1, 1, 0, 0), mode="circular")

        def behind(v, u):
            # P / t has the same direction as P, and |P / t| = u * range at a hit.
            length = v.norm(dim=-1)
            distance = self._lookup(padded, v / length[..., None], padded=True)
            return length >= distance * u

        # The first crossing wins, including when a ray exits the surface again.
        far = torch.full_like(d[..., 0], u1)
        found = torch.zeros_like(far, dtype=torch.bool)
        for k in range(steps):
            u = u0 - du * k
            hit = ~found & behind(d + o * u, u)
            far = torch.where(hit, u, far)
            found |= hit
            if k % 16 == 15 and bool(found.all()):
                break
        near = torch.where(found, (far + du).clamp(max=u0), far)
        for _ in range(refine):
            mid = 0.5 * (near + far)
            hit = behind(d + o * mid[..., None], mid)
            near = torch.where(hit, near, mid)
            far = torch.where(hit, mid, far)
        return 2.0 / (near + far)

    def _lookup(self, inv, dirs, padded=False):
        # Longitude wraps at the back-facing pair, even in a 180 degree output.
        if not padded:
            inv = F.pad(inv, (1, 1, 0, 0), mode="circular")
        lon = torch.atan2(dirs[..., 0], dirs[..., 2])
        lat = torch.asin((-dirs[..., 1]).clamp(-1, 1))
        scale = (inv.shape[-1] - 2) / (inv.shape[-1] * math.pi)
        g = torch.stack([lon * scale, -lat / (math.pi / 2)], -1)[None]
        v = F.grid_sample(inv, g, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
        return 1000.0 / v.clamp(min=1e-3)

    # -- occlusion: per-camera depth buffers splatted from the range panorama ----------------------
    BUF_DOWN = 4

    def _prepare_occlusion(self, range_pano: torch.Tensor):
        """For every camera, the distance to the nearest surface along each of its pixels (at 1/4 of
        the stream resolution), by z-buffer splatting of the range panorama's 3D points. A camera whose
        view of a point is blocked by something nearer (e.g. a hand in front of that lens) is then
        excluded from blending there, instead of being averaged in as a semi-transparent ghost."""
        if getattr(self, "_occ_src", None) is range_pano:
            return
        h, w = range_pano.shape
        lon = -math.pi + (torch.arange(w, device=DEV, dtype=torch.float32) + 0.5) / w * 2 * math.pi
        lat = math.pi / 2 - (torch.arange(h, device=DEV, dtype=torch.float32) + 0.5) / h * math.pi
        cl = torch.cos(lat)[:, None]
        dirs = torch.stack([cl * torch.sin(lon)[None], (-torch.sin(lat))[:, None].expand(h, w), cl * torch.cos(lon)[None]], -1)
        pts = (dirs * range_pano[..., None]).reshape(-1, 3)
        k = self.BUF_DOWN
        bw, bh = 2 * TILE_W // k, 2 * TILE_H // k
        self._occ = {}
        for cam, C in zip(self.rig.cams, self.centres):
            v = pts - C
            dist = v.norm(dim=-1)
            gx, gy, _, valid = project_dirs(self.rig, cam, v / dist[:, None], margin=1.0)
            ix, iy = (gx / k).long(), (gy / k).long()
            m = (valid > 0) & (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh)
            buf = torch.full((bh * bw,), 1e7, device=DEV)
            buf.scatter_reduce_(0, (iy * bw + ix)[m], dist[m], reduce="amin")
            buf = -F.max_pool2d(-buf.view(1, 1, bh, bw), 3, 1, 1)      # close splat gaps
            self._occ[cam.idx] = buf
        self._occ_src = range_pano

    def _visibility(self, cam, gx, gy, dist):
        buf = getattr(self, "_occ", {}).get(cam.idx)
        if buf is None:
            return torch.ones_like(dist)
        nearest = F.grid_sample(buf, to_grid(gx, gy)[None], mode="nearest", padding_mode="border", align_corners=False)[0, 0]
        rel = (nearest - dist) / dist             # < 0: something nearer than the point is in the way
        return _smoothstep(-0.25, -0.08, rel)

    def _samples(self, streams, P, o, d, photometric=None, sigma=None, extra=None, track=True, tag="eye",
                 primary=None, native=None, visibility=None):
        """Yield (camera index, colour (3,h,w), weight (h,w), extra colour or None) for every camera that
        contributes; extra: optional second set of per-stream images (SR detail) sampled at the same points.
        Weights favour cameras whose centre lies close to the eye ray (little parallax error). Distances are
        taken relative to the closest camera that actually sees the point (in its image circle, not
        occluded), so coverage never vanishes just because the ideal camera can't see it."""
        sig = sigma or self.sigma
        geo = []
        for cam, C in zip(self.rig.cams, self.centres):
            v = C - o
            perp = (v - (v * d).sum(-1, keepdim=True) * d).norm(dim=-1)
            ray = P - C
            rn = ray.norm(dim=-1)
            gx, gy, theta, valid, edge = project_dirs(self.rig, cam, ray / rn[..., None], with_edge=True)
            q = torch.maximum(_smoothstep(self.theta_fade[1], self.theta_fade[0], theta) ** 2,
                              0.02 * _smoothstep(math.radians(103), math.radians(92), theta))   # last resort near the poles
            e = valid * q * _smoothstep(0.0, 40.0, edge)
            geo.append((cam, perp, gx, gy, theta, e, rn))
        # which cameras see this strip at all: one GPU->CPU sync for all of them, not one each
        seen = torch.stack([g[5].amax() for g in geo]).tolist()
        cand = []
        for (cam, perp, gx, gy, theta, e, rn), m in zip(geo, seen):
            if m < 1e-4:
                continue
            e0 = e
            e = e * (0.002 + 0.998 * self._visibility(cam, gx, gy, rn))   # occluded cameras: last resort only
            cand.append((cam, perp, gx, gy, theta, e, e0))
        del geo
        if not cand:
            self._emax = torch.zeros(P.shape[:2], device=DEV)
            return
        self._emax = torch.stack([c[-1] for c in cand]).amax(0)      # quality ignoring occlusion
        # cost = squared ray distance - k sigma^2 log(quality): weights are exp(-(cost - best)/sigma^2), i.e.
        # quality^k x proximity, scaled so the best camera always has weight 1. Continuous everywhere (no
        # switching seams) and never vanishing while any camera sees the point. k=3: a camera looking at a
        # point from the edge of its fisheye loses even if its ray is closer - the edges see things right
        # next to the rig (tent straps, the operator) that the depth can't know about, and are softer.
        s2 = sig * sig
        qk = self.quality_k * self.sigma * self.sigma
        costs = [perp * perp - qk * torch.log(e.clamp(min=1e-8)) for _, perp, *_r, e, _e0 in cand]
        best = torch.stack(costs).amin(0)
        wts = [torch.exp(-((cost - best) / s2).clamp(max=60)) * (c[5] > 0) for c, cost in zip(cand, costs)]
        if visibility is not None:
            # Attenuate only, so unseen lenses never gain coverage or need extra SR tiles.
            y, x, factors = visibility
            for c, w in zip(cand, wts):
                w[y, x] *= factors[c[0].idx]
        if native is not None:
            # At the inner boundary only the eye's own lens may contribute, even in
            # clipped highlights. Return to normal camera selection at the outer edge.
            wts = [w if c[0].idx == primary else w * (1 - native) for c, w in zip(cand, wts)]
        wmax = torch.stack([w.amax() for w in wts]).tolist()                # again one sync for all
        for (cam, perp, gx, gy, theta, e, _e0), w, m in zip(cand, wts, wmax):
            if m < 1e-4:
                continue
            yield cam.idx, *self._sample_camera(cam, gx, gy, theta, w, streams, photometric, extra, track, tag)

    def _sample_camera(self, cam, gx, gy, theta, w, streams, photometric, extra, track=True, tag="eye"):
        """Shared by direct and depth-projected rays, including SR crop and usage tracking."""
        if self.footprint is not None:
            c = self.FOOT_CELL
            m = w > 1e-3
            ix = (gx[m] / c).long().clamp_(0, 2 * TILE_W // c - 1)
            iy = (gy[m] / c).long().clamp_(0, 2 * TILE_H // c - 1)
            g = self.footprint.get(cam.idx)
            if g is None:
                g = self.footprint[cam.idx] = torch.zeros((2 * TILE_H // c, 2 * TILE_W // c), dtype=torch.bool, device=DEV)
            g[iy, ix] = True
        if track:
            self.used.add(cam.idx)
            # share of the output where this camera carries real weight (for choosing which lenses
            # a video-SR pre-pass needs); counted on the GPU, summed over the strips of a render
            k = (tag, cam.idx)
            cnt = (w > 0.05).sum()
            self._wcount[k] = self._wcount[k] + cnt if k in self._wcount else cnt
        grid = to_grid(gx, gy)[None]
        img = F.grid_sample(streams[cam.stream][None], grid, mode="bicubic", padding_mode="border", align_corners=False)[0]
        ext = None
        if extra is not None:
            ext = F.grid_sample(extra[cam.stream][None], grid, mode="bicubic", padding_mode="border", align_corners=False)[0]
        # blown highlights: a clipped pixel says only "at least this bright". Prefer cameras that
        # are not clipped there, and keep clipped areas neutral white instead of tinting them with
        # this camera's colour/vignetting correction.
        clip = _smoothstep(0.90, 0.985, img.amax(0))
        w = w * (1.0 - 0.97 * clip)
        if photometric is not None:
            img, slope = photometric.apply(cam.idx, img, theta.clamp(max=math.radians(100)))
            img = img + clip[None] * (img.amax(0, keepdim=True) - img)
            if ext is not None:
                ext = ext * slope * (1.0 - clip[None])
        keep = w[None] > 0
        img = torch.where(keep, img, torch.zeros_like(img))   # no stray values outside coverage
        if ext is not None:
            ext = torch.where(keep, ext, torch.zeros_like(ext))
        return img, w, ext


def _ring_neighbours(rig: Rig) -> set:
    from .depth import ring_pairs
    return {frozenset(p) for p in ring_pairs(rig)}
