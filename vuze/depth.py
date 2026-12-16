"""Depth for the Vuze ring: 8 virtual stereo pairs (4 real lens pairs + 4 between neighbouring pairs),
epipolar rectification of fisheye views, learned disparity (RAFT), triangulation and fusion into a
360 range panorama measured from the rig centre.

Rectified pair frame: x = baseline (left cam -> right cam), z = pair facing, y = z cross x (down).
Rectified image: rows = psi (rotation about the baseline, i.e. the epipolar plane), cols = beta
(angle out of the plane perpendicular to the baseline). Both cameras share rows, so disparity is
purely horizontal: beta_left - beta_right >= 0.
"""
from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .gpu import DEV, project_dirs, to_grid
from .rig import Rig

MODELS = Path(__file__).resolve().parents[1] / "work" / "models"


@dataclass
class VirtualPair:
    left: int
    right: int
    R: torch.Tensor          # world -> pair frame (3x3)
    CL: torch.Tensor         # left centre (world, mm)
    baseline: float          # mm
    facing_deg: float
    beta_max: float          # half-width (rad) of the rectified image
    psi_max: float
    grid_L: torch.Tensor     # (1,H,W,2) grid into the stream frame of the left cam
    grid_R: torch.Tensor
    valid: torch.Tensor      # (H,W) both cams see this rectified pixel
    valid_R: torch.Tensor    # (1,1,H,W) float: the right cam sees this rectified pixel (for checking matches)
    stream_L: int
    stream_R: int
    beta: torch.Tensor       # (W,)
    psi: torch.Tensor        # (H,)


def ring_pairs(rig: Rig) -> list[tuple[int, int]]:
    """Consecutive cameras around the ring, ordered left->right as seen from outside."""
    az = {c.idx: math.atan2(c.C[0], c.C[2]) for c in rig.cams}
    order = sorted(az, key=az.get)
    return [(order[i], order[(i + 1) % len(order)]) for i in range(len(order))]


def build_pairs(rig: Rig, px_per_deg: float = 6.0) -> list[VirtualPair]:
    pairs = []
    for a, b in ring_pairs(rig):
        ca, cb = rig.cams[a], rig.cams[b]
        CA, CB = np.asarray(ca.C, float), np.asarray(cb.C, float)
        x = CB - CA
        base = float(np.linalg.norm(x)); x /= base
        f = rig.axis_world(ca) + rig.axis_world(cb)
        f -= f.dot(x) * x; f /= np.linalg.norm(f)
        y = np.cross(f, x)
        R = np.stack([x, y, f])
        # usable half-width depends on how far apart the two lens axes are
        sep = math.acos(np.clip(rig.axis_world(ca).dot(rig.axis_world(cb)), -1, 1))
        beta_max = math.radians(84) - sep / 2
        psi_max = math.radians(90)
        W = int(round(math.degrees(2 * beta_max) * px_per_deg / 8)) * 8
        H = int(round(math.degrees(2 * psi_max) * px_per_deg / 8)) * 8
        beta = torch.linspace(-beta_max, beta_max, W, device=DEV, dtype=torch.float64)
        psi = torch.linspace(-psi_max, psi_max, H, device=DEV, dtype=torch.float64)
        P, B = torch.meshgrid(psi, beta, indexing="ij")
        d = torch.stack([torch.sin(B), torch.cos(B) * torch.sin(P), torch.cos(B) * torch.cos(P)], -1)
        dw = d @ torch.as_tensor(R, device=DEV)           # pair -> world (R is orthonormal)
        gxa, gya, _, va = project_dirs(rig, ca, dw)
        gxb, gyb, _, vb = project_dirs(rig, cb, dw)
        pairs.append(VirtualPair(
            left=a, right=b, R=torch.as_tensor(R, device=DEV, dtype=torch.float32),
            CL=torch.as_tensor(CA, device=DEV, dtype=torch.float32), baseline=base,
            facing_deg=math.degrees(math.atan2(f[0], f[2])), beta_max=beta_max, psi_max=psi_max,
            grid_L=to_grid(gxa, gya)[None], grid_R=to_grid(gxb, gyb)[None], valid=(va * vb) > 0,
            valid_R=vb.float()[None, None],
            stream_L=ca.stream, stream_R=cb.stream, beta=beta.float(), psi=psi.float()))
    return pairs


# ----------------------------------------------------------------------------------------------
# disparity
# ----------------------------------------------------------------------------------------------
_RAFT = threading.local()


def raft():
    """RAFT, one instance per thread: the model keeps the correlation pyramid of the current call on the
    module, so two threads (pipelined rendering) must not share one. The weights are small (~20 MB)."""
    m = getattr(_RAFT, "m", None)
    if m is None:
        os.environ.setdefault("TORCH_HOME", str(MODELS / "torch"))
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        m = _RAFT.m = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(DEV).eval()
        # Under autocast the correlation pyramid is built in fp16 but grid_sample (its lookup) runs in fp32,
        # so every one of the 4 levels x `iters` lookups re-converted the whole volume. Converting it once
        # gives bit-identical flow, ~35% faster at depth-pair sizes.
        cb = m.corr_block
        build = cb.build_pyramid

        def build_pyramid(fmap1, fmap2):
            build(fmap1, fmap2)
            cb.corr_pyramid = [c.float() for c in cb.corr_pyramid]
        cb.build_pyramid = build_pyramid
        # torchvision builds the lookup offsets on the CPU and copies them to the GPU on every lookup;
        # a copy from pageable memory waits for the GPU queue to drain, so RAFT never ran ahead of the GPU
        # (48 waits per call: it was CPU-bound even on tiny images). Same offsets, kept on the GPU.
        from torchvision.models.optical_flow._utils import grid_sample as _abs_grid_sample
        side = 2 * cb.radius + 1
        di = torch.linspace(-cb.radius, cb.radius, side)
        delta = torch.stack(torch.meshgrid(di, di, indexing="ij"), dim=-1).to(DEV).view(1, side, side, 2)

        def index_pyramid(centroids_coords):
            b, _, h, w = centroids_coords.shape
            c = centroids_coords.permute(0, 2, 3, 1).reshape(b * h * w, 1, 1, 2)
            out = []
            for vol in cb.corr_pyramid:
                out.append(_abs_grid_sample(vol, c + delta, align_corners=True, mode="bilinear").view(b, h, w, -1))
                c = c / 2
            return torch.cat(out, dim=-1).permute(0, 3, 1, 2).contiguous()
        cb.index_pyramid = index_pyramid
        # ...and the pyramid (~0.5 GB at depth-pair sizes) stays on the module after the call; drop it, so it
        # doesn't sit idle (e.g. while the FlashVSR pre-pass needs the room)
        fwd = m.forward

        def forward(*args, **kw):
            try:
                return fwd(*args, **kw)
            finally:
                cb.corr_pyramid = None
        m.forward = forward
    return m


@torch.no_grad()
def flow(a: torch.Tensor, b: torch.Tensor, iters: int = 16) -> torch.Tensor:
    """a, b: (N,3,H,W) in 0..1 -> optical flow a->b (N,2,H,W) in pixels."""
    with torch.autocast("cuda", dtype=torch.float16):
        out = raft()(a * 2 - 1, b * 2 - 1, num_flow_updates=iters)[-1]
    return out.float()


@dataclass
class PairDepth:
    pair: VirtualPair
    imgL: torch.Tensor       # (3,H,W) rectified left image
    disp: torch.Tensor       # (H,W) disparity in pixels (left - right), >= 0
    conf: torch.Tensor       # (H,W) 0..1
    vflow: torch.Tensor      # (H,W) residual vertical flow (calibration check)


@torch.no_grad()
def rectify(pair: VirtualPair, streams: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    L = F.grid_sample(streams[pair.stream_L][None], pair.grid_L, mode="bicubic", padding_mode="border", align_corners=False)[0]
    R = F.grid_sample(streams[pair.stream_R][None], pair.grid_R, mode="bicubic", padding_mode="border", align_corners=False)[0]
    return L.clamp(0, 1), R.clamp(0, 1)


_CORR_BUDGET = 2.6 * 2**30          # bytes of RAFT correlation pyramid per call


def _corr_bytes(h: int, w: int) -> float:
    """RAFT correlation pyramid per image (fp16 volume + the fp32 copy, 4 levels ~ 4/3)."""
    n = (h // 8) * (w // 8)
    return n * n * 6 * 4 / 3


@torch.no_grad()
def pair_disparities(pairs: list[VirtualPair], streams: list[torch.Tensor], iters: int = 16) -> list[PairDepth]:
    rect = [rectify(p, streams) for p in pairs]
    # one RAFT call per rectified size (L->R and R->L of every pair of that size): RAFT's cost at these
    # sizes is mostly per call (Python/launch), and each batch item is computed independently
    flows: dict[int, torch.Tensor] = {}
    by_size: dict[tuple, list[int]] = {}
    for i, (L, _) in enumerate(rect):
        by_size.setdefault(tuple(L.shape[-2:]), []).append(i)
    for (h, w), idx in by_size.items():
        per = max(1, int(_CORR_BUDGET // (2 * _corr_bytes(h, w))))      # pairs per call within the budget
        per = -(-len(idx) // -(-len(idx) // per))                         # split evenly
        for j in range(0, len(idx), per):
            part = idx[j:j + per]
            A = torch.stack([x for i in part for x in (rect[i][0], rect[i][1])])
            B = torch.stack([x for i in part for x in (rect[i][1], rect[i][0])])
            fl = flow(A, B, iters)
            for k, i in enumerate(part):
                flows[i] = fl[2 * k:2 * k + 2]
    out = []
    for i, p in enumerate(pairs):
        L = rect[i][0]
        f_lr, f_rl = flows[i][0], flows[i][1]
        disp = (-f_lr[0]).clamp(min=0)
        # left-right consistency: follow L->R then look up R->L there; should come back
        H, W = disp.shape
        xs = torch.arange(W, device=DEV).float()[None].expand(H, W)
        ys = torch.arange(H, device=DEV).float()[:, None].expand(H, W)
        gx = (xs + f_lr[0] + 0.5) / W * 2 - 1
        gy = (ys + f_lr[1] + 0.5) / H * 2 - 1
        g = torch.stack([gx, gy], -1)[None]
        back = F.grid_sample(f_rl[None], g, align_corners=False)[0]
        err = torch.sqrt((f_lr[0] + back[0]) ** 2 + (f_lr[1] + back[1]) ** 2)
        conf = torch.exp(-(err / 1.5) ** 2) * p.valid
        # The match must land inside the right lens's own image. Outside it the rectified image holds the
        # black beyond its image circle or another lens's tile; RAFT can match into that consistently in
        # both directions (so the check above passes) with a huge, false disparity. Typical at the edge of a
        # between-pairs view (lens axes ~90 deg apart), where it put a surface a few cm from the rig and,
        # being nearest, it won over the correct pairs: a smeared streak across a face.
        conf = conf * F.grid_sample(p.valid_R, g, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
        conf = conf * (f_lr[0] < 0.5).float()          # negative disparity = behind the cameras: reject
        out.append(PairDepth(p, L, disp, conf, f_lr[1]))
    return out


# ----------------------------------------------------------------------------------------------
# triangulation + 360 fusion
# ----------------------------------------------------------------------------------------------
def triangulate(pd: PairDepth, min_disp_px: float = 0.25) -> tuple[torch.Tensor, torch.Tensor]:
    """-> world points (H,W,3) in mm, and the weight (H,W)."""
    p = pd.pair
    H, W = pd.disp.shape
    dbeta = (2 * p.beta_max) / (W - 1)
    bL = p.beta[None].expand(H, W)
    bR = bL - pd.disp.clamp(min=min_disp_px) * dbeta
    tl, tr = torch.tan(bL), torch.tan(bR)
    w = p.baseline / (tl - tr).clamp(min=1e-6)          # distance from the baseline line
    u = w * tl                                          # along baseline, from left cam
    psi = p.psi[:, None].expand(H, W)
    pts = torch.stack([u, w * torch.sin(psi), w * torch.cos(psi)], -1)   # pair frame, origin at left cam
    world = pts @ p.R + p.CL
    return world, pd.conf


@torch.no_grad()
def fuse_range_pano(pds: list[PairDepth], width: int = 1024, far_mm: float = 50_000.0,
                    blend_deg: float = 30.0, *, layered: bool = False):
    """Return range (H,W) mm and weight, optionally also two supported surfaces at depth edges."""
    height = width // 2
    acc = torch.zeros(height * width, device=DEV)
    wsum = torch.zeros(height * width, device=DEV)
    samples = []
    for pd in pds:
        pts, conf = triangulate(pd)
        # Clip range only after computing direction. A clipped norm moves distant
        # points towards the poles (e.g. 80 m at 30 degrees landed at 53 degrees).
        r = pts.norm(dim=-1)
        d = pts / r[..., None].clamp(min=1e-6)
        lon = torch.atan2(d[..., 0], d[..., 2])
        lat = torch.asin((-d[..., 1]).clamp(-1, 1))
        r = r.clamp(max=far_mm)
        # weight by how centred this direction is on the pair's facing (each pair owns +-22.5 deg)
        dl = torch.remainder(lon - math.radians(pd.pair.facing_deg) + math.pi, 2 * math.pi) - math.pi
        wdir = torch.clamp(1 - dl.abs() / math.radians(22.5 + blend_deg / 2), min=0) ** 2
        w = (conf * wdir).flatten()
        ix = ((lon + math.pi) / (2 * math.pi) * width).long().clamp(0, width - 1)
        iy = ((math.pi / 2 - lat) / math.pi * height).long().clamp(0, height - 1)
        idx = (iy * width + ix).flatten()
        inv = (1000.0 / r).flatten()                    # blend in inverse depth (1/m)
        keep = w > 1e-3
        # may vote for the nearest surface (below): a reliable match within +-30 deg of the pair's facing.
        # Neighbouring pairs (45 deg apart) overlap, so every direction has voters. (Gating on the blend
        # weight instead, w > 0.3, left 11-15 deg gaps between pairs where near objects were averaged with
        # the background behind them; the depth edge then jumped at the gaps' fixed longitudes, a straight
        # step in silhouettes, and the gaps' edges were speckled.)
        ok = ((conf.flatten() > 0.3) & (dl.abs().flatten() < math.radians(30)))[keep]
        samples.append((idx[keep], inv[keep], w[keep], ok))
    # z-buffer: the panorama is seen from the rig centre, so in each direction the *nearest* reliable
    # surface wins. Pairs off to the side can see background behind a near object (a hand, an arm);
    # averaging them in would put the object at a mid depth and make it ghost.
    near = torch.zeros(height * width, device=DEV)
    if layered:
        far = torch.full_like(near, torch.inf)
    for idx, inv, w, ok in samples:
        near.scatter_reduce_(0, idx[ok], inv[ok], reduce="amax")
        if layered:
            # Retain background observations even when another pair sees foreground
            # along the same centre ray. The single-surface pass below rejects them.
            far.scatter_reduce_(0, idx[ok], inv[ok], reduce="amin")
    near = near.view(1, 1, height, width)
    near = F.max_pool2d(-F.max_pool2d(near, 3, 1, 1), 3, 1, 1).neg()     # closing: tolerate splat gaps
    near = torch.minimum(near, F.max_pool2d(-F.max_pool2d(-near, 3, 1, 1), 3, 1, 1))  # opening: drop lone speckles
    near = near.flatten()
    for idx, inv, w, _ in samples:
        ratio = inv / near[idx].clamp(min=1e-6)
        # well behind the nearest surface (< ~half its inverse depth): background seen past a near object.
        # Small disagreements between pairs about the *same* surface are averaged, not gated, so the
        # hand-over from one pair to the next stays smooth.
        w = w * ((ratio - 0.4) / 0.25).clamp(0, 1)
        acc.index_add_(0, idx, inv * w)
        wsum.index_add_(0, idx, w)
    acc = acc.view(1, 1, height, width); wsum = wsum.view(1, 1, height, width)
    inv = fill_holes(acc, wsum)
    rng = 1000.0 / inv.clamp(min=1000.0 / far_mm)
    if layered:
        from .layers import surfaces
        return rng[0, 0], wsum[0, 0], surfaces(near.view(height, width), far.view(height, width))
    return rng[0, 0], wsum[0, 0]


def fill_holes(acc: torch.Tensor, wsum: torch.Tensor, levels: int = 7) -> torch.Tensor:
    """Push-pull hole filling of a weighted splat."""
    pyr = [(acc, wsum)]
    a, w = acc, wsum
    for _ in range(levels):
        a = F.avg_pool2d(a, 2, ceil_mode=True)
        w = F.avg_pool2d(w, 2, ceil_mode=True)
        pyr.append((a, w))
    val = pyr[-1][0] / pyr[-1][1].clamp(min=1e-8)
    for a, w in reversed(pyr[:-1]):
        up = F.interpolate(val, size=a.shape[-2:], mode="bilinear", align_corners=False)
        own = a / w.clamp(min=1e-8)
        k = (w / (w + 1e-3)).clamp(0, 1)
        val = own * k + up * (1 - k)
    return val


# ----------------------------------------------------------------------------------------------
# edge-aware refinement
# ----------------------------------------------------------------------------------------------
def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    """Mean over a (2r+1)^2 window, wrapping horizontally (equirect), clamping vertically."""
    x = F.pad(x, (r, r, 0, 0), mode="circular")
    x = F.pad(x, (0, 0, r, r), mode="replicate")
    return F.avg_pool2d(x, 2 * r + 1, stride=1)


def guided_filter(guide: torch.Tensor, src: torch.Tensor, r: int = 6, eps: float = 1e-3) -> torch.Tensor:
    """Colour guided filter (He et al.). guide (1,3,H,W) 0..1, src (1,1,H,W)."""
    mI = _box(guide, r)
    mp = _box(src, r)
    cov_Ip = _box(guide * src, r) - mI * mp
    # 3x3 covariance of the guide per pixel
    var = torch.empty(guide.shape[0], 3, 3, *guide.shape[-2:], device=guide.device)
    for i in range(3):
        for j in range(i, 3):
            v = _box(guide[:, i:i + 1] * guide[:, j:j + 1], r)[:, 0] - mI[:, i] * mI[:, j]
            var[:, i, j] = v; var[:, j, i] = v
    var = var + eps * torch.eye(3, device=guide.device)[None, :, :, None, None]
    var = var.permute(0, 3, 4, 1, 2)                      # (N,H,W,3,3)
    a = torch.linalg.solve(var, cov_Ip.permute(0, 2, 3, 1)[..., None])[..., 0].permute(0, 3, 1, 2)
    b = mp - (a * mI).sum(1, keepdim=True)
    return (_box(a, r) * guide).sum(1, keepdim=True) + _box(b, r)


@torch.no_grad()
def refine_range(range_pano: torch.Tensor, guide_rgb: torch.Tensor, r: int = 6, eps: float = 2e-3) -> torch.Tensor:
    """Snap depth edges to colour edges. range (H,W) mm, guide (3,H,W) centre-view colour at the same size."""
    inv = (1000.0 / range_pano.clamp(min=50.0))[None, None]
    scale = inv.amax().clamp(min=1e-3)
    out = guided_filter(guide_rgb[None], inv / scale, r, eps) * scale
    out = torch.minimum(torch.maximum(out, F.max_pool2d(-inv, 2 * r + 1, 1, r).neg()), F.max_pool2d(inv, 2 * r + 1, 1, r))
    return 1000.0 / out[0, 0].clamp(min=1e-3)
