"""Calibration refinement from the footage itself.

Used when a clip's own camera calibration is missing and a calibration of another camera of the same
model (or the bundled nominal one) stands in, and available as an option for any clip.

Features (SIFT) are matched between overlapping lenses on several frames spread through the clip. With
the lens positions known (they are fixed by the rig body, the same for every camera of a model), each
match must satisfy the epipolar constraint

    b_ij . (d_i x d_j) = 0        b_ij = baseline between the two lens centres, d = world ray of the feature

which holds whatever the distance of the point, so it pins the per-lens rotation, principal point and
focal length without needing depth. The parameters are solved jointly (robust Cauchy loss, weak prior to
the starting calibration) and stored as small corrections on top of the base calibration:

    {"base": "<yml>", "cams": {"0": {"rot": [rx, ry, rz], "dc": [dx, dy], "fs": s}, ...}, "stats": {...}}

which rig.load_rig() reads like a calibration file.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .rig import LAYOUT, TILE_H, TILE_W, Rig, load_rig

DEV_CPU = torch.device("cpu")


def _grab(video: str, t: float, width: int, height: int) -> list[np.ndarray] | None:
    """Both streams at time t as grayscale uint8 (2H x 2W)."""
    from .video import StreamReader
    readers = [StreamReader(video, s, width, height, t, 1.5 / 30, prefetch=2) for s in range(2)]
    try:
        bufs = [r.read() for r in readers]
    finally:
        for r in readers:
            r.close()
    if any(b is None for b in bufs):
        return None
    return [np.frombuffer(b, np.uint8)[:width * height].reshape(height, width).copy() for b in bufs]


def _tile(stream_gray: np.ndarray, rc: tuple[int, int]) -> np.ndarray:
    r, c = rc
    return stream_gray[r * TILE_H:(r + 1) * TILE_H, c * TILE_W:(c + 1) * TILE_W]


def _tile_to_upright(rig: Rig, tx: np.ndarray, ty: np.ndarray):
    if rig.tile_rotation == "ccw":      # inverse of Rig.upright_to_tile
        return ty, (TILE_W - 1) - tx
    return (TILE_H - 1) - ty, tx


def _rodrigues(w: torch.Tensor) -> torch.Tensor:
    """(N,3) rotation vectors -> (N,3,3), differentiable."""
    th = w.norm(dim=1, keepdim=True).clamp(min=1e-12)
    k = w / th
    K = torch.zeros(w.shape[0], 3, 3, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, dtype=w.dtype)[None] + s * K + (1 - c) * (K @ K)


class _Model:
    """Differentiable unprojection for all 8 lenses with per-lens corrections."""

    def __init__(self, rig: Rig):
        self.R0 = torch.tensor(np.stack([c.R for c in rig.cams]), dtype=torch.float64)   # world_from_cam
        self.c0 = torch.tensor(np.stack([c.c for c in rig.cams]), dtype=torch.float64)
        self.f0 = torch.tensor([c.f for c in rig.cams], dtype=torch.float64)
        self.poly = torch.tensor(np.stack([c.poly for c in rig.cams]), dtype=torch.float64)
        self.C = torch.tensor(np.stack([c.C for c in rig.cams]), dtype=torch.float64)
        self.w = torch.zeros(8, 3, dtype=torch.float64, requires_grad=True)
        self.dc = torch.zeros(8, 2, dtype=torch.float64, requires_grad=True)
        self.ls = torch.zeros(8, dtype=torch.float64, requires_grad=True)

    def params(self):
        return [self.w, self.dc, self.ls]

    def rays(self, cam: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        """cam (N,) long, uv (N,2) upright pixels -> world unit rays (N,3)."""
        c = self.c0[cam] + self.dc[cam]
        f = self.f0[cam] * torch.exp(self.ls[cam])
        p = self.poly[cam]
        xy = uv - c
        r = xy.norm(dim=1).clamp(min=1e-9) / f                    # r(theta)/f
        th = r.clone()
        for _ in range(8):                                        # Newton on sum p_i th^(i+1) = r
            val = torch.zeros_like(th); der = torch.zeros_like(th); tp = torch.ones_like(th)
            for i in range(p.shape[1]):
                val = val + p[:, i] * tp * th
                der = der + p[:, i] * (i + 1) * tp
                tp = tp * th
            th = (th - (val - r) / der.clamp(min=1e-6)).clamp(0, 2.0)
        s = torch.sin(th) / (xy.norm(dim=1).clamp(min=1e-9))
        d = torch.stack([xy[:, 0] * s, xy[:, 1] * s, torch.cos(th)], 1)
        R = _rodrigues(self.w)[cam] @ self.R0[cam]
        return (R @ d[..., None])[..., 0]

    def residual(self, m: dict) -> torch.Tensor:
        di = self.rays(m["ci"], m["ui"])
        dj = self.rays(m["cj"], m["uj"])
        b = self.C[m["cj"]] - self.C[m["ci"]]
        b = b / b.norm(dim=1, keepdim=True)
        trip = (b * torch.cross(di, dj, dim=1)).sum(1)
        den = 0.5 * (torch.cross(b, di, dim=1).norm(dim=1) + torch.cross(b, dj, dim=1).norm(dim=1))
        return trip / den.clamp(min=0.2)                           # ~ angle off the epipolar plane (rad)


def _features(rig: Rig, grays: list[np.ndarray], sift) -> list[tuple[np.ndarray, np.ndarray]]:
    clahe = cv2.createCLAHE(2.0, (8, 8))
    out = []
    for cam in rig.cams:
        img = clahe.apply(_tile(grays[cam.stream], cam.tile))
        tx, ty = np.meshgrid(np.arange(TILE_W), np.arange(TILE_H))
        u, v = _tile_to_upright(rig, tx, ty)
        rr = np.hypot(u - cam.c[0], v - cam.c[1])
        mask = (rr < 0.93 * cam.circle_r).astype(np.uint8) * 255   # stay off the dark lens rim
        kp, des = sift.detectAndCompute(img, mask)
        if des is None:
            out.append((np.zeros((0, 2), np.float32), None)); continue
        pts = np.array([k.pt for k in kp], np.float32)
        u, v = _tile_to_upright(rig, pts[:, 0], pts[:, 1])
        out.append((np.stack([u, v], 1).astype(np.float64), des))
    return out


def _pairs(rig: Rig) -> list[tuple[int, int]]:
    ax = [rig.axis_world(c) for c in rig.cams]
    return [(i, j) for i in range(8) for j in range(i + 1, 8)
            if math.degrees(math.acos(np.clip(np.dot(ax[i], ax[j]), -1, 1))) < 100]


def collect_matches(video: str, rig: Rig, n_frames: int = 8, progress=None) -> dict:
    """SIFT matches between overlapping lenses on n_frames spread through the clip."""
    from .ffmpeg import video_info
    info = video_info(video)
    W, H, dur = info["width"], info["height"], info["duration"]
    times = [dur * (0.06 + 0.88 * k / max(1, n_frames - 1)) for k in range(n_frames)]
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs = _pairs(rig)
    raw = {"ci": [], "cj": [], "ui": [], "uj": []}
    for k, t in enumerate(times):
        if progress:
            progress(0.8 * k / len(times), f"calibrating: matching lenses on frame {k + 1}/{len(times)}")
        grays = _grab(video, t, W, H)
        if grays is None:
            continue
        feats = _features(rig, grays, sift)
        for i, j in pairs:
            (pi, di), (pj, dj) = feats[i], feats[j]
            if di is None or dj is None or len(pi) < 8 or len(pj) < 8:
                continue
            fwd = bf.knnMatch(di, dj, k=2)
            bwd = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(dj, di, k=2) if len(m) == 2}
            for m in fwd:
                if len(m) < 2 or m[0].distance > 0.75 * m[1].distance:
                    continue
                if bwd.get(m[0].trainIdx) != m[0].queryIdx:       # mutual best match only
                    continue
                raw["ci"].append(i); raw["cj"].append(j)
                raw["ui"].append(pi[m[0].queryIdx]); raw["uj"].append(pj[m[0].trainIdx])
    if len(raw["ci"]) < 200:
        raise RuntimeError(f"self-calibration: only {len(raw['ci'])} lens-overlap matches found")
    return {"ci": torch.tensor(raw["ci"]), "cj": torch.tensor(raw["cj"]),
            "ui": torch.tensor(np.array(raw["ui"])), "uj": torch.tensor(np.array(raw["uj"]))}


# Coarse-to-fine schedule: (gate on |residual| in rad, Cauchy scale in rad). The first stages are wide so a
# borrowed calibration (tens of pixels off) is pulled in by the bulk of the matches instead of settling
# in a local minimum; the last ones fit at sub-pixel level.
SCHEDULE = [(0.10, 0.02), (0.05, 8e-3), (0.02, 4e-3), (0.01, 2.5e-3), (0.006, 1.5e-3)]


def solve(rig: Rig, M: dict, progress=None) -> tuple[_Model, dict]:
    model = _Model(rig)
    f = rig.cams[0].f
    with torch.no_grad():
        r0 = model.residual(M).abs()
    stats = {"matches_raw": int(M["ci"].shape[0]), "before_median_px": float(r0.median() * f)}
    # Priors relative to the starting calibration. Unit-to-unit spread of a model is small (focal +-1 %,
    # principal point ~10 px, mounting < 1 deg), and some combinations are nearly invisible to the epipolar
    # constraint (e.g. the same focal change on both lenses of a stereo pair), so the priors are scaled
    # with the match count to stay effective. The mean rotation is a gauge (it only tilts the whole
    # panorama, which the editor's direction controls cover) and is pinned to the start.
    sigma = {"w": math.radians(1.5), "dc": 15.0, "ls": 0.006}
    for it, (gate, scale) in enumerate(SCHEDULE):
        with torch.no_grad():
            keep = model.residual(M).abs() < gate
        m = {k: v[keep] for k, v in M.items()}
        n = int(keep.sum())
        wp = max(1.0, n / 2000)
        opt = torch.optim.LBFGS(model.params(), lr=1, max_iter=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            r = model.residual(m) / scale
            loss = torch.log1p(r * r).sum()                         # Cauchy
            loss = loss + wp * (((model.w / sigma["w"]) ** 2).sum() + ((model.dc / sigma["dc"]) ** 2).sum()
                                + ((model.ls / sigma["ls"]) ** 2).sum()) \
                + 1e3 * wp * ((model.w.mean(0) / sigma["w"]) ** 2).sum()
            loss.backward()
            return loss
        for _ in range(2):
            opt.step(closure)
        if progress:
            progress(0.8 + 0.2 * (it + 1) / len(SCHEDULE), f"calibrating: solving ({n} matches)")
    with torch.no_grad():
        r1 = model.residual(M).abs()
        inl = r1 < 0.006
        stats.update(matches_used=int(inl.sum()),
                     after_median_px=float(r1[inl].median() * f),
                     before_median_inliers_px=float(r0[inl].median() * f),
                     max_rot_deg=float(model.w.norm(dim=1).max() * 180 / math.pi),
                     max_shift_px=float(model.dc.norm(dim=1).max()),
                     max_focal_pct=float(model.ls.abs().max() * 100))
    return model, stats


@torch.no_grad()
def corrections(model: _Model) -> dict:
    return {str(i): {"rot": model.w[i].detach().tolist(), "dc": model.dc[i].detach().tolist(),
                     "fs": math.exp(float(model.ls[i]))} for i in range(8)}


def refine(video: str, base_calib: str, out_json: str | Path, n_frames: int = 8,
           progress=None, log=print, matches: dict | None = None) -> dict:
    """Refine base_calib against the footage; writes out_json and returns its content."""
    t0 = time.time()
    rig = load_rig(base_calib, LAYOUT)
    M = matches if matches is not None else collect_matches(video, rig, n_frames, progress)
    model, stats = solve(rig, M, progress)
    stats["seconds"] = round(time.time() - t0, 1)
    data = {"base": str(Path(base_calib).resolve()),
            "cams": corrections(model),
            "stats": stats}
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data, indent=1))
    log(f"self-calibration: {stats}")
    return data


def apply_corrections(rig: Rig, data: dict) -> Rig:
    for c in rig.cams:
        d = data["cams"].get(str(c.idx))
        if not d:
            continue
        Rw, _ = cv2.Rodrigues(np.array(d["rot"], np.float64))
        c.R = Rw @ c.R                                    # world_from_cam convention (rig default)
        K = c.K.copy()
        K[0, 2] += d["dc"][0]; K[1, 2] += d["dc"][1]
        K[0, 0] *= d["fs"]; K[1, 1] *= d["fs"]
        c.K = K
        c.circle_c = c.circle_c + np.array(d["dc"])
    return rig
