"""Motion-compensated temporal filtering of the native lens views.

The camera is usually hand-held or walking, so "smooth where nothing changed" (TemporalEMA) is off almost
everywhere. Instead, each lens tile is aligned to the previous frame with optical flow (RAFT) and blended
recursively with the motion-compensated previous result wherever the alignment is good:

  out_t = a * warp(out_{t-1}) + (1 - a) * frame_t,   a = alpha * exp(-(residual / tau)^2)

which averages sensor noise and compression flicker over ~(1+alpha)/(1-alpha) frames without trails
(the residual gate drops the history wherever flow fails: occlusions, fast motion, new content). The same
flow keeps the SR detail layer stable on moving people and a moving camera.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import depth
from .gpu import DEV
from .sr import TILE_H, TILE_W


def _tiles(stream: torch.Tensor) -> torch.Tensor:
    """(3,2H,2W) 2x2 grid -> (4,3,H,W) in (r,c) order (0,0),(0,1),(1,0),(1,1)."""
    h, w = stream.shape[-2] // 2, stream.shape[-1] // 2
    return torch.stack([stream[:, r * h:(r + 1) * h, c * w:(c + 1) * w] for r in range(2) for c in range(2)])


def _untile(t: torch.Tensor) -> torch.Tensor:
    top = torch.cat([t[0], t[1]], -1)
    bot = torch.cat([t[2], t[3]], -1)
    return torch.cat([top, bot], -2)


def _warp(img: torch.Tensor, flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """img (N,C,H,W) sampled at x + flow (flow (N,2,H,W) in pixels of img) -> (warped, inside mask)."""
    N, _, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=img.device, dtype=torch.float32),
                            torch.arange(W, device=img.device, dtype=torch.float32), indexing="ij")
    x = xs[None] + flow[:, 0]
    y = ys[None] + flow[:, 1]
    grid = torch.stack([(x + 0.5) / W * 2 - 1, (y + 0.5) / H * 2 - 1], -1)
    out = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
    inside = ((x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)).float()[:, None]
    return out, inside


class MotionCompensatedFilter:
    def __init__(self, alpha: float = 0.6, tau: float = 0.03, detail_alpha: float = 0.7,
                 flow_scale: float = 0.5, iters: int = 12):
        self.alpha, self.tau, self.detail_alpha = alpha, tau, detail_alpha
        self.flow_scale, self.iters = flow_scale, iters
        self.reset()

    def reset(self):
        self.prev = None          # list per stream of (4,3,H,W) filtered tiles
        self.prev_raw = None      # list per stream of (4,3,H,W) raw tiles (flow is estimated raw-to-raw)
        self.prev_det = None      # list per stream of detail grids (3,2H*s,2W*s) or None
        self.flow = None          # list per stream of (4,2,H,W) flow current -> previous (full tile pixels)
        self.gate = None          # list per stream of (4,1,H,W) history weight / alpha (0..1)

    @torch.no_grad()
    def __call__(self, streams: list[torch.Tensor], active: list[set] | None = None) -> list[torch.Tensor]:
        """streams: per stream (3,2H,2W). active: optional per stream set of (r,c) tiles that matter
        (others pass through unfiltered). Returns the filtered streams."""
        cur = [_tiles(s) for s in streams]
        if self.prev is None or self.prev[0].shape != cur[0].shape:
            self.prev, self.prev_raw = cur, cur
            self.flow, self.gate = None, None
            return streams
        out, flows, gates = [], [], []
        order = [(0, 0), (0, 1), (1, 0), (1, 1)]
        idxs = [list(range(4)) if active is None else [i for i, rc in enumerate(order) if rc in active[si]]
                for si in range(len(cur))]
        # flow for every active tile of both streams in ONE RAFT call (its cost here is mostly per call)
        s = self.flow_scale
        A = [F.interpolate(c[idx], scale_factor=s, mode="area") for c, idx in zip(cur, idxs) if idx]
        B = [F.interpolate(pr[idx], scale_factor=s, mode="area") for pr, idx in zip(self.prev_raw, idxs) if idx]
        allf = None
        if A:
            A, B = torch.cat(A), torch.cat(B)
            per = max(1, int(depth._CORR_BUDGET // depth._corr_bytes(*A.shape[-2:])))
            per = -(-A.shape[0] // -(-A.shape[0] // per))                 # even split: 8 -> 4 + 4, not 7 + 1
            allf = torch.cat([depth.flow(A[j:j + per], B[j:j + per], self.iters)   # current -> previous
                              for j in range(0, A.shape[0], per)])
        k = 0
        for si, (c, p, idx) in enumerate(zip(cur, self.prev, idxs)):
            res = c.clone()
            fl = torch.zeros((4, 2) + c.shape[-2:], device=DEV)
            gt = torch.zeros((4, 1) + c.shape[-2:], device=DEV)
            if idx:
                ci = c[idx]
                f = allf[k:k + len(idx)]; k += len(idx)
                f = F.interpolate(f, size=c.shape[-2:], mode="bilinear", align_corners=False) / s
                wp, inside = _warp(p[idx], f)
                # residual against the (clean) filtered history, smoothed, colour max
                r = F.avg_pool2d((wp - ci).abs().amax(1, keepdim=True), 5, 1, 2)
                r = F.max_pool2d(r, 3, 1, 1)                                         # conservative at edges
                g = torch.exp(-(r / self.tau) ** 2) * inside
                res[idx] = self.alpha * g * wp + (1 - self.alpha * g) * ci
                fl[idx], gt[idx] = f, g
            out.append(res); flows.append(fl); gates.append(gt)
        self.prev, self.prev_raw = out, cur
        self.flow, self.gate = flows, gates
        return [_untile(o) for o in out]

    @torch.no_grad()
    def detail(self, si: int, det: torch.Tensor) -> torch.Tensor:
        """Motion-compensated recursion for stream si's SR detail grid (3,2H*s,2W*s)."""
        if self.prev_det is None:
            self.prev_det = [None] * 8
        prev = self.prev_det[si]
        self.prev_det[si] = det
        if prev is None or prev.shape != det.shape or self.flow is None:
            return det
        s = det.shape[-1] // (2 * TILE_W)
        d, pd = _tiles(det), _tiles(prev)
        f = F.interpolate(self.flow[si], scale_factor=s, mode="bilinear", align_corners=False) * s
        g = F.interpolate(self.gate[si], scale_factor=s, mode="bilinear", align_corners=False)
        wp, inside = _warp(pd, f)
        a = self.detail_alpha * g * inside
        # tiles without detail this frame (not upscaled) keep nothing
        has = (d.abs().amax(dim=(1, 2, 3)) > 0).float().view(4, 1, 1, 1)
        res = (a * wp + (1 - a) * d) * has
        res = _untile(res)
        self.prev_det[si] = res
        return res
