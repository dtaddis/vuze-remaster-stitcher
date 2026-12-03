"""Photometric calibration: shared lens vignetting + per-camera RGB gains, fitted from points seen by
two cameras (the triangulated stereo points), so that every camera agrees on the colour of the scene.

Model (per channel):  log radiance = p_c * log observed_c - g_c - log V(theta),
                      log V = a*theta^2 + b*theta^4 + c*theta^6
i.e. a per-camera gain *and* tone-curve exponent. A gain alone can't match the cameras' different
in-camera tone curves: fitted on midtones it tints near-white sky (where the cameras actually agree).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .depth import PairDepth, triangulate
from .gpu import DEV, project_dirs, to_grid
from .rig import Rig


class Photometric:
    def __init__(self, n_cams: int = 8):
        self.log_gain = torch.zeros(n_cams, 3, device=DEV)
        self.power = torch.ones(n_cams, 3, device=DEV)
        self.vig = torch.zeros(3, device=DEV)
        self.fitted = False

    def vignette(self, theta: torch.Tensor) -> torch.Tensor:
        t2 = theta.clamp(max=1.75) ** 2
        return torch.exp(self.vig[0] * t2 + self.vig[1] * t2 * t2 + self.vig[2] * t2 * t2 * t2)

    def correction(self, cam_idx: int, theta: torch.Tensor) -> torch.Tensor:
        """Multiplier (3,...) that maps camera c's observation to the common radiance."""
        g = torch.exp(-self.log_gain[cam_idx]).view(3, *([1] * theta.dim()))
        return g / self.vignette(theta)[None]

    def apply(self, cam_idx: int, img: torch.Tensor, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map camera c's (3,...) observation to the common radiance. Returns (corrected, slope) where
        slope = d corrected / d observed, for carrying a detail layer through the same mapping."""
        p = self.power[cam_idx].view(3, *([1] * theta.dim()))
        x = img.clamp(min=1e-3)
        out = x ** p * self.correction(cam_idx, theta)
        return out, p * out / x

    @torch.no_grad()
    def fit(self, rig: Rig, pds: list[PairDepth], streams: list[torch.Tensor], step: int = 6,
            ema: float | None = None) -> None:
        blurred = [F.avg_pool2d(s[None], 5, stride=1, padding=2)[0] for s in streams]
        rows, rhs = [], []
        n = len(rig.cams)
        for pd in pds:
            pts, conf = triangulate(pd)
            pts, conf = pts[::step, ::step].reshape(-1, 3), conf[::step, ::step].reshape(-1)
            keep = conf > 0.8
            pts = pts[keep]
            if pts.shape[0] < 200:
                continue
            obs, ths = [], []
            for ci in (pd.pair.left, pd.pair.right):
                cam = rig.cams[ci]
                C = torch.as_tensor(cam.C, device=DEV, dtype=torch.float32)
                ray = pts - C
                ray = ray / ray.norm(dim=-1, keepdim=True)
                gx, gy, th, va = project_dirs(rig, cam, ray)
                col = F.grid_sample(blurred[cam.stream][None], to_grid(gx, gy)[None, None], align_corners=False)[0, :, 0]
                obs.append(col); ths.append((th, va))
            (a, b), ((ta, va), (tb, vb)) = obs, ths
            ok = (va * vb > 0) & (a.min(0).values > 0.04) & (b.min(0).values > 0.04) \
                & (a.max(0).values < 0.96) & (b.max(0).values < 0.96)
            if ok.sum() < 200:
                continue
            a, b, ta, tb = a[:, ok], b[:, ok], ta[ok], tb[ok]
            # pa log a - ga - v(ta) = pb log b - gb - v(tb)    per channel
            la, lb = torch.log(a), torch.log(b)            # (3,N)
            N = la.shape[1]
            for ch in range(3):
                A = torch.zeros(N, n * 6 + 3, device=DEV)
                A[:, pd.pair.left * 3 + ch] = la[ch]
                A[:, pd.pair.right * 3 + ch] = -lb[ch]
                A[:, n * 3 + pd.pair.left * 3 + ch] = -1
                A[:, n * 3 + pd.pair.right * 3 + ch] = 1
                for k in range(3):
                    A[:, n * 6 + k] = -(ta ** (2 * (k + 1)) - tb ** (2 * (k + 1)))
                rows.append(A); rhs.append(torch.zeros(N, device=DEV))
        if not rows:
            return
        A = torch.cat(rows); y = torch.cat(rhs)
        # gauge: mean power 1 and mean log gain 0 per channel; mild prior pulling each power to 1
        ng = A.shape[1]
        reg = torch.zeros(6 + n * 3, ng, device=DEV); ry = torch.zeros(6 + n * 3, device=DEV)
        for ch in range(3):
            reg[ch, ch:n * 3:3] = 100.0; ry[ch] = 100.0 * n
            reg[3 + ch, n * 3 + ch:n * 6:3] = 100.0
        prior = 5.0
        for i in range(n * 3):
            reg[6 + i, i] = prior; ry[6 + i] = prior
        A = torch.cat([A, reg]); y = torch.cat([y, ry])
        nr = reg.shape[0]
        w = torch.ones_like(y)
        for _ in range(3):                                 # IRLS with a Huber-like weight
            sol = torch.linalg.lstsq(A * w[:, None], (y * w)[:, None]).solution[:, 0]
            res = (A @ sol - y).abs()
            w = torch.where(res < 0.05, torch.ones_like(res), 0.05 / res.clamp(min=1e-6)).sqrt()
            w[-nr:] = 1
        pw = sol[:n * 3].view(n, 3).clamp(0.75, 1.35)
        lg, vig = sol[n * 3:n * 6].view(n, 3), sol[n * 6:]
        if ema is not None and self.fitted:
            self.power = ema * self.power + (1 - ema) * pw
            self.log_gain = ema * self.log_gain + (1 - ema) * lg
            self.vig = ema * self.vig + (1 - ema) * vig
        else:
            self.power, self.log_gain, self.vig = pw, lg, vig
        self.fitted = True

    def describe(self) -> str:
        g = torch.exp(self.log_gain).cpu().numpy()
        th = torch.tensor([0.5, 1.0, 1.4, 1.6], device=DEV)
        v = self.vignette(th).cpu().numpy()
        pw = self.power.cpu().numpy()
        return ("gains R/G/B per cam: " + "  ".join(f"{i}:{r:.2f}/{gg:.2f}/{b:.2f}" for i, (r, gg, b) in enumerate(g))
                + "\npowers R/G/B per cam: " + "  ".join(f"{i}:{r:.2f}/{gg:.2f}/{b:.2f}" for i, (r, gg, b) in enumerate(pw))
                + "\nvignette at 29/57/80/92 deg: " + " ".join(f"{x:.2f}" for x in v))
