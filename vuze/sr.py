"""Super-resolution of the native fisheye views (before stitching).

Models are loaded with spandrel (safe weights loading); any architecture it supports can be used.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .gpu import DEV

SR_DIR = Path(__file__).resolve().parents[1] / "work" / "models" / "sr"
MODELS = {
    "realesrgan-x2": "RealESRGAN_x2plus.pth",
    "swinir-x2": "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x2_GAN.pth",
}


WEIGHT_EXT = (".pth", ".safetensors", ".ckpt", ".pt")


def available_models() -> list[dict]:
    """Known model names whose weights are present, plus any other weights file dropped into work/models/sr."""
    out, known = [], set()
    for name, f in MODELS.items():
        known.add(f)
        if (SR_DIR / f).exists():
            out.append({"id": name, "label": {"realesrgan-x2": "Real-ESRGAN 2x", "swinir-x2": "SwinIR 2x (very slow)"}.get(name, name)})
    if SR_DIR.exists():
        for p in sorted(SR_DIR.iterdir()):
            if p.suffix.lower() in WEIGHT_EXT and p.name not in known:
                out.append({"id": p.name, "label": p.stem})
    return out


def resolve(name: str) -> Path:
    if name in MODELS:
        return SR_DIR / MODELS[name]
    p = Path(name)
    return p if p.is_absolute() else SR_DIR / p.name


_CACHE: dict[str, "Upscaler"] = {}


def get_upscaler(name: str) -> "Upscaler":
    if name not in _CACHE:
        _CACHE.clear()                      # keep at most one model resident
        _CACHE[name] = Upscaler(name)
    return _CACHE[name]


class Upscaler:
    def __init__(self, name: str, tile: int = 768, overlap: int = 32, half: bool = True):
        from spandrel import ModelLoader
        path = resolve(name)
        desc = ModelLoader().load_from_file(str(path))
        self.scale = desc.scale
        self.half = half and desc.supports_half
        self.model = desc.model.to(DEV).eval()
        if self.half:
            self.model = self.model.half()
        self.model = self.model.to(memory_format=torch.channels_last)   # ~2x faster convs on tensor cores
        self.tile, self.overlap = tile, overlap
        self.multiple = getattr(desc, "size_requirements", None)
        # convolutional models (ESRGAN family) can take a whole lens tile at once; others go through
        # overlapping patches
        self.whole_tiles = desc.architecture.id in ("ESRGAN", "RealESRGAN", "Compact", "RealCUGAN", "SPAN")

    @torch.no_grad()
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """img (3,H,W) float 0..1 -> (3,H*s,W*s)."""
        C, H, W = img.shape
        s, t, ov = self.scale, self.tile, self.overlap
        out = torch.zeros((C, H * s, W * s), device=DEV)
        wsum = torch.zeros((1, H * s, W * s), device=DEV)
        ys = list(range(0, max(H - ov, 1), t - ov))
        xs = list(range(0, max(W - ov, 1), t - ov))
        for y0 in ys:
            for x0 in xs:
                y1, x1 = min(y0 + t, H), min(x0 + t, W)
                y0b, x0b = max(0, y1 - t), max(0, x1 - t)
                patch = img[:, y0b:y1, x0b:x1][None]
                ph, pw = patch.shape[-2:]
                pad_h, pad_w = (-ph) % 16, (-pw) % 16
                if pad_h or pad_w:
                    patch = F.pad(patch, (0, pad_w, 0, pad_h), mode="reflect")
                p = patch.half() if self.half else patch
                res = self.model(p).float()[0, :, :ph * s, :pw * s]
                # feathered blend weights so tile borders vanish
                wy = torch.ones(ph * s, device=DEV); wx = torch.ones(pw * s, device=DEV)
                f = ov * s // 2
                if f > 0:
                    ramp = torch.linspace(0, 1, f, device=DEV)
                    if y0b > 0: wy[:f] = ramp
                    if y1 < H: wy[-f:] = ramp.flip(0)
                    if x0b > 0: wx[:f] = ramp
                    if x1 < W: wx[-f:] = ramp.flip(0)
                w = (wy[:, None] * wx[None])[None]
                out[:, y0b * s:y1 * s, x0b * s:x1 * s] += res * w
                wsum[:, y0b * s:y1 * s, x0b * s:x1 * s] += w
        return (out / wsum.clamp(min=1e-6)).clamp_(0, 1)


TILE_W, TILE_H = 1600, 1088


@torch.no_grad()
def upscale_stream_detail(up: Upscaler, stream: torch.Tensor, tiles=None) -> torch.Tensor:
    """stream (3,2H,2W) holding a 2x2 grid of tiles -> detail layer (SR - bicubic) at scale s, same grid layout.
    tiles: optional (row, col) tiles to process (the others get zero detail), e.g. only the lenses that
    contribute to a VR180 view."""
    s = up.scale
    tiles = [(r, c) for r in range(2) for c in range(2)] if tiles is None else sorted(tiles)
    out = torch.zeros((3, 2 * TILE_H * s, 2 * TILE_W * s), device=DEV)
    if not tiles:
        return out
    src = torch.stack([stream[:, r * TILE_H:(r + 1) * TILE_H, c * TILE_W:(c + 1) * TILE_W] for r, c in tiles])
    x = src.half() if up.half else src
    x = x.contiguous(memory_format=torch.channels_last)
    # one tile at a time: a batch of 4 at 2x output size needs ~15 GB of activations, and running near
    # the VRAM limit makes Windows spill to system memory (renders slow down 10-100x)
    for i, (r, c) in enumerate(tiles):
        if up.whole_tiles:
            with torch.backends.cudnn.flags(enabled=True, benchmark=True):     # fixed tile shape: autotune once
                sr = up.model(x[i:i + 1]).float().clamp_(0, 1)[0]
        else:                                                                  # transformers: attention memory
            sr = up(src[i]).clamp_(0, 1)
        base = F.interpolate(src[i:i + 1], scale_factor=s, mode="bicubic", align_corners=False)[0]
        out[:, r * TILE_H * s:(r + 1) * TILE_H * s, c * TILE_W * s:(c + 1) * TILE_W * s] = sr - base
        del sr, base
    return out


class TemporalEMA:
    """Motion-gated exponential smoothing for a static (tripod) camera: smooths where the scene is still,
    follows instantly where it moves. Used for the SR detail layer and the depth panorama."""

    def __init__(self, alpha: float = 0.6, tau: float = 0.04, down: int = 4):
        self.alpha, self.tau, self.down = alpha, tau, down
        self.prev = None
        self.prev_guide = None

    def __call__(self, value: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """value (C,H,W); guide (3,h,w) image of the same view used to detect motion."""
        g = F.avg_pool2d(guide[None], self.down)[0].mean(0, keepdim=True)
        if self.prev is None or self.prev.shape != value.shape:
            self.prev, self.prev_guide = value, g
            return value
        diff = (g - self.prev_guide).abs()
        diff = F.max_pool2d(diff[None], 5, 1, 2)[0]                 # be conservative near motion
        a = self.alpha * torch.exp(-(diff / self.tau) ** 2)
        a = F.interpolate(a[None], size=value.shape[-2:], mode="bilinear", align_corners=False)[0]
        out = a * self.prev + (1 - a) * value
        self.prev, self.prev_guide = out, g
        return out
