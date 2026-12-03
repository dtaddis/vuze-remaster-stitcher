"""GPU stitching: colour conversion, projection maps and blending in PyTorch.

Projection conventions match vuze.rig (world: x right, y down, z forward; equirect lon left->right, lat top->bottom).
View orientation: world_dir = R(yaw, pitch, roll) @ output_dir, with
    yaw   > 0 : turn right
    pitch > 0 : look up
    roll  > 0 : rotate the horizon clockwise as seen by the viewer
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .rig import Rig, TILE_W, TILE_H

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEV.type == "cuda":
    # Keep the caching allocator well below the card's size: other GPU apps (ComfyUI, the editor) share it,
    # and on Windows going over spills silently into system memory, making renders crawl. With a cap,
    # PyTorch frees cached blocks and reuses them instead of growing.
    import os as _os
    _frac = float(_os.environ.get("VUZE_VRAM_FRACTION", "0.7"))
    if 0 < _frac < 1:
        torch.cuda.set_per_process_memory_fraction(_frac)


# ----------------------------------------------------------------------------------------------
# orientation
# ----------------------------------------------------------------------------------------------
@dataclass
class View:
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0

    def matrix(self) -> np.ndarray:
        y, p, r = (math.radians(a) for a in (self.yaw, self.pitch, self.roll))
        Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
        Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
        return Ry @ Rx @ Rz


def equirect_dirs_t(width: int, height: int, lon_range, lat_range=(math.pi / 2, -math.pi / 2)) -> torch.Tensor:
    lon = lon_range[0] + (torch.arange(width, device=DEV, dtype=torch.float64) + 0.5) / width * (lon_range[1] - lon_range[0])
    lat = lat_range[0] + (torch.arange(height, device=DEV, dtype=torch.float64) + 0.5) / height * (lat_range[1] - lat_range[0])
    lat, lon = torch.meshgrid(lat, lon, indexing="ij")
    cl = torch.cos(lat)
    return torch.stack([cl * torch.sin(lon), -torch.sin(lat), cl * torch.cos(lon)], dim=-1)


# ----------------------------------------------------------------------------------------------
# colour
# ----------------------------------------------------------------------------------------------
_MATS = {
    "bt601": (0.299, 0.114),
    "bt709": (0.2126, 0.0722),
}


def nv12_to_rgb(buf: torch.Tensor, w: int, h: int, full_range: bool = True, matrix: str = "bt601") -> torch.Tensor:
    """buf: uint8 tensor of w*h*3/2 (NV12) on DEV -> float32 RGB (3,h,w) in 0..1."""
    y = buf[: w * h].view(h, w).float()
    uv = buf[w * h:].view(h // 2, w // 2, 2).permute(2, 0, 1).float()
    uv = F.interpolate(uv[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    if full_range:
        y = y / 255.0
        u, v = (uv[0] - 128.0) / 255.0, (uv[1] - 128.0) / 255.0
    else:
        y = (y - 16.0) / 219.0
        u, v = (uv[0] - 128.0) / 224.0, (uv[1] - 128.0) / 224.0
    kr, kb = _MATS[matrix]
    kg = 1 - kr - kb
    r = y + 2 * (1 - kr) * v
    b = y + 2 * (1 - kb) * u
    g = (y - kr * r - kb * b) / kg
    return torch.stack([r, g, b]).clamp_(0, 1)


def rgb_to_yuv420(rgb: torch.Tensor, bits: int = 10) -> bytes:
    """rgb float (3,h,w) 0..1 -> limited-range BT.709 4:2:0, NV12 (8 bit) or P010LE (10 bit) bytes."""
    rgb = rgb.float()
    kr, kb = _MATS["bt709"]
    kg = 1 - kr - kb
    r, g, b = rgb[0], rgb[1], rgb[2]
    y = kr * r + kg * g + kb * b
    u = (b - y) / (2 * (1 - kb))
    v = (r - y) / (2 * (1 - kr))
    uv = F.avg_pool2d(torch.stack([u, v])[None], 2)[0]
    scale = (1 << (bits - 8))
    Y = (16 + 219 * y) * scale
    UV = (128 + 224 * uv) * scale
    Y = Y.round_().clamp_(0, (1 << bits) - 1)
    UV = UV.round_().clamp_(0, (1 << bits) - 1).permute(1, 2, 0).contiguous()  # interleaved
    if bits == 8:
        out = torch.cat([Y.flatten(), UV.flatten()]).to(torch.uint8)
        return _download(out).tobytes()
    # P010: 10 bits in the top of a little-endian uint16. Built as int16 on the GPU (two's complement
    # gives the same bit pattern) so only 2 bytes/sample cross the bus.
    v = torch.cat([Y.flatten(), UV.flatten()]).to(torch.int32) << (16 - bits)
    v = torch.where(v >= 32768, v - 65536, v).to(torch.int16)
    return _download(v).view(np.uint16).tobytes()


_PINNED: dict[tuple, torch.Tensor] = {}


def _download(t: torch.Tensor) -> np.ndarray:
    key = (t.numel(), t.dtype)
    buf = _PINNED.get(key)
    if buf is None:
        buf = _PINNED[key] = torch.empty(t.numel(), dtype=t.dtype, pin_memory=True)
    buf.copy_(t)
    return buf.numpy()


# ----------------------------------------------------------------------------------------------
# projection
# ----------------------------------------------------------------------------------------------
def project_dirs(rig: Rig, cam, dirs: torch.Tensor, margin: float = 0.98, with_edge: bool = False):
    """World directions (...,3) as seen from the camera centre -> stream-frame pixel coords, theta, validity (float).
    with_edge: also return the distance (px) to the nearest edge of the usable image (sensor edge or lens circle)."""
    Rw2c = torch.as_tensor(rig.cam_rot_w2c(cam), device=dirs.device, dtype=dirs.dtype)
    d = dirs @ Rw2c.T
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    rho = torch.sqrt(x * x + y * y)
    theta = torch.atan2(rho, z)
    r = torch.zeros_like(theta)
    tp = theta.clone()
    for c in cam.poly:
        if c != 0.0:
            r = r + c * tp
        tp = tp * theta
    r = r * cam.f
    s = torch.where(rho > 1e-12, r / rho.clamp(min=1e-12), torch.zeros_like(rho))
    u = cam.c[0] + s * x
    v = cam.c[1] + s * y
    valid = (r < cam.circle_r * margin) & (u >= 0) & (u <= TILE_H - 1) & (v >= 0) & (v <= TILE_W - 1)
    tx, ty = rig.upright_to_tile(u, v)
    res = (tx + cam.tile[1] * TILE_W, ty + cam.tile[0] * TILE_H, theta, valid.to(theta.dtype))
    if with_edge:
        edge = torch.minimum(torch.minimum(u, TILE_H - 1 - u), torch.minimum(v, TILE_W - 1 - v))
        edge = torch.minimum(edge, cam.circle_r * margin - r)
        res = res + (edge,)
    return res


def to_grid(gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
    """Stream-frame pixel coords -> grid_sample normalised coords (align_corners=False)."""
    fw, fh = 2 * TILE_W, 2 * TILE_H
    return torch.stack([(gx + 0.5) / fw * 2 - 1, (gy + 0.5) / fh * 2 - 1], -1).float()


# ----------------------------------------------------------------------------------------------
# stitching
# ----------------------------------------------------------------------------------------------
class GpuStitcher:
    """Baseline per-eye stitch on the GPU. eye_cams maps eye name -> camera indices."""

    THETA_MAX = math.radians(96)

    def __init__(self, rig: Rig, width: int, height: int, eye_cams: dict[str, list[int]],
                 view: View = View(), lon_range=(-math.pi, math.pi), feather_deg: float = 12.0, power: float = 4.0):
        self.rig, self.width, self.height = rig, width, height
        dirs = equirect_dirs_t(width, height, lon_range)
        dirs = dirs @ torch.as_tensor(view.matrix(), device=DEV).T
        self.plan: dict[str, list[tuple[int, torch.Tensor, torch.Tensor]]] = {}
        for eye, idxs in eye_cams.items():
            grids, weights = [], []
            for i in idxs:
                cam = rig.cams[i]
                gx, gy, theta, valid = self._project(cam, dirs)
                w = ((self.THETA_MAX - theta) / math.radians(feather_deg)).clamp(min=0) * valid
                weights.append(w ** power)
                grids.append(to_grid(gx, gy))
            W = torch.stack(weights)
            W = W / W.sum(0, keepdim=True).clamp(min=1e-12)
            entries = []
            for i, g, w in zip(idxs, grids, W):
                if w.max() <= 1e-4:
                    continue
                entries.append((rig.cams[i].stream, g[None].float(), w[None, None].float()))
            self.plan[eye] = entries

    def _project(self, cam, dirs):
        return project_dirs(self.rig, cam, dirs)

    @torch.no_grad()
    def render(self, streams: list[torch.Tensor], eye: str) -> torch.Tensor:
        """streams: list of (3,H,W) float32 tensors. Returns (3,h,w) float32.
        Grids must stay float32: half precision would cost ~1.5 px of accuracy across a 3200 px frame."""
        acc = torch.zeros((1, 3, self.height, self.width), device=DEV, dtype=torch.float32)
        for s, grid, w in self.plan[eye]:
            img = F.grid_sample(streams[s][None], grid, mode="bicubic", padding_mode="border", align_corners=False)
            acc += img * w
        return acc[0].clamp_(0, 1)
