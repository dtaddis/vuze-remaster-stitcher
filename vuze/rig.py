"""Vuze rig model: factory calibration loading, tile layout, fisheye projection.

Conventions
-----------
World frame (as used by the factory YAML): x right, y down, z forward (CAM_0/1 look along +z).
Equirect: longitude lon in [-pi, pi) left->right, latitude lat in [+pi/2 (up), -pi/2 (down)] top->bottom.
    dir = (cos(lat) sin(lon), -sin(lat), cos(lat) cos(lon))
Lens model: Kannala-Brandt style, r = f * sum_i c_i * theta^(i+1)   (c_0 = 1, odd powers only in practice)
Each calibrated camera image is portrait 1088x1600 ("upright"); in the MP4 each tile is stored 1600x1088,
rotated by 90 degrees.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

TILE_W, TILE_H = 1600, 1088          # tile as stored in the video stream
UP_W, UP_H = 1088, 1600              # upright calibrated image size


@dataclass
class Camera:
    idx: int
    K: np.ndarray
    R: np.ndarray            # 3x3 as stored in YAML
    C: np.ndarray            # camera centre, mm, world frame
    poly: np.ndarray         # c_0..c_10 of r(theta)/f
    circle_c: np.ndarray
    circle_r: float
    fov_deg: float
    # layout
    stream: int = 0
    tile: tuple[int, int] = (0, 0)   # (row, col) within the 2x2 grid

    @property
    def f(self) -> float:
        return float(self.K[0, 0])

    @property
    def c(self) -> np.ndarray:
        return self.K[:2, 2]

    def r_of_theta(self, theta: np.ndarray) -> np.ndarray:
        out = np.zeros_like(theta)
        tp = theta.copy()
        for c in self.poly:
            if c != 0.0:
                out += c * tp
            tp = tp * theta
        return self.f * out


@dataclass
class Rig:
    cams: list[Camera]
    world_from_cam: bool = True      # True: d_world = R @ d_cam ; False: d_cam = R @ d_world
    tile_rotation: str = "ccw"       # how a stored tile is rotated to become upright
    meta: dict = field(default_factory=dict)

    def cam_rot_w2c(self, cam: Camera) -> np.ndarray:
        """Rotation taking world directions into camera directions."""
        return cam.R.T if self.world_from_cam else cam.R

    def axis_world(self, cam: Camera) -> np.ndarray:
        return self.cam_rot_w2c(cam).T @ np.array([0.0, 0.0, 1.0])

    # --- tile <-> upright coordinates ---------------------------------------------------
    def upright_to_tile(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.tile_rotation == "ccw":     # upright = tile rotated 90 deg CCW
            return (TILE_W - 1) - v, u
        if self.tile_rotation == "cw":
            return v, (TILE_H - 1) - u
        raise ValueError(self.tile_rotation)

    # --- projection ---------------------------------------------------------------------
    def project(self, cam: Camera, dirs_world: np.ndarray, margin: float = 0.98):
        """dirs_world: (...,3). Returns stream-tile pixel coords (x, y), theta and validity mask."""
        d = dirs_world @ self.cam_rot_w2c(cam).T
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        rho = np.sqrt(x * x + y * y)
        theta = np.arctan2(rho, z)
        r = cam.r_of_theta(theta)
        s = np.where(rho > 1e-12, r / np.maximum(rho, 1e-12), 0.0)
        u = cam.c[0] + s * x
        v = cam.c[1] + s * y
        valid = (r < cam.circle_r * margin) & (theta < np.radians(100))
        valid &= (u >= 0) & (u <= UP_W - 1) & (v >= 0) & (v <= UP_H - 1)
        tx, ty = self.upright_to_tile(u, v)
        tx = tx + cam.tile[1] * TILE_W
        ty = ty + cam.tile[0] * TILE_H
        return tx.astype(np.float32), ty.astype(np.float32), theta, valid


def _seq(node) -> np.ndarray:
    return np.array([node.at(k).real() for k in range(node.size())])


def load_rig(yml: str | Path, layout: dict[int, tuple[int, int, int]] | None = None, **kw) -> Rig:
    if str(yml).lower().endswith(".json"):             # refined calibration (selfcal.py): base + corrections
        import json
        from .selfcal import apply_corrections
        data = json.loads(Path(yml).read_text())
        return apply_corrections(load_rig(data["base"], layout, **kw), data)
    fs = cv2.FileStorage(str(yml), cv2.FILE_STORAGE_READ)
    root = fs.getNode("CamModel_V2_Set")
    cams = []
    old_format = root.getNode("CAM_0").getNode("CamCenter").empty()
    for i in range(8):
        n = root.getNode(f"CAM_{i}")
        R = n.getNode("R").mat()
        if old_format:
            # 2017 Vuze Studio format: Kannala-Brandt k1..k4 as one vector, camera 0 at the origin.
            # Same camera model: r = f (theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9)
            k = _seq(n.getNode("DistortionCoeffs"))
            poly = np.zeros(11); poly[0] = 1.0; poly[2:10:2] = k[:4]
            C = -R.T @ n.getNode("t").mat().ravel()
        elif n.getNode("VERSION").empty():
            # 2018-19 Vuze Studio format: has CamCenter, but its DistortionCoeffs_0..9 are the VERSION 3
            # series shifted by one (the leading 1 of theta is implicit). It also has the k1..k4 vector.
            k = _seq(n.getNode("DistortionCoeffs")) if not n.getNode("DistortionCoeffs").empty() else np.zeros(0)
            poly = np.zeros(11); poly[0] = 1.0
            if len(k) >= 4 and np.any(k[:4]):
                poly[2:10:2] = k[:4]
            else:
                poly[1:11] = [n.getNode(f"DistortionCoeffs_{j}").real() for j in range(10)]
            C = n.getNode("CamCenter").mat().ravel()
        else:
            poly = np.array([n.getNode(f"DistortionCoeffs_{j}").real() for j in range(11)])
            C = n.getNode("CamCenter").mat().ravel()
        cc = n.getNode("ImageCircleCenter")
        fov = n.getNode("Fov_deg")
        cams.append(Camera(
            idx=i,
            K=n.getNode("K").mat(),
            R=R,
            C=C,
            poly=poly,
            circle_c=_seq(cc) if cc.isSeq() else np.array(cc.mat()).ravel(),
            circle_r=n.getNode("ImageCircleRadius").real(),
            fov_deg=fov.real() if not fov.empty() else 104.0,
        ))
    if old_format:                       # re-centre on the rig centre, as the newer format does
        mean = np.mean([c.C for c in cams], axis=0)
        for c in cams:
            c.C = c.C - mean
    fs.release()
    layout = layout or DEFAULT_LAYOUT
    for c in cams:
        c.stream, r, col = layout[c.idx]
        c.tile = (r, col)
    return Rig(cams=cams, **kw)


# camera index -> (stream, row, col), naive guess
DEFAULT_LAYOUT = {
    0: (0, 0, 0), 1: (0, 0, 1), 2: (0, 1, 0), 3: (0, 1, 1),
    4: (1, 0, 0), 5: (1, 0, 1), 6: (1, 1, 0), 7: (1, 1, 1),
}

# Layout found by tools/probe_layout.py on HET_0001 (world_from_cam=True, tile_rotation="ccw"):
# cameras are numbered in reverse of the stream/tile order, and even cameras sit in the right-hand column.
LAYOUT = {
    6: (0, 0, 1), 7: (0, 0, 0),
    4: (0, 1, 1), 5: (0, 1, 0),
    2: (1, 0, 1), 3: (1, 0, 0),
    0: (1, 1, 1), 1: (1, 1, 0),
}


def equirect_dirs(width: int, height: int, lon_range=(-np.pi, np.pi), lat_range=(np.pi / 2, -np.pi / 2)) -> np.ndarray:
    lon = lon_range[0] + (np.arange(width) + 0.5) / width * (lon_range[1] - lon_range[0])
    lat = lat_range[0] + (np.arange(height) + 0.5) / height * (lat_range[1] - lat_range[0])
    lon, lat = np.meshgrid(lon, lat)
    cl = np.cos(lat)
    return np.stack([cl * np.sin(lon), -np.sin(lat), cl * np.cos(lon)], axis=-1)
