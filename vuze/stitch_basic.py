"""Baseline per-eye stitch: each eye is a feathered blend of the 4 cameras belonging to that eye.

This is roughly what the original Vuze Studio did; it is the reference the better stitchers are measured against.
"""
from __future__ import annotations

import cv2
import numpy as np

from .rig import Rig, equirect_dirs


class BasicStitcher:
    def __init__(self, rig: Rig, width: int, height: int, eye_cams: dict[str, list[int]],
                 lon_range=(-np.pi, np.pi), feather_deg: float = 12.0):
        self.rig = rig
        self.width, self.height = width, height
        dirs = equirect_dirs(width, height, lon_range=lon_range)
        self.maps: dict[str, list[tuple]] = {}
        for eye, idxs in eye_cams.items():
            entries, weights = [], []
            for i in idxs:
                cam = rig.cams[i]
                x, y, theta, valid = rig.project(cam, dirs)
                # weight: prefer the camera whose axis is closest to the ray; feather across the seam.
                w = np.clip((np.radians(90) - theta) / np.radians(feather_deg), 0, None) * valid
                weights.append(w)
                entries.append((cam.stream, x, y))
            W = np.stack(weights)
            # sharpen the choice so that only ~feather_deg wide bands get blended
            W = W ** 4
            W /= np.maximum(W.sum(0, keepdims=True), 1e-9)
            self.maps[eye] = [(s, x, y, w.astype(np.float32)) for (s, x, y), w in zip(entries, W)]

    def render(self, streams: list[np.ndarray], eye: str) -> np.ndarray:
        acc = np.zeros((self.height, self.width, 3), np.float32)
        for s, x, y, w in self.maps[eye]:
            img = cv2.remap(streams[s], x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            acc += img.astype(np.float32) * w[..., None]
        return np.clip(acc, 0, 255).astype(np.uint8)
