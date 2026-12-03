"""Temporal consistency of rendered videos for a moving camera: flow-warped frame difference.

  uv run python tools/warp_error.py a.mp4 b.mp4 ... [--eye L] [--size 960]

Each frame is compared with the previous frame warped onto it by optical flow (RAFT), on pixels where
forward and backward flow agree (no occlusion). Shimmer, flicker and texture swimming raise it; real
motion (camera or people) does not. Reported x1000 on 0..1 values: mean, and mean over the high-detail
pixels (where SR shimmer shows).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze import depth
from vuze.ffmpeg import tool, video_info
from vuze.gpu import DEV
from vuze.temporal import _warp


def frames(path, eye, size):
    info = video_info(path)
    w, h = info["width"], info["height"]
    sbs = w >= 2 * h - 2            # 180 LR side by side; otherwise over-under
    crop = (f"crop={w // 2}:{h}:{0 if eye == 'L' else w // 2}:0" if sbs else
            f"crop={w}:{h // 2}:0:{0 if eye == 'L' else h // 2}")
    W = size; H = size if sbs else size // 2
    p = subprocess.Popen([tool("ffmpeg"), "-v", "error", "-i", path, "-vf", f"{crop},scale={W}:{H}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"], stdout=subprocess.PIPE)
    n = W * H * 6
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield torch.from_numpy(np.frombuffer(b, np.uint16).reshape(H, W, 3).astype(np.float32) / 65535).permute(2, 0, 1)


ap = argparse.ArgumentParser()
ap.add_argument("videos", nargs="+"); ap.add_argument("--eye", default="L"); ap.add_argument("--size", type=int, default=960)
a = ap.parse_args()
for path in a.videos:
    prev = None; errs = []; derrs = []
    for f in frames(path, a.eye, a.size):
        f = f.to(DEV)[None]
        if prev is not None:
            fl = depth.flow(torch.cat([f, prev]), torch.cat([prev, f]), 12)       # cur->prev, prev->cur
            fw, bw = fl[:1], fl[1:]
            wp, inside = _warp(prev, fw)
            back, _ = _warp(bw, fw)                                                 # fb consistency
            ok = ((fw + back).norm(dim=1, keepdim=True) < 0.5 + 0.05 * fw.norm(dim=1, keepdim=True)) & (inside > 0)
            d = (wp - f).abs().mean(1, keepdim=True)
            lum = f.mean(1, keepdim=True)
            hf = (lum - F.avg_pool2d(lum, 5, 1, 2)).abs()
            det = ok & (hf > 0.02)
            errs.append(float(d[ok].mean())); derrs.append(float(d[det].mean()) if det.any() else 0.0)
        prev = f
    print(f"{Path(path).name}: warp error x1000 mean {np.mean(errs) * 1000:.2f}  detail {np.mean(derrs) * 1000:.2f}  ({len(errs)} pairs)")
