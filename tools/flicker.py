"""Temporal stability of rendered videos: per-frame flicker measured on static pixels.

  uv run python tools/flicker.py a.mp4 b.mp4 ...

For each consecutive frame pair, pixels whose 8x-downscaled change is small (static scene) are
selected and the mean absolute full-resolution change there is reported (x1000, 0..1 scale).
Lower is steadier: depth/texture shimmer shows up here, real motion is excluded.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze.ffmpeg import tool, video_info


def frames(path, w, h, scale=2):
    W, H = w // scale, h // scale
    p = subprocess.Popen([tool("ffmpeg"), "-v", "error", "-i", path, "-vf", f"scale={W}:{H}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "gray16le", "-"], stdout=subprocess.PIPE)
    n = W * H * 2
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint16).reshape(H, W).astype(np.float32) / 65535


def down(a, k=8):
    H, W = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:H, :W].reshape(H // k, k, W // k, k).mean((1, 3))


for path in sys.argv[1:]:
    info = video_info(path)
    prev, vals = None, []
    for f in frames(path, info["width"], info["height"]):
        if prev is not None:
            d = np.abs(f - prev)
            static = np.abs(down(f) - down(prev)) < 0.004
            m = np.kron(static, np.ones((8, 8), bool))
            dd = d[:m.shape[0], :m.shape[1]][m]
            vals.append(dd.mean() * 1000 if dd.size else np.nan)
        prev = f
    v = np.array(vals)
    print(f"{Path(path).name}: frames {len(v) + 1}, static-pixel flicker mean {np.nanmean(v):.2f}  p90 {np.nanpercentile(v, 90):.2f}")
