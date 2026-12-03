"""Per-stage timing of the HQ stitcher on real decoded frames.

  uv run python tools/profile_hq.py [eye_width] [sr_model]
"""
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze import depth, hq, ods
from vuze.gpu import DEV, View, nv12_to_rgb
from vuze.rig import LAYOUT, load_rig
from vuze.video import StreamReader

SRC = r"H:\Photos1\2017_07_30 Vuze WBF Day 3\HET_0001\HET_0001.MP4"
CAL = next(Path(SRC).parent.glob("VUZ*.yml"))
W = int(sys.argv[1]) if len(sys.argv) > 1 else 3840
SR = sys.argv[2] if len(sys.argv) > 2 else None

rig = load_rig(str(CAL), LAYOUT)
readers = [StreamReader(SRC, i, 3200, 2176, 30.0, 0.3) for i in range(2)]
frames = []
while True:
    b = [r.read() for r in readers]
    if any(x is None for x in b):
        break
    frames.append([nv12_to_rgb(torch.frombuffer(x, dtype=torch.uint8).to(DEV), 3200, 2176) for x in b])

T = {}


def timed(name, fn):
    def wrap(*a, **k):
        torch.cuda.synchronize(); t = time.time()
        r = fn(*a, **k)
        torch.cuda.synchronize(); T[name] = T.get(name, 0) + time.time() - t
        return r
    return wrap


depth.pair_disparities = timed("disparity", depth.pair_disparities)
hq.depth.pair_disparities = depth.pair_disparities
hq.depth.fuse_range_pano = timed("fuse", depth.fuse_range_pano)
hq.depth.refine_range = timed("refine", depth.refine_range)
hq.upscale_stream_detail = timed("sr", hq.upscale_stream_detail)
ods.OdsRenderer._flow_blend = timed("flow_blend", ods.OdsRenderer._flow_blend)
ods.OdsRenderer.render = timed("ods_render(all)", ods.OdsRenderer.render)

opts = hq.HQOptions(sr_model=SR)
st = hq.HQStitcher(rig, W, W, View(127, -5, 0), (-math.pi / 2, math.pi / 2), opts)
st(frames[0])                     # warm-up (model loading, cudnn autotune)
T.clear()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize(); t0 = time.time()
n = len(frames) - 1
for f in frames[1:]:
    st(f)
torch.cuda.synchronize()
tot = (time.time() - t0) / n
print(f"eye {W}, sr={SR}: {tot:.2f} s/frame over {n} frames; peak alloc {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
      f"reserved {torch.cuda.memory_reserved() / 2**30:.1f} GB")
for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
    print(f"  {k:18s} {v / n:6.2f} s")
