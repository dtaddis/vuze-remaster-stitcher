"""Debug: the HQ stitcher's depth (inverse range) for an output view, next to the centre-eye render.

  uv run python tools/depth_view.py --t 31 --yaw 127 --pitch -5 --out work/hq/depthview
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze import hq
from vuze.gpu import DEV, View, nv12_to_rgb
from vuze.ods import OdsRenderer
from vuze.rig import LAYOUT, load_rig
from vuze.video import StreamReader

SRC = r"H:\Photos1\2017_07_30 Vuze WBF Day 3\HET_0001\HET_0001.MP4"
ap = argparse.ArgumentParser()
ap.add_argument("--t", type=float, default=31.0)
ap.add_argument("--yaw", type=float, default=127); ap.add_argument("--pitch", type=float, default=-5)
ap.add_argument("--size", type=int, default=1600)
ap.add_argument("--out", default="work/hq/depthview")
a = ap.parse_args()
rig = load_rig(str(next(Path(SRC).parent.glob("VUZ*.yml"))), LAYOUT)
rd = [StreamReader(SRC, i, 3200, 2176, a.t, 0.05) for i in range(2)]
streams = [nv12_to_rgb(torch.frombuffer(r.read(), dtype=torch.uint8).to(DEV), 3200, 2176) for r in rd]
st = hq.HQStitcher(rig, 256, 256, View(), (-math.pi / 2, math.pi / 2), hq.HQOptions(flow_refine=False))
st(streams)
rng = st.last_range
view = OdsRenderer(rig, a.size, a.size, View(a.yaw, a.pitch, 0), (-math.pi / 2, math.pi / 2), ipd_mm=0)
img = view.render(streams, rng, "L", photometric=st.pm)
d, o, r = view._rays(slice(0, a.size), "L")
inv = view._lookup((1000.0 / rng)[None, None], d)
inv = (1000.0 / inv).cpu().numpy()                                 # 1/m
col = cv2.applyColorMap(np.clip(inv / 3 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
im = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
cv2.imwrite(a.out + ".jpg", np.hstack([im, cv2.addWeighted(im, 0.35, col, 0.65, 0)]))
print("inv depth (1/m) p5/p50/p95:", np.percentile(inv, [5, 50, 95]).round(2))
