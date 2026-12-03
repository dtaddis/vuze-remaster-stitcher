"""Debug: rectified left image, disparity and confidence of each virtual stereo pair at time t.

  uv run python tools/pair_debug.py --t 31 [--pairs 2,3,4]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze import depth
from vuze.gpu import DEV, nv12_to_rgb
from vuze.rig import LAYOUT, load_rig
from vuze.video import StreamReader

SRC = r"H:\Photos1\2017_07_30 Vuze WBF Day 3\HET_0001\HET_0001.MP4"
ap = argparse.ArgumentParser()
ap.add_argument("--t", type=float, default=31.0)
ap.add_argument("--pairs", default="")
ap.add_argument("--ppd", type=float, default=6.0)
a = ap.parse_args()
rig = load_rig(str(next(Path(SRC).parent.glob("VUZ*.yml"))), LAYOUT)
rd = [StreamReader(SRC, i, 3200, 2176, a.t, 0.05) for i in range(2)]
streams = [nv12_to_rgb(torch.frombuffer(bytearray(r.read()), dtype=torch.uint8).to(DEV), 3200, 2176) for r in rd]
pairs = depth.build_pairs(rig, a.ppd)
sel = [int(x) for x in a.pairs.split(",")] if a.pairs else range(len(pairs))
pds = depth.pair_disparities([pairs[i] for i in sel], streams, iters=12)
for i, pd in zip(sel, pds):
    p = pd.pair
    L = (pd.imgL.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
    disp = pd.disp.cpu().numpy(); conf = pd.conf.cpu().numpy()
    dc = cv2.applyColorMap(np.clip(disp / max(1, np.percentile(disp, 99.5)) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cc = cv2.cvtColor((conf * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(f"work/hq/pair{i}_{p.left}{p.right}.jpg", np.hstack([L, dc, cc]))
    print(i, f"({p.left},{p.right}) facing {p.facing_deg:.0f}  disp p99 {np.percentile(disp, 99):.1f}px  conf>0.5 {np.mean(conf > 0.5) * 100:.0f}%")
