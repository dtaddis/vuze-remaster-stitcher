"""Stitch a single frame pair (stream0.png, stream1.png) into an equirect per eye, for inspection."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze.rig import load_rig, LAYOUT
from vuze.stitch_basic import BasicStitcher

ap = argparse.ArgumentParser()
ap.add_argument("yml"); ap.add_argument("s0"); ap.add_argument("s1"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=4096)
ap.add_argument("--vr180", action="store_true")
ap.add_argument("--eyes", default="odd:even", help="which camera parity is left:right")
a = ap.parse_args()

rig = load_rig(a.yml, LAYOUT)
streams = [cv2.imread(a.s0), cv2.imread(a.s1)]
left_par, right_par = a.eyes.split(":")
par = {"even": 0, "odd": 1}
eye_cams = {"L": [i for i in range(8) if i % 2 == par[left_par]],
            "R": [i for i in range(8) if i % 2 == par[right_par]]}
if a.vr180:
    lon = (-np.pi / 2, np.pi / 2); W = a.width // 2; H = W
else:
    lon = (-np.pi, np.pi); W = a.width; H = W // 2
st = BasicStitcher(rig, W, H, eye_cams, lon_range=lon)
L, R = st.render(streams, "L"), st.render(streams, "R")
out = np.hstack([L, R]) if a.vr180 else np.vstack([L, R])
cv2.imwrite(a.out, out)
print("wrote", a.out, out.shape)
