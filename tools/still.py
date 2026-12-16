"""Render one frame with the pipeline and save the left eye (or both) plus optional crops.

  uv run python tools/still.py --t 31 --yaw 127 --pitch -5 [--basic] [--sr realesrgan-x2] [--crop x,y,w,h ...] --out work/hq/x
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze.pipeline import RenderSettings, still
from vuze.profiles import adjacent

SRC = r"H:\Photos1\2017_07_30 Vuze WBF Day 3\HET_0001\HET_0001.MP4"
ap = argparse.ArgumentParser()
ap.add_argument("--video", default=SRC)
ap.add_argument("--calib", help="override automatic camera calibration")
ap.add_argument("--t", type=float, default=31.0)
ap.add_argument("--mode", default="180")
ap.add_argument("--eye-width", type=int, default=4096)
ap.add_argument("--yaw", type=float, default=127); ap.add_argument("--pitch", type=float, default=-5)
ap.add_argument("--basic", action="store_true")
ap.add_argument("--layered-depth", action="store_true", help="test two depths at silhouettes in HQ mode")
ap.add_argument("--native-pair", action="store_true", help="preserve the physical stereo pair in aligned HQ VR180")
ap.add_argument("--sr"); ap.add_argument("--no-flow", action="store_true")
ap.add_argument("--crop", action="append", default=[], help="x,y,w,h in left-eye pixels")
ap.add_argument("--out", default="work/hq/still")
a = ap.parse_args()

cal = a.calib or adjacent(Path(a.video))
if not cal:
    sys.exit("no calibration file found; pass --calib")
s = RenderSettings(mode=a.mode, eye_width=a.eye_width, yaw=a.yaw, pitch=a.pitch,
                   stitch="basic" if a.basic else "hq", sr_model=a.sr, flow_refine=not a.no_flow,
                   native_pair=a.native_pair, layered_depth=a.layered_depth)
L, R = still(a.video, str(cal), a.t, s)
np8 = lambda t: (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)[..., ::-1]
l, r = np8(L), np8(R)
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out) + "_L.png", l); cv2.imwrite(str(out) + "_R.png", r)
small = cv2.resize(l, (1600, int(1600 * l.shape[0] / l.shape[1])), interpolation=cv2.INTER_AREA)
cv2.imwrite(str(out) + "_L_small.jpg", small)
for i, c in enumerate(a.crop):
    x, y, w, h = map(int, c.split(","))
    cv2.imwrite(f"{out}_crop{i}.png", np.hstack([l[y:y + h, x:x + w], r[y:y + h, x:x + w]]))
print("saved", out)
