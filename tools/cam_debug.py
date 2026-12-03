"""Debug: per-camera contributions (image x weight) for a crop of the ODS left/right eye.

  uv run python tools/cam_debug.py --t 31 --crop 2300,2500,1500,1300 [--eye L]
"""
import argparse, math, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze import hq
from vuze.gpu import DEV, View, nv12_to_rgb
from vuze.rig import LAYOUT, load_rig
from vuze.video import StreamReader

SRC = r"H:\Photos1\2017_07_30 Vuze WBF Day 3\HET_0001\HET_0001.MP4"
ap = argparse.ArgumentParser()
ap.add_argument("--t", type=float, default=31.0); ap.add_argument("--eye", default="L")
ap.add_argument("--yaw", type=float, default=127); ap.add_argument("--pitch", type=float, default=-5)
ap.add_argument("--crop", default="2300,2500,1500,1300"); ap.add_argument("--occ", type=int, default=0)
ap.add_argument("--video", default=SRC); ap.add_argument("--mode", default="vr180", choices=["vr180", "360"])
ap.add_argument("--eye-width", type=int, default=3840)
a = ap.parse_args()
SRC = a.video
x, y, w, h = map(int, a.crop.split(","))
rig = load_rig(str(next(Path(SRC).parent.glob("VUZ*.yml"))), LAYOUT)
rd = [StreamReader(SRC, i, 3200, 2176, a.t, 0.05) for i in range(2)]
streams = [nv12_to_rgb(torch.frombuffer(bytearray(r.read()), dtype=torch.uint8).to(DEV), 3200, 2176) for r in rd]
ew = a.eye_width
if a.mode == "360":
    st = hq.HQStitcher(rig, ew, ew // 2, View(a.yaw, a.pitch, 0), (-math.pi, math.pi), hq.HQOptions(flow_refine=False, occlusion=bool(a.occ)))
else:
    st = hq.HQStitcher(rig, ew, ew, View(a.yaw, a.pitch, 0), (-math.pi / 2, math.pi / 2), hq.HQOptions(flow_refine=False, occlusion=bool(a.occ)))
st.ods.keep_debug = True
L, R = st(streams)
dbg = st.ods.debug[a.eye]
tiles = []
for k in sorted(dbg["imgs"]):
    im = dbg["imgs"][k][:, y:y + h, x:x + w]; wt = dbg["ws"][k][y:y + h, x:x + w]
    if wt.max() < 0.02: continue
    tot = torch.stack([dbg["ws"][j][y:y + h, x:x + w] for j in dbg["ws"]]).sum(0).clamp(min=1e-6)
    frac = (wt / tot)
    v = (im.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1].copy()
    f = (frac.cpu().numpy() * 255).astype(np.uint8)
    v = cv2.resize(v, (w // 3, h // 3)); f = cv2.resize(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR), (w // 3, h // 3))
    cv2.putText(v, f"cam {k}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    tiles.append(np.vstack([v, f]))
out = (L if a.eye == "L" else R)[:, y:y + h, x:x + w]
o = cv2.resize((out.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1], (w // 3, h // 3))
tiles.append(np.vstack([o, np.zeros_like(o)]))
cv2.imwrite("work/hq/cam_debug.jpg", np.hstack(tiles))
print("cams:", sorted(dbg["imgs"]))
