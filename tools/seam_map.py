"""Debug: overlay the lens blend zones (where two cameras are mixed) on an HQ render of one frame.

  uv run python tools/seam_map.py --video X.MP4 --t 10 [--yaw 0 --pitch 0 --eye L]
"""
import argparse, math, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze import hq
from vuze.gpu import DEV, View, nv12_to_rgb
from vuze.rig import LAYOUT, load_rig
from vuze.video import StreamReader

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--t", type=float, default=10)
ap.add_argument("--yaw", type=float, default=0); ap.add_argument("--pitch", type=float, default=0)
ap.add_argument("--eye", default="L"); ap.add_argument("--size", type=int, default=1920)
ap.add_argument("--out", default="work/hq/seam_map.jpg")
a = ap.parse_args()
rig = load_rig(str(next(Path(a.video).parent.glob("VUZ*.yml"))), LAYOUT)
rd = [StreamReader(a.video, i, 3200, 2176, a.t, 0.05) for i in range(2)]
streams = [nv12_to_rgb(torch.frombuffer(bytearray(r.read()), dtype=torch.uint8).to(DEV), 3200, 2176) for r in rd]
st = hq.HQStitcher(rig, a.size, a.size, View(a.yaw, a.pitch, 0), (-math.pi / 2, math.pi / 2), hq.HQOptions(temporal_denoise=0))
st.ods.keep_debug = True
L, R = st(streams)
dbg = st.ods.debug[a.eye]
keys = sorted(dbg["ws"])
W = torch.stack([dbg["ws"][k] for k in keys]); W = W / W.sum(0, keepdim=True).clamp(min=1e-6)
top2 = W.topk(2, dim=0).values
mix = (top2[1] / top2[0].clamp(min=1e-6)).cpu().numpy()      # 0 = one camera, 1 = 50/50
img = ((L if a.eye == "L" else R).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1].copy()
ov = img.copy(); ov[mix > 0.15] = (0.5 * ov[mix > 0.15] + [0, 0, 127]).astype(np.uint8)
best = W.argmax(0).cpu().numpy()
edge = (np.abs(np.diff(best, axis=0, prepend=best[:1])) + np.abs(np.diff(best, axis=1, prepend=best[:, :1]))) > 0
ov[edge] = (0, 255, 255)
cv2.imwrite(a.out, ov)
print("cams", keys, "blend fraction", float((mix > 0.15).mean()))
