"""HQ stitch of one frame (with/without SR) for inspection: writes work/hq/*."""
import math, sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze.rig import load_rig, LAYOUT
from vuze.gpu import DEV, View
from vuze.hq import HQStitcher, HQOptions

yml, s0, s1 = sys.argv[1:4]
out = Path("work/hq"); out.mkdir(parents=True, exist_ok=True)
rig = load_rig(yml, LAYOUT)
streams = [torch.from_numpy(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)).to(DEV).permute(2, 0, 1).float() / 255 for f in (s0, s1)]
def np8(t): return cv2.cvtColor((t.permute(1, 2, 0).cpu().numpy() * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2BGR)
W = 3840   # VR180 per eye
for name, sr, fr in [("noflow", None, False), ("flow", None, True)]:
    hq = HQStitcher(rig, W, W, View(yaw=127, pitch=-5), (-math.pi / 2, math.pi / 2), HQOptions(sr_model=sr, flow_refine=fr))
    hq(streams); torch.cuda.synchronize(); t = time.time()
    L, R = hq(streams); torch.cuda.synchronize()
    print(f"{name}: {time.time() - t:.2f}s per frame (VR180 {W}x{W} per eye)")
    cv2.imwrite(str(out / f"{name}_L.png"), np8(L)); cv2.imwrite(str(out / f"{name}_R.png"), np8(R))
