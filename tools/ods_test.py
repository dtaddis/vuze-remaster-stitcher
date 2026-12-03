"""Depth-based ODS vs basic stitch on one frame pair; writes work/ods/*."""
import math, sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze.rig import load_rig, LAYOUT
from vuze.gpu import DEV, GpuStitcher
from vuze.pipeline import EYES
from vuze import depth
from vuze.ods import OdsRenderer
from vuze.color import Photometric

yml, s0, s1 = sys.argv[1:4]
W = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
out = Path("work/ods"); out.mkdir(parents=True, exist_ok=True)
rig = load_rig(yml, LAYOUT)
streams = [torch.from_numpy(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)).to(DEV).permute(2, 0, 1).float() / 255 for f in (s0, s1)]
pairs = depth.build_pairs(rig)
pds = depth.pair_disparities(pairs, streams)
rng, _ = depth.fuse_range_pano(pds, width=2048)
ods = OdsRenderer(rig, W, W // 2)
pm = Photometric(); pm.fit(rig, pds, streams); print(pm.describe())
centre = OdsRenderer(rig, 2048, 1024, ipd_mm=0.0)
guide = centre.render(streams, rng, "L", photometric=pm)
rng = depth.refine_range(rng, guide)
inv = (1000 / rng).cpu().numpy()
cv2.imwrite("work/ods/range_refined.jpg", cv2.applyColorMap(np.clip(inv / 3 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO))
torch.cuda.synchronize(); t = time.time()
L, R = ods.render(streams, rng, "L", photometric=pm), ods.render(streams, rng, "R", photometric=pm)
torch.cuda.synchronize(); print(f"ods render {time.time() - t:.2f}s")
basic = GpuStitcher(rig, W, W // 2, EYES)
bL, bR = basic.render(streams, "L"), basic.render(streams, "R")
def np8(t): return (t.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)[..., ::-1]
for name, (a, b) in {"ods": (L, R), "basic": (bL, bR)}.items():
    cv2.imwrite(str(out / f"{name}_ou.png"), np.vstack([np8(a), np8(b)]))
    # disparity check: horizontal flow R->L... measure with RAFT on a downscaled pair
    a2 = torch.nn.functional.interpolate(a[None], size=(1024, 2048), mode="area")
    b2 = torch.nn.functional.interpolate(b[None], size=(1024, 2048), mode="area")
    f = depth.flow(a2, b2)[0]   # L->R: near objects move left in R => negative x flow
    fx, fy = f[0].cpu().numpy(), f[1].cpu().numpy()
    band = slice(300, 724)
    cols = np.array_split(np.arange(2048), 16)
    print(name, "per-22.5deg sector median L->R x-flow (neg = correct):",
          " ".join(f"{np.median(fx[band, c]):+5.1f}" for c in cols), "| |vflow| p90", f"{np.quantile(np.abs(fy[band]), 0.9):.2f}")
