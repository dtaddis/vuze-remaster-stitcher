"""Run the depth stage on one frame pair and write diagnostics to work/depth/."""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze.rig import load_rig, LAYOUT
from vuze.gpu import DEV
from vuze import depth

yml, s0, s1 = sys.argv[1:4]
out = Path("work/depth"); out.mkdir(parents=True, exist_ok=True)
rig = load_rig(yml, LAYOUT)
streams = [torch.from_numpy(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)).to(DEV).permute(2, 0, 1).float() / 255 for f in (s0, s1)]
pairs = depth.build_pairs(rig)
depth.raft()
torch.cuda.synchronize(); t = time.time()
pds = depth.pair_disparities(pairs, streams)
torch.cuda.synchronize(); t1 = time.time()
rng, w = depth.fuse_range_pano(pds)
torch.cuda.synchronize(); t2 = time.time()
print(f"disparity {t1 - t:.2f}s  fusion {t2 - t1:.3f}s")
def save(name, img): cv2.imwrite(str(out / name), img)
for pd in pds:
    p = pd.pair
    m = pd.conf > 0.5
    vf = pd.vflow[m]
    print(f"pair {p.left}->{p.right} facing {p.facing_deg:6.1f} base {p.baseline:5.1f}mm size {tuple(pd.disp.shape)} "
          f"conf>0.5 {m.float().mean():.2f}  vflow median {vf.median():+.2f} p90|v| {vf.abs().quantile(0.9):.2f}  disp p50 {pd.disp[m].median():.1f}")
    L = (pd.imgL.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
    d = pd.disp.cpu().numpy(); d = cv2.applyColorMap(np.clip(d / 60 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    d = (d * pd.conf.cpu().numpy()[..., None]).astype(np.uint8)
    save(f"pair_{p.left}{p.right}.jpg", np.hstack([L, d]))
inv = (1000 / rng).cpu().numpy()
vis = cv2.applyColorMap(np.clip(inv / 3 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
save("range_pano.jpg", vis)
np.save(out / "range_pano.npy", rng.cpu().numpy())
