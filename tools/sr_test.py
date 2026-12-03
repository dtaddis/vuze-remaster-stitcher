"""Compare SR models on one fisheye tile; writes work/sr/compare_*.jpg."""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze.gpu import DEV
from vuze.sr import Upscaler

frame, tx, ty = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
crops = [tuple(map(int, c.split(","))) for c in sys.argv[4:]]   # x,y,w,h in tile coords
out = Path("work/sr"); out.mkdir(parents=True, exist_ok=True)
img = cv2.cvtColor(cv2.imread(frame), cv2.COLOR_BGR2RGB)[ty * 1088:(ty + 1) * 1088, tx * 1600:(tx + 1) * 1600]
x = torch.from_numpy(img).to(DEV).permute(2, 0, 1).float() / 255
results = {"bicubic": F.interpolate(x[None], scale_factor=2, mode="bicubic", align_corners=False)[0].clamp(0, 1)}
for name in sys.argv[5].split("+") if False else ["realesrgan-x2"]:
    up = Upscaler(name)
    up(x[:, :256, :256]); torch.cuda.synchronize(); t = time.time()
    results[name] = up(x); torch.cuda.synchronize()
    print(f"{name}: {time.time() - t:.2f}s per tile")
    del up; torch.cuda.empty_cache()
def np8(t): return cv2.cvtColor((t.permute(1, 2, 0).cpu().numpy() * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2BGR)
for i, (cx, cy, cw, ch) in enumerate(crops):
    tiles = []
    for name, r in results.items():
        c = np8(r)[cy * 2:(cy + ch) * 2, cx * 2:(cx + cw) * 2]
        cv2.putText(c, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(c)
    cv2.imwrite(str(out / f"compare_{i}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
for name, r in results.items():
    torch.save(r.half().cpu(), out / f"tile_{name}.pt")
