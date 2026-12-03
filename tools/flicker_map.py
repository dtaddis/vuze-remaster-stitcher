"""Where does a render flicker? Temporal std of the high-pass (detail) of each frame, for two videos,
written side by side as heat maps: work/hq/flicker_map.jpg (A | B | B-A excess).

  uv run python tools/flicker_map.py a.mp4 b.mp4 [eye: L|R]
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze.ffmpeg import tool, video_info


def stdmap(path, eye="L", scale=4):
    info = video_info(path)
    w, h = info["width"], info["height"]
    W, H = w // scale, h // scale
    p = subprocess.Popen([tool("ffmpeg"), "-v", "error", "-i", path, "-vf", f"scale={W}:{H}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "gray16le", "-"], stdout=subprocess.PIPE)
    n, s1, s2, k = W * H * 2, 0, 0, 0
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        f = np.frombuffer(b, np.uint16).reshape(H, W).astype(np.float32) / 65535
        f = f[:, : W // 2] if eye == "L" else f[:, W // 2:]
        s1 = s1 + f; s2 = s2 + f * f; k += 1
    m = s1 / k
    return np.sqrt(np.maximum(s2 / k - m * m, 0)), m


a, b = sys.argv[1], sys.argv[2]
eye = sys.argv[3] if len(sys.argv) > 3 else "L"
sa, ma = stdmap(a, eye)
sb, mb = stdmap(b, eye)
ex = np.clip(sb - sa, 0, None)
print(f"temporal std mean A {sa.mean() * 1000:.2f}  B {sb.mean() * 1000:.2f}  excess(B-A)>0.01 area {np.mean(ex > 0.01) * 100:.2f}%")
ys, xs = np.unravel_index(np.argsort(ex, axis=None)[-5:], ex.shape)
print("worst excess at (x,y frac):", [(round(x / ex.shape[1], 2), round(y / ex.shape[0], 2)) for x, y in zip(xs, ys)])
heat = lambda s: cv2.applyColorMap(np.clip(s / 0.03 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
gray = cv2.cvtColor((mb * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
over = cv2.addWeighted(gray, 0.5, heat(ex), 0.8, 0)
cv2.imwrite("work/hq/flicker_map.jpg", np.hstack([heat(sa), heat(sb), over]))
