"""Brute-force which tile is which camera, how tiles are rotated, and the R convention,
by maximising photometric agreement of all cameras projected into a common equirect."""
import itertools, sys
import cv2, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from vuze.rig import load_rig, equirect_dirs

yml, f0, f1 = sys.argv[1:4]
streams = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in (f0, f1)]
W, H = 720, 360
dirs = equirect_dirs(W, H)
tiles = [(s, r, c) for s in range(2) for r in range(2) for c in range(2)]
rows = [(0, 0), (0, 1), (1, 0), (1, 1)]

def score(rig):
    samples, masks = [], []
    for cam in rig.cams:
        x, y, th, v = rig.project(cam, dirs)
        v &= th < np.radians(85)
        img = cv2.remap(streams[cam.stream], x, y, cv2.INTER_LINEAR)
        g = cv2.Laplacian(cv2.GaussianBlur(img, (0, 0), 1.0), cv2.CV_32F)
        samples.append(g); masks.append(v)
    tot, n = 0.0, 0
    for a in range(8):
        for b in range(a + 1, 8):
            if a // 2 == b // 2:
                continue  # skip stereo partners, they overlap almost fully anyway
            m = masks[a] & masks[b]
            if m.sum() < 500:
                continue
            p, q = samples[a][m], samples[b][m]
            p = p - p.mean(); q = q - q.mean()
            zncc = (p * q).sum() / (np.sqrt((p * p).sum() * (q * q).sum()) + 1e-9)
            tot += zncc * m.sum(); n += m.sum()
    return tot / max(n, 1), n

results = []
for wfc in (True, False):
    for rot in ("ccw", "cw"):
        for perm in itertools.permutations(range(4)):
            for swap in (False, True):
                layout = {}
                for pair, ri in enumerate(perm):
                    s, r = rows[ri]
                    a, b = (1, 0) if swap else (0, 1)
                    layout[2 * pair] = (s, r, a); layout[2 * pair + 1] = (s, r, b)
                rig = load_rig(yml, layout, world_from_cam=wfc, tile_rotation=rot)
                sc, n = score(rig)
                results.append((sc, n, wfc, rot, perm, swap))
results.sort(key=lambda t: -t[0])
for r in results[:8]:
    print(f"score={r[0]:.4f} overlap={r[1]} world_from_cam={r[2]} rot={r[3]} pair->row={r[4]} swapcols={r[5]}")
