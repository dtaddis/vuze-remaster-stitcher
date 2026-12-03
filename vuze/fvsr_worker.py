"""FlashVSR pre-pass worker: super-resolves lens tiles of one Vuze stream over a time range.

Runs in the Python environment that has FlashVSR installed (not this project's), so it must not import
the vuze package. Started by vuze/flashvsr.py; prints "PROGRESS <done> <total>" lines.

FlashVSR is a streaming video model: it needs consecutive frames, and its quality builds up over the
first frames of a run. A clip is processed in chunks of `chunk` frames; each chunk is preceded by `warm`
frames of the previous chunk that are run again (and discarded) so every output frame has history.
Each finished (tile, chunk) is written as its own HEVC 4:4:4 file, so an interrupted pre-pass resumes.
"""
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="comfy-flashvsr", help="comfy-flashvsr (FlashVSR v1.1 via the ComfyUI node)")
ap.add_argument("--comfy", required=True, help="ComfyUI directory (models/ and custom_nodes/)")
ap.add_argument("--model", default="FlashVSR-v1.1")
ap.add_argument("--mode", default="tiny", choices=["tiny", "tiny-long", "full"])
ap.add_argument("--ffmpeg", required=True)
ap.add_argument("--video", required=True)
ap.add_argument("--stream", type=int, required=True)
ap.add_argument("--tiles", required=True, help="e.g. 00,01,11 (row col)")
ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--frames", type=int, required=True)
ap.add_argument("--fps", default="30000/1001")
ap.add_argument("--width", type=int, default=3200)
ap.add_argument("--height", type=int, default=2176)
ap.add_argument("--scale", type=int, default=2, help="FlashVSR scale (it is trained for 4x)")
ap.add_argument("--out-scale", type=int, default=0, help="stored scale (area-downsampled from --scale); 0 = same")
ap.add_argument("--chunk", type=int, default=77)
ap.add_argument("--warm", type=int, default=24)
ap.add_argument("--tile-size", type=int, default=384, help="DiT spatial tile (input pixels); 0 = untiled")
ap.add_argument("--tile-overlap", type=int, default=32)
ap.add_argument("--cq", type=int, default=12)
ap.add_argument("--out", required=True)
a = ap.parse_args()

out_dir = Path(a.out)
out_dir.mkdir(parents=True, exist_ok=True)
tiles = [(int(t[0]), int(t[1])) for t in a.tiles.split(",") if t]
TW, TH = a.width // 2, a.height // 2
n_chunks = (a.frames + a.chunk - 1) // a.chunk
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_n, _, _d = a.fps.partition("/")
FPS = float(_n) / float(_d or 1)


def chunk_path(rc, k):
    return out_dir / f"t{rc[0]}{rc[1]}_{k:04d}.mkv"


todo = [k for k in range(n_chunks) if not all(chunk_path(rc, k).exists() for rc in tiles)]
total = n_chunks * len(tiles)
done = total - len(todo) * len(tiles)
print(f"PROGRESS {done} {total}", flush=True)
if not todo:
    sys.exit(0)

# ---- model ------------------------------------------------------------------------------------
sys.path.insert(0, a.comfy)
sys.path.insert(0, str(Path(a.comfy) / "custom_nodes"))
import folder_paths  # noqa: E402,F401  (ComfyUI path registry used by the node)

nodes = importlib.import_module("ComfyUI-FlashVSR_Ultra_Fast.nodes")
dit = importlib.import_module("ComfyUI-FlashVSR_Ultra_Fast.src.models.wan_video_dit")
dit.USE_BLOCK_ATTN = False                       # sparse sage attention
t0 = time.time()
pipe = nodes.init_pipeline(a.model, a.mode.replace("tiny-long", "tiny_long"), "cuda:0", torch.bfloat16)
print(f"model loaded in {time.time() - t0:.0f}s", flush=True)


def run(frames: np.ndarray) -> np.ndarray:
    """frames (N,H,W,3) uint8 -> (N,H*s,W*s,3) uint8."""
    x = torch.from_numpy(frames).float().div_(255)
    tiled = a.tile_size > 0
    y = nodes.flashvsr(pipe, x, a.scale, True, True, tiled, a.tile_size or 256, a.tile_overlap,
                       False, 2.0, 3.0, 11, 0, False)
    y = y[:frames.shape[0]]
    if a.out_scale and a.out_scale != a.scale:
        h, w = frames.shape[1] * a.out_scale, frames.shape[2] * a.out_scale
        y = torch.cat([torch.nn.functional.interpolate(y[i:i + 8].permute(0, 3, 1, 2).float().cuda(), size=(h, w),
                                                       mode="area").permute(0, 2, 3, 1).cpu() for i in range(0, y.shape[0], 8)])
    return (y.float().clamp_(0, 1).mul_(255).add_(0.5)).to(torch.uint8).numpy()


def encode(path: Path, frames: np.ndarray):
    h, w = frames.shape[1:3]
    tmp = path.with_suffix(".part.mkv")
    cmd = [a.ffmpeg, "-v", "error", "-y", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", a.fps, "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=pc",
           "-c:v", "hevc_nvenc", "-preset", "p5", "-pix_fmt", "yuv444p", "-rc", "vbr", "-cq", str(a.cq), "-b:v", "0",
           "-color_range", "pc", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(tmp)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    p.stdin.write(np.ascontiguousarray(frames).tobytes())
    p.stdin.close()
    err = p.stderr.read().decode(errors="replace")
    if p.wait() != 0:
        raise RuntimeError(f"encode failed: {err}")
    os.replace(tmp, path)


# ---- decode the needed range once, chunk by chunk ---------------------------------------------
first = max(0, todo[0] * a.chunk - a.warm)
dec = subprocess.Popen([a.ffmpeg, "-v", "error", "-nostdin", "-hwaccel", "cuda", "-ss", f"{a.start + first / FPS:.6f}",
                        "-i", a.video, "-map", f"0:v:{a.stream}", "-frames:v", str(a.frames - first),
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
fbytes = a.width * a.height * 3
buf: dict[int, np.ndarray] = {}               # frame index -> (len(tiles), TH, TW, 3)
next_idx = first


def read_until(idx: int):
    global next_idx
    while next_idx <= idx:
        b = dec.stdout.read(fbytes)
        if len(b) < fbytes:
            raise RuntimeError(f"decode ended at frame {next_idx}")
        f = np.frombuffer(b, np.uint8).reshape(a.height, a.width, 3)
        buf[next_idx] = np.stack([f[r * TH:(r + 1) * TH, c * TW:(c + 1) * TW] for r, c in tiles])
        next_idx += 1


t_start = time.time()
for k in todo:
    s, e = k * a.chunk, min((k + 1) * a.chunk, a.frames)
    w0 = max(0, s - a.warm)
    read_until(e - 1)
    for key in [i for i in buf if i < w0]:
        del buf[key]
    stack = np.stack([buf[i] for i in range(w0, e)], 1)          # (tiles, N, TH, TW, 3)
    for ti, rc in enumerate(tiles):
        path = chunk_path(rc, k)
        if not path.exists():
            y = run(stack[ti])
            encode(path, y[s - w0:])
        done += 1
        el = time.time() - t_start
        print(f"PROGRESS {done} {total} {el:.0f}", flush=True)
dec.kill()
