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
ap.add_argument("--backend", default="comfy-flashvsr",
                help="comfy-flashvsr (FlashVSR v1.1 via the ComfyUI node) | flashvsr-plus (OpenImagingLab/FlashVSR_Plus)")
ap.add_argument("--comfy", help="comfy-flashvsr: ComfyUI directory (models/ and custom_nodes/)")
ap.add_argument("--repo", help="flashvsr-plus: repository root (ckpts/, prompt_tensor/)")
ap.add_argument("--model", default="FlashVSR-v1.1")
ap.add_argument("--mode", default="tiny", help="comfy: tiny | tiny-long | full; plus: turbo | base | v1")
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
ap.add_argument("--max-mp", type=float, default=3.7, help="flashvsr-plus: max output megapixels per spatial tile")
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
t0 = time.time()
if a.backend == "flashvsr-plus":
    # FlashVSR+ (hybrid attention): whole lens tiles untiled; frames in as [1,3,F,H,W] in -1..1 at the
    # output size (bicubic-upscaled here), out the same way
    sys.path.insert(0, a.repo)
    from inference import InferenceRequest, build_inference_pipeline  # noqa: E402
    from inference.presets import model_paths_for_mode, stream_config_for_mode  # noqa: E402
    config = stream_config_for_mode(a.mode, device="cuda:0", seed=1)
    pipe = build_inference_pipeline(config, model_paths_for_mode(Path(a.repo), a.mode))
    print(f"model loaded in {time.time() - t0:.0f}s ({a.mode}, attention {config.attn_kernel})", flush=True)

    def _spans(L: int, n: int, ov: int = 128) -> list[tuple[int, int]]:
        """n windows covering 0..L, each a multiple of 128 long (FlashVSR+ needs that), overlapping >= ov."""
        T = -(-(-(-(L + (n - 1) * ov) // n)) // 128) * 128
        if n == 1:
            return [(0, T)]                                                  # T >= L: padded
        return [(round(i * (L - T) / (n - 1)), round(i * (L - T) / (n - 1)) + T) for i in range(n)]

    def _grid(H: int, W: int) -> tuple[list, list]:
        """Fewest spatial tiles with at most --max-mp output megapixels each. Untiled whole lenses
        (3200x2176) need ~20 GiB, which spills out of VRAM on a 24 GB card that also drives a desktop."""
        best = None
        for ny in range(1, 5):
            for nx in range(1, 5):
                ys, xs = _spans(H, ny), _spans(W, nx)
                area = (ys[0][1] - ys[0][0]) * (xs[0][1] - xs[0][0])
                if area <= a.max_mp * 1e6 and (best is None or ny * nx < best[0] or
                                               (ny * nx == best[0] and area < best[1])):
                    best = (ny * nx, area, ys, xs)
        return best[2], best[3]

    def _ramp(L: int, spans: list) -> list[torch.Tensor]:
        """Per-window 1-D blend weights (linear over inner overlaps) that sum to 1 at every position."""
        pos = torch.arange(L, dtype=torch.float32) + 0.5
        ws = []
        for i, (s, e) in enumerate(spans):
            w = torch.ones(L)
            if i > 0:
                ov = spans[i - 1][1] - s
                w = torch.minimum(w, ((pos - s) / max(ov, 1)).clamp(0, 1))
            if i < len(spans) - 1:
                ov = e - spans[i + 1][0]
                w = torch.minimum(w, ((e - pos) / max(ov, 1)).clamp(0, 1))
            w[(pos < s) | (pos > e)] = 0
            ws.append(w.clamp_min(1e-6) * ((pos >= s) & (pos <= e)))
        tot = torch.stack(ws).sum(0)
        return [w / tot for w in ws]

    @torch.no_grad()
    def _sr(frames: np.ndarray) -> torch.Tensor:
        n, h, w = frames.shape[:3]
        H, W = h * a.scale, w * a.scale
        nf = ((n - 1 + 3) // 4) * 4 + 1                                      # FlashVSR+ takes 4k+1 frames
        ys, xs = _grid(H, W)
        wy, wx = _ramp(H, ys), _ramp(W, xs)
        out = torch.zeros((n, H, W, 3), dtype=torch.float16)
        for (y0, y1), wyi in zip(ys, wy):
            for (x0, x1), wxi in zip(xs, wx):
                th, tw = y1 - y0, x1 - x0
                x = torch.empty((1, 3, nf, th, tw), dtype=torch.bfloat16)
                for i in range(nf):
                    f = torch.from_numpy(frames[min(i, n - 1)]).cuda().permute(2, 0, 1)[None].float()
                    f = torch.nn.functional.interpolate(f, size=(H, W), mode="bicubic", align_corners=False)
                    f = torch.nn.functional.pad(f, (0, max(0, x1 - W), 0, max(0, y1 - H)), mode="replicate")
                    x[0, :, i] = (f[0, :, y0:y1, x0:x1] / 127.5 - 1.0).clamp_(-1, 1).to(torch.bfloat16).cpu()
                res = pipe.infer(InferenceRequest(lq_video=x, height=th, width=tw, fps=FPS))
                del x
                y = res.video[0, :, :n, :min(th, H - y0), :min(tw, W - x0)]   # [3,F,h,w] in -1..1
                wt = (wyi[y0:y0 + y.shape[2], None] * wxi[None, x0:x0 + y.shape[3]])[..., None]
                for i in range(n):
                    out[i, y0:y0 + y.shape[2], x0:x0 + y.shape[3]] += (
                        ((y[:, i].float().cpu().permute(1, 2, 0) + 1) / 2) * wt).half()
                del res, y
        return out                                                           # (F,H,W,3) 0..1
else:
    sys.path.insert(0, a.comfy)
    sys.path.insert(0, str(Path(a.comfy) / "custom_nodes"))
    import folder_paths  # noqa: E402,F401  (ComfyUI path registry used by the node)

    nodes = importlib.import_module("ComfyUI-FlashVSR_Ultra_Fast.nodes")
    dit = importlib.import_module("ComfyUI-FlashVSR_Ultra_Fast.src.models.wan_video_dit")
    dit.USE_BLOCK_ATTN = False                       # sparse sage attention
    pipe = nodes.init_pipeline(a.model, a.mode.replace("tiny-long", "tiny_long"), "cuda:0", torch.bfloat16)
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

    def _sr(frames: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(frames).float().div_(255)
        tiled = a.tile_size > 0
        y = nodes.flashvsr(pipe, x, a.scale, True, True, tiled, a.tile_size or 256, a.tile_overlap,
                           False, 2.0, 3.0, 11, 0, False)
        return y[:frames.shape[0]]


def run(frames: np.ndarray) -> np.ndarray:
    """frames (N,H,W,3) uint8 -> (N,H*s,W*s,3) uint8."""
    y = _sr(frames)
    resize = a.out_scale and a.out_scale != a.scale
    h, w = frames.shape[1] * (a.out_scale or a.scale), frames.shape[2] * (a.out_scale or a.scale)
    out = np.empty((y.shape[0], h, w, 3), np.uint8)
    for i in range(0, y.shape[0], 8):                                   # in batches: y can be many GB
        b = y[i:i + 8].float().cuda()
        if resize:
            b = torch.nn.functional.interpolate(b.permute(0, 3, 1, 2), size=(h, w), mode="area").permute(0, 2, 3, 1)
        out[i:i + 8] = b.clamp_(0, 1).mul_(255).add_(0.5).to(torch.uint8).cpu().numpy()
    return out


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
