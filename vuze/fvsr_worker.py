"""FlashVSR pre-pass worker: super-resolves lens tiles of one Vuze stream over a time range.

Runs in the Python environment that has FlashVSR installed (not this project's), so it must not import
the vuze package. Started by vuze/flashvsr.py; prints "PROGRESS <done> <total>" lines.

FlashVSR is a streaming video model: it needs consecutive frames, and its quality builds up over the
first frames of a run. Output is cut into files of `chunk` frames (HEVC 4:4:4), so an interrupted pre-pass
resumes; a resumed run first re-runs `warm` frames so its first output frame has history.
FlashVSR+ runs each (lens tile, spatial part) as one continuous stream (see run_plus). FlashVSR v1.1 (the
ComfyUI node) takes whole clips only, so it runs chunk by chunk, each preceded by `warm` frames.
"""
from __future__ import annotations

import argparse
import importlib
import os
import queue
import subprocess
import threading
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
ap.add_argument("--stream", type=int, default=-1, help="comfy-flashvsr: the video stream")
ap.add_argument("--tiles", required=True,
                help="comfy-flashvsr: e.g. 00,01,11 (row col); flashvsr-plus: stream:row:col:y0:y1:x0:x1,... "
                     "(the region of each lens tile to super-resolve, tile pixels)")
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
ap.add_argument("--codec", default="h264", help="the video's codec (for the NVDEC decoder)")
ap.add_argument("--segment", type=int, default=8, help="flashvsr-plus: latents per decoded output segment")
ap.add_argument("--max-mp", type=float, default=3.7, help="flashvsr-plus: max output megapixels per spatial tile")
ap.add_argument("--cq", type=int, default=12)
ap.add_argument("--out", required=True)
ap.add_argument("--parent-pid", type=int, default=0, help="exit when this process (the app) exits")
a = ap.parse_args()


def _exit_with_parent(pid: int):
    """Quit if the app that started us goes away (editor closed, render killed): otherwise this keeps the GPU
    busy for minutes with nobody waiting. Our ffmpeg pipes then break and those exit too."""
    if not pid or os.name != "nt":
        return
    import ctypes
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x00100000, False, pid)              # SYNCHRONIZE
    if not h:
        os._exit(3)                                           # already gone
    def wait():
        k32.WaitForSingleObject(h, 0xFFFFFFFF)
        print("parent process exited; stopping", flush=True)
        os._exit(3)
    threading.Thread(target=wait, daemon=True).start()


_exit_with_parent(a.parent_pid)

out_dir = Path(a.out)
out_dir.mkdir(parents=True, exist_ok=True)
tiles = [(int(t[0]), int(t[1])) for t in a.tiles.split(",") if t and ":" not in t]
TW, TH = a.width // 2, a.height // 2
n_chunks = (a.frames + a.chunk - 1) // a.chunk
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_n, _, _d = a.fps.partition("/")
FPS = float(_n) / float(_d or 1)


TIMES: dict[str, float] = {}


class _T:
    """Accumulates wall time per stage (printed as TIMING at the end; synchronises CUDA)."""
    def __init__(self, name): self.name = name
    def __enter__(self):
        torch.cuda.synchronize(); self.t = time.perf_counter()
    def __exit__(self, *e):
        torch.cuda.synchronize(); TIMES[self.name] = TIMES.get(self.name, 0) + time.perf_counter() - self.t


def chunk_path(rc, k):
    return out_dir / f"t{rc[0]}{rc[1]}_{k:04d}.mkv"


# ---- FlashVSR+ : one continuous stream per spatial part ------------------------------------------
def _spans(L: int, n: int, ov: int = 128) -> list[tuple[int, int]]:
    """n windows covering 0..L, each a multiple of 128 long (FlashVSR+ needs that), overlapping >= ov."""
    T = -(-(-(-(L + (n - 1) * ov) // n)) // 128) * 128
    if n == 1:
        return [(0, T)]                                                  # T >= L: padded
    return [(round(i * (L - T) / (n - 1)), round(i * (L - T) / (n - 1)) + T) for i in range(n)]


def _grid(H: int, W: int) -> tuple[list, list]:
    """Fewest spatial parts with at most --max-mp output megapixels each. Untiled whole lenses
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


def _encoder(tmp: Path, w: int, h: int) -> subprocess.Popen:
    return subprocess.Popen(
        [a.ffmpeg, "-v", "error", "-y", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-r", a.fps, "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=pc",
         "-c:v", "hevc_nvenc", "-preset", "p5", "-pix_fmt", "yuv444p", "-rc", "vbr", "-cq", str(a.cq), "-b:v", "0",
         "-color_range", "pc", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(tmp)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)


def _device_free_gib() -> float:
    """Free VRAM on the whole device. torch's mem_get_info doesn't see other processes' use on Windows
    (WDDM); nvidia-smi does."""
    try:
        idx = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
        out = subprocess.run(["nvidia-smi", "-i", idx, "--query-gpu=memory.total,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20,
                             creationflags=NO_WINDOW).stdout
        total, used = (float(v) for v in out.strip().splitlines()[0].split(","))
        return (total - used) / 1024
    except Exception:
        return torch.cuda.mem_get_info()[0] / 2**30


def run_plus():
    """Each lens tile is split into the fewest 128-multiple parts that fit in VRAM; each part runs as ONE
    continuous FlashVSR+ stream over the whole range (its KV cache carries the history across), and its
    output is cut into --chunk-frame files t<rc>p<j>_<k>.mkv as it is produced. The reader blends the
    parts (t<rc>.json has the layout). Only a resumed part re-runs --warm frames before its first missing
    chunk. Bit-identical to one-shot inference, without the per-chunk warm-up of the chunked path."""
    import json
    if a.out_scale and a.out_scale != a.scale:
        raise SystemExit("flashvsr-plus: --out-scale must equal --scale")
    sc = a.scale

    def part_path(s, rc, j, k):
        return out_dir / f"s{s}" / f"t{rc[0]}{rc[1]}p{j}_{k:04d}.mkv"

    # each lens: only its region (the part of the lens the view uses), split into parts that fit in VRAM
    lenses = []                                        # (stream, (r, c), region, H, W, parts)
    for tok in a.tiles.split(","):
        s, r, c, ry0, ry1, rx0, rx1 = map(int, tok.split(":"))
        H, W = (ry1 - ry0) * sc, (rx1 - rx0) * sc
        ys, xs = _grid(H, W)
        (out_dir / f"s{s}").mkdir(parents=True, exist_ok=True)
        (out_dir / f"s{s}" / f"t{r}{c}.json").write_text(json.dumps(
            {"H": H, "W": W, "ys": ys, "xs": xs, "oy": ry0 * sc, "ox": rx0 * sc}))
        lenses.append((s, (r, c), (ry0, ry1, rx0, rx1), H, W, [(y0, y1, x0, x1) for y0, y1 in ys for x0, x1 in xs]))

    jobs = []                                          # (lens, j, first missing chunk)
    done = 0
    for ln in lenses:
        for j in range(len(ln[5])):
            have = [part_path(ln[0], ln[1], j, k).exists() for k in range(n_chunks)]
            done += sum(have)
            if not all(have):
                jobs.append((ln, j, have.index(False)))
    total = n_chunks * sum(len(ln[5]) for ln in lenses)
    print(f"PROGRESS {done} {total}", flush=True)
    if not jobs:
        return

    t0 = time.time()
    sys.path.insert(0, a.repo)
    import inference.runners.stream as RS  # noqa: E402
    from inference import build_inference_pipeline  # noqa: E402
    from inference.presets import model_paths_for_mode, stream_config_for_mode  # noqa: E402
    from inference.preprocessing.stream import TemporalVideoStream  # noqa: E402
    from inference.randomness import set_inference_seed  # noqa: E402
    config = stream_config_for_mode(a.mode, device="cuda:0", seed=1, decode_every=a.segment)
    pipe = build_inference_pipeline(config, model_paths_for_mode(Path(a.repo), a.mode))
    # Segment decoding moves the whole DiT to the CPU and back around every decoder call (-20% speed) to
    # make room; at <= 3.7 MP parts there is room on a 24 GB card, so keep it resident when VRAM allows.
    # Measured at 1664x2176 parts: 17.4 GiB peak allocated with the DiT resident (13.3 offloaded). Keep it
    # resident only if its peak fits with a margin: other processes (the stitcher that started this, the
    # editor, the desktop) hold VRAM too, and on Windows running out spills silently into system memory,
    # several times slower. Measured on a 2176x1664 part: 19.8 GiB reserved at peak (17.4 allocated; the
    # allocator's fragmentation counts too, and Windows has no expandable segments), 3.3 of it the weights,
    # plus ~1 GiB for this job's NVDEC/NVENC sessions, plus 0.4 GiB for the input prefetch (frames_in).
    area = max((y1 - y0) * (x1 - x0) for (*_, parts), _j, _k in jobs for y0, y1, x0, x1 in parts)
    loaded = torch.cuda.memory_reserved() / 2**30
    free = _device_free_gib()
    need = (max(0.0, 19.8 - loaded) * min(1.0, area / 3.62e6) + 1.0 + 0.4
            + float(os.environ.get("VUZE_FVSR_MARGIN_GB", "0.5")))
    resident = free >= need and os.environ.get("VUZE_FVSR_RESIDENT", "auto") != "0"
    if resident:
        RS._offload_dit = lambda bundle, state, device: None
        RS._restore_dit = lambda bundle, state, device: None
    print(f"model loaded in {time.time() - t0:.0f}s ({a.mode}, attention {config.attn_kernel}, "
          f"{len(lenses)} lens region(s) in {sum(len(ln[5]) for ln in lenses)} part(s), largest {area / 1e6:.2f} MP, "
          f"{'DiT resident' if resident else 'DiT offloaded while decoding'}: {free:.1f} GiB free, {need:.1f} needed, "
          f"{loaded:.1f} loaded)",
          flush=True)

    lock = threading.Lock()
    t_start = time.time()
    for (s, rc, (ry0, ry1, rx0, rx1), H, W, parts), j, k0 in jobs:
        y0, y1, x0, x1 = parts[j]
        vh, vw = min(y1, H) - y0, min(x1, W) - x0
        f0 = max(0, k0 * a.chunk - a.warm)
        # decode only this lens's region (cropped inside NVDEC), frames f0..frames-1
        r, c = rc
        RH, RW = ry1 - ry0, rx1 - rx0
        crop = f"{r * TH + ry0}x{a.height - (r * TH + ry1)}x{c * TW + rx0}x{a.width - (c * TW + rx1)}"
        dec = subprocess.Popen([a.ffmpeg, "-v", "error", "-nostdin", "-c:v", f"{a.codec}_cuvid", "-crop", crop,
                                "-ss", f"{a.start + f0 / FPS:.6f}", "-i", a.video, "-map", f"0:v:{s}",
                                "-frames:v", str(a.frames - f0), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        fbytes = RW * RH * 3

        # bicubic-upscale only this part's area of the region (+4 source px, so it is bit-identical to
        # upscaling the whole region), 8 frames at a time: whole lenses in float would add GBs of VRAM
        sy0, sy1 = max(0, y0 // sc - 4), min(RH, -(-min(y1, H) // sc) + 4)
        sx0, sx1 = max(0, x0 // sc - 4), min(RW, -(-min(x1, W) // sc) + 4)
        oy, ox = y0 - sc * sy0, x0 - sc * sx0

        def upscale(frames: np.ndarray) -> torch.Tensor:
            x = torch.from_numpy(frames[:, sy0:sy1, sx0:sx1]).cuda().permute(0, 3, 1, 2).float()
            x = torch.nn.functional.interpolate(x, size=(sc * (sy1 - sy0), sc * (sx1 - sx0)), mode="bicubic",
                                                align_corners=False)
            x = x[:, :, oy:oy + vh, ox:ox + vw]
            x = torch.nn.functional.pad(x, (0, (x1 - x0) - vw, 0, (y1 - y0) - vh), mode="replicate")
            return (x / 127.5 - 1.0).clamp_(-1, 1).to(torch.bfloat16)

        def frames_in(n_per=16):
            """Decoded, upscaled input in batches, prepared ahead on a background thread (and its own CUDA
            stream) so the model never waits for the decoder. Same tensors as preparing them in line."""
            q: queue.Queue = queue.Queue(maxsize=2)
            stop = threading.Event()

            def put(item):
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.5)
                        return
                    except queue.Full:
                        pass

            def produce():
                side = torch.cuda.Stream()
                try:
                    got = 0
                    while got < a.frames - f0 and not stop.is_set():
                        batch = []
                        for _ in range(min(n_per, a.frames - f0 - got)):
                            b = dec.stdout.read(fbytes)
                            if len(b) < fbytes:
                                raise RuntimeError(f"decode ended at frame {f0 + got + len(batch)}")
                            batch.append(np.frombuffer(b, np.uint8).reshape(RH, RW, 3))
                        got += len(batch)
                        fr = np.stack(batch)
                        with torch.cuda.stream(side):
                            x = torch.cat([upscale(fr[i:i + 8]).cpu() for i in range(0, len(fr), 8)])
                        put(x.permute(1, 0, 2, 3)[None])                              # [1,3,n,h,w] bf16
                    put(None)
                except BaseException as e:  # noqa: BLE001  (re-raised by the consumer)
                    put(e)

            th = threading.Thread(target=produce, daemon=True)
            th.start()
            try:
                while True:
                    item = q.get()
                    if item is None:
                        return
                    if isinstance(item, BaseException):
                        raise item
                    yield item
            finally:
                stop.set()

        class Writer:
            """Receives decoded segments from the runner; a background thread feeds the encoders, so
            NVENC and the pipe writes overlap the next segment's inference."""
            def __init__(self):
                self.g = f0                             # global index of the next output frame
                self.q: queue.Queue = queue.Queue(maxsize=96)
                self.err = None
                self.th = threading.Thread(target=self._run, daemon=True)
                self.th.start()

            def append(self, seg):                      # seg [1,3,f,h,w] in -1..1
                y = np.concatenate([                     # 8 frames at a time (a segment is ~1.4 GB in float)
                    seg[0, :, i:i + 8, :vh, :vw].to("cuda").float().add_(1).mul_(127.5).add_(0.5).clamp_(0, 255)
                    .to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy() for i in range(0, seg.shape[2], 8)])
                for fr in y:
                    g, self.g = self.g, self.g + 1
                    if k0 * a.chunk <= g < a.frames:   # else warm-up (resume) or padding
                        self.q.put((g // a.chunk, fr))
                if self.err:
                    raise self.err

            def close(self):
                self.q.put(None)
                self.th.join()
                if self.err:
                    raise self.err

            def _run(self):
                nonlocal done
                cur, proc, tmp = None, None, None

                def finish():
                    nonlocal done
                    proc.stdin.close()
                    err = proc.stderr.read().decode(errors="replace")
                    if proc.wait() != 0:
                        raise RuntimeError(f"encode failed: {err}")
                    os.replace(tmp, part_path(s, rc, j, cur))
                    with lock:
                        done += 1
                        print(f"PROGRESS {done} {total} {time.time() - t_start:.0f}", flush=True)
                try:
                    while True:
                        item = self.q.get()
                        if item is None:
                            break
                        k, fr = item
                        if k != cur:
                            if proc is not None:
                                finish()
                            cur, proc = k, None
                            if not part_path(s, rc, j, k).exists():
                                tmp = part_path(s, rc, j, k).with_suffix(".part.mkv")
                                proc = _encoder(tmp, vw, vh)
                        if proc is not None:
                            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
                    if proc is not None:
                        finish()
                except Exception as e:  # noqa: BLE001  (re-raised on the main thread)
                    self.err = e
                    while self.q.get() is not None:      # unblock the producer
                        pass

        set_inference_seed(config.seed)
        w = Writer()
        stream = TemporalVideoStream(frames_in(), config.temporal_compression, 4)
        try:
            with _T("infer"):
                pipe.runner.run(stream, None, segment_writer=w)
            w.close()
        finally:
            stream.close()
            dec.kill()
    print("TIMING " + " ".join(f"{k}={v:.1f}" for k, v in TIMES.items()), flush=True)


if a.backend == "flashvsr-plus":
    run_plus()
    sys.exit(0)

todo = [k for k in range(n_chunks) if not all(chunk_path(rc, k).exists() for rc in tiles)]
total = n_chunks * len(tiles)
done = total - len(todo) * len(tiles)
print(f"PROGRESS {done} {total}", flush=True)
if not todo:
    sys.exit(0)

# ---- FlashVSR v1.1 through the ComfyUI node: chunks with warm-up -------------------------------
t0 = time.time()
sys.path.insert(0, a.comfy)
sys.path.insert(0, str(Path(a.comfy) / "custom_nodes"))
import folder_paths  # noqa: E402,F401  (ComfyUI path registry used by the node)

nodes = importlib.import_module("ComfyUI-FlashVSR_Ultra_Fast.nodes")
dit = importlib.import_module("ComfyUI-FlashVSR_Ultra_Fast.src.models.wan_video_dit")
dit.USE_BLOCK_ATTN = False                           # sparse sage attention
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
    _c = _T("to_uint8"); _c.__enter__()
    resize = a.out_scale and a.out_scale != a.scale
    h, w = frames.shape[1] * (a.out_scale or a.scale), frames.shape[2] * (a.out_scale or a.scale)
    out = np.empty((y.shape[0], h, w, 3), np.uint8)
    for i in range(0, y.shape[0], 8):                                   # in batches: y can be many GB
        b = y[i:i + 8].float().cuda()
        if resize:
            b = torch.nn.functional.interpolate(b.permute(0, 3, 1, 2), size=(h, w), mode="area").permute(0, 2, 3, 1)
        out[i:i + 8] = b.clamp_(0, 1).mul_(255).add_(0.5).to(torch.uint8).cpu().numpy()
    _c.__exit__()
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
    with _T("decode"):
        read_until(e - 1)
    for key in [i for i in buf if i < w0]:
        del buf[key]
    stack = np.stack([buf[i] for i in range(w0, e)], 1)          # (tiles, N, TH, TW, 3)
    for ti, rc in enumerate(tiles):
        path = chunk_path(rc, k)
        if not path.exists():
            y = run(stack[ti])
            with _T("encode"):
                encode(path, y[s - w0:])
        done += 1
        el = time.time() - t_start
        print(f"PROGRESS {done} {total} {el:.0f}", flush=True)
dec.kill()
print("TIMING " + " ".join(f"{k}={v:.1f}" for k, v in TIMES.items()), flush=True)
