"""FlashVSR video super-resolution as the stitcher's detail source.

FlashVSR (one-step diffusion, streaming, Wan2.1-1.3B based) is a true video model: it uses the preceding
frames, so it recovers more real detail than a single-image upscaler and keeps it consistent over time.
It cannot run frame by frame inside the stitcher: a render first runs a pre-pass that super-resolves the
lens tiles the output needs, over the render's time range (vuze/fvsr_worker.py, in the Python environment
that has FlashVSR installed), caching them as video files. The stitcher then reads them back in step and
uses (SR - bicubic) as its detail layer, exactly like the single-image upscalers: detail is taken along
one shared centre ray for both eyes (no stereo rivalry from independently invented texture), carried
along by the motion-compensated detail recursion, and its low frequencies are removed so a model colour
shift cannot tint the result.

Two backends, each in its own Python environment (settings via environment variables):
  FlashVSR+ (OpenImagingLab/FlashVSR_Plus, hybrid attention, untiled lenses)
    VUZE_FLASHVSR_PLUS_PYTHON   python.exe of its environment (default <repo>/.venv)
    VUZE_FLASHVSR_PLUS_REPO     repository root with ckpts/turbo, ckpts/TCDecoder.ckpt
  FlashVSR v1.1 via the ComfyUI node (ComfyUI-FlashVSR_Ultra_Fast)
    VUZE_FLASHVSR_PYTHON        python.exe of the ComfyUI environment
    VUZE_FLASHVSR_COMFY         ComfyUI folder holding models/FlashVSR-v1.1 and the custom node
"""
from __future__ import annotations

import hashlib
import logging
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .ffmpeg import tool, video_info
from .gpu import DEV
from .rig import TILE_H, TILE_W

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "work" / "sr_cache"
BESIDE = ROOT.parent              # the folder holding this project: install.ps1 puts FlashVSR+ there
PY = Path(os.environ.get("VUZE_FLASHVSR_PYTHON",
                         str(BESIDE / "ai-remaster-pipeline" / ".venv" / "Scripts" / "python.exe")))
COMFY = Path(os.environ.get("VUZE_FLASHVSR_COMFY", str(BESIDE / "ai-remaster-pipeline" / "tools" / "comfyui")))
PLUS_REPO = Path(os.environ.get("VUZE_FLASHVSR_PLUS_REPO", str(BESIDE / "flashvsr-plus")))
PLUS_PY = Path(os.environ.get("VUZE_FLASHVSR_PLUS_PYTHON", str(PLUS_REPO / ".venv" / "Scripts" / "python.exe")))
WORKER = Path(__file__).with_name("fvsr_worker.py")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# id -> worker settings. All store 2x (the stitcher's detail scale; 3840/eye VR180 needs ~2.2x of the
# lens resolution, so 4x would be thrown away).
PRESETS = {
    "flashvsr-plus-x2": {"label": "FlashVSR+ turbo · 2x", "backend": "flashvsr-plus", "mode": "turbo", "scale": 2,
                         "cost": 0.72},
    "flashvsr-x2": {"label": "FlashVSR v1.1 · 2x", "model": "FlashVSR-v1.1", "mode": "tiny", "scale": 2,
                    "cost": 1.2},
    "flashvsr-x4": {"label": "FlashVSR v1.1 · 4x→2x (most detail, ~4x slower)", "model": "FlashVSR-v1.1",
                    "mode": "tiny", "scale": 4, "cost": 4.7},
    "flashvsr-full-x2": {"label": "FlashVSR v1.1 full decoder · 2x (slow)", "model": "FlashVSR-v1.1",
                         "mode": "full", "scale": 2, "cost": 4.5},
}
PREFERRED = ["flashvsr-plus-x2", "flashvsr-x2"]   # default: the first one installed
DEFAULT = PREFERRED[0]


def is_flashvsr(name: str | None) -> bool:
    return bool(name) and name in PRESETS


def _installed(p: dict) -> bool:
    if p.get("backend") == "flashvsr-plus":
        return (PLUS_PY.exists() and (PLUS_REPO / "ckpts" / p["mode"] / "dit.safetensors").exists()
                and (PLUS_REPO / "ckpts" / "TCDecoder.ckpt").exists())
    return (PY.exists() and (COMFY / "custom_nodes" / "ComfyUI-FlashVSR_Ultra_Fast").exists()
            and (COMFY / "models" / p["model"] / "diffusion_pytorch_model_streaming_dmd.safetensors").exists())


def default() -> str | None:
    """The preferred FlashVSR preset that is installed, or None."""
    return next((k for k in PREFERRED if _installed(PRESETS[k])), None)


def available() -> list[dict]:
    return [{"id": k, "label": p["label"], "video": True, "cost": p["cost"]}
            for k, p in PRESETS.items() if _installed(p)]


class _TileReader:
    """Reads one tile's cached SR frames (all chunks in order) on a background thread."""

    def __init__(self, files: list[Path], w: int, h: int):
        self.files, self.w, self.h = files, w, h
        self.q: queue.Queue = queue.Queue(maxsize=4)
        self.proc = None
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        n = self.w * self.h * 3
        try:
            for f in self.files:
                self.proc = subprocess.Popen(
                    [tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(f),
                     "-vf", "scale=in_color_matrix=bt709:in_range=pc", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
                while not self.stop:
                    b = self.proc.stdout.read(n)
                    if len(b) < n:
                        break
                    self.q.put(b)
                self.proc.wait()
                if self.stop:
                    return
        finally:
            self.q.put(None)

    def read(self) -> bytes | None:
        return self.q.get()

    def close(self):
        self.stop = True
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass


def _gauss(sigma: float) -> torch.Tensor:
    r = int(3 * sigma)
    x = torch.arange(-r, r + 1, device=DEV, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


class FlashVSRSource:
    """Pre-pass + per-frame detail for one render (a clip's time range and the lens tiles it needs)."""

    SCALE = 2

    def __init__(self, preset: str, video: str, start: float, frames: int, fps: str,
                 width: int, height: int, tiles: list[set]):
        self.p = PRESETS[preset]
        self.preset, self.video, self.start, self.frames, self.fps = preset, video, start, frames, fps
        self.width, self.height = width, height
        self.tiles = [sorted(t) for t in tiles]                       # per stream: [(r, c), ...]
        st = os.stat(video)
        layout = "v2-stream" if self.p.get("backend") == "flashvsr-plus" else "v1"
        key = f"{os.path.abspath(video)}|{st.st_size}|{start:.4f}|{frames}|{preset}|{layout}"
        self.dir = CACHE / hashlib.sha1(key.encode()).hexdigest()[:16]
        self.chunk = 77
        self.readers: dict[tuple[int, int, int], _TileReader] = {}
        self.k = _gauss(4.0)

    def n_tiles(self) -> int:
        return sum(len(t) for t in self.tiles)

    def eta_seconds(self) -> float:
        warm = 1.0 if self.p.get("backend") == "flashvsr-plus" else 1 + 24 / self.chunk   # plus streams
        return self.frames * warm * self.n_tiles() * self.p["cost"] + 20 * len([t for t in self.tiles if t])

    # ---- pre-pass ------------------------------------------------------------------------------
    def prepare(self, progress=None, cancel: threading.Event | None = None):
        self.dir.mkdir(parents=True, exist_ok=True)
        jobs = [(s, t) for s, t in enumerate(self.tiles) if t]
        total_tiles = self.n_tiles()
        base = 0
        t0 = time.time()
        for s, tl in jobs:
            if self.p.get("backend") == "flashvsr-plus":
                py, cwd = PLUS_PY, PLUS_REPO
                head = [str(py), str(WORKER), "--backend", "flashvsr-plus", "--repo", str(PLUS_REPO)]
            else:
                py, cwd = PY, COMFY
                head = [str(py), str(WORKER), "--comfy", str(COMFY), "--model", self.p["model"]]
            cmd = head + ["--mode", self.p["mode"], "--ffmpeg", tool("ffmpeg"), "--video", self.video, "--stream", str(s),
                   "--tiles", ",".join(f"{r}{c}" for r, c in tl), "--start", f"{self.start:.6f}",
                   "--frames", str(self.frames), "--fps", self.fps, "--codec", video_info(self.video).get("codec") or "h264",
                   "--width", str(self.width),
                   "--height", str(self.height), "--scale", str(self.p["scale"]), "--out-scale", str(self.SCALE),
                   "--chunk", str(self.chunk), "--out", str(self.dir / f"s{s}"), "--parent-pid", str(os.getpid())]
            env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
            proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env=env, creationflags=NO_WINDOW, text=True, errors="replace")
            tail: list[str] = []
            first_done = None
            try:
                for line in proc.stdout:
                    if cancel is not None and cancel.is_set():
                        proc.kill()
                        raise InterruptedError()
                    if line.startswith("model loaded"):
                        log.info("FlashVSR worker: %s", line.strip())
                    if line.startswith("PROGRESS"):
                        parts = line.split()
                        done, tot = int(parts[1]), int(parts[2])
                        if first_done is None:
                            first_done = done
                        frac = (base + done / max(tot, 1) * len(tl)) / total_tiles
                        if progress:
                            el = time.time() - t0
                            new = base + (done - first_done) / max(tot, 1) * len(tl)
                            eta = el / new * (total_tiles - base - done / max(tot, 1) * len(tl)) if new > 0.05 else self.eta_seconds() * (1 - frac)
                            progress(frac, f"FlashVSR pre-pass: lens {base + min(len(tl), done * len(tl) // max(tot, 1))}/{total_tiles}"
                                           f" · {frac * 100:.0f}% · ~{eta / 60:.0f} min left")
                    else:
                        tail = (tail + [line.rstrip()])[-15:]
            finally:
                if proc.poll() is None and cancel is not None and cancel.is_set():
                    proc.kill()
            if proc.wait() != 0:
                raise RuntimeError("FlashVSR worker failed:\n" + "\n".join(l for l in tail if l.strip())[-1500:])
            base += len(tl)

    # ---- per frame -----------------------------------------------------------------------------
    def open(self, skip: int = 0):
        n_chunks = (self.frames + self.chunk - 1) // self.chunk
        w, h = TILE_W * self.SCALE, TILE_H * self.SCALE
        self.layout = {}
        for s, tl in enumerate(self.tiles):
            for r, c in tl:
                meta = self.dir / f"s{s}" / f"t{r}{c}.json"
                if meta.exists():                     # FlashVSR+: spatial parts, blended here
                    m = json.loads(meta.read_text())
                    parts = [(y0, y1, x0, x1) for y0, y1 in m["ys"] for x0, x1 in m["xs"]]
                    wy, wx = _ramps(m["H"], m["ys"]), _ramps(m["W"], m["xs"])
                    lay = []
                    for j, (y0, y1, x0, x1) in enumerate(parts):
                        vh, vw = min(y1, m["H"]) - y0, min(x1, m["W"]) - x0
                        files = [self.dir / f"s{s}" / f"t{r}{c}p{j}_{k:04d}.mkv" for k in range(n_chunks)]
                        self.readers[(s, r, c, j)] = _TileReader([f for f in files if f.exists()], vw, vh)
                        wt = wy[m["ys"].index([y0, y1])][y0:y0 + vh, None] * wx[m["xs"].index([x0, x1])][None, x0:x0 + vw]
                        lay.append((j, y0, x0, vh, vw, wt))
                    self.layout[(s, r, c)] = lay
                else:
                    files = [self.dir / f"s{s}" / f"t{r}{c}_{k:04d}.mkv" for k in range(n_chunks)]
                    self.readers[(s, r, c)] = _TileReader([f for f in files if f.exists()], w, h)
        for _ in range(skip):
            for rd in self.readers.values():
                rd.read()

    def close(self):
        for rd in self.readers.values():
            rd.close()
        self.readers = {}

    def _sr_tile(self, s: int, r: int, c: int) -> torch.Tensor | None:
        """Next SR frame of one lens tile, (3, H, W) 0..1 on the GPU (parts blended)."""
        lay = self.layout.get((s, r, c))
        if lay is None:
            b = self.readers[(s, r, c)].read()
            if b is None:
                return None
            sr = torch.frombuffer(bytearray(b), dtype=torch.uint8).to(DEV).view(TILE_H * self.SCALE, TILE_W * self.SCALE, 3)
            return sr.permute(2, 0, 1).float() / 255
        out = torch.zeros((3, TILE_H * self.SCALE, TILE_W * self.SCALE), device=DEV)
        for j, y0, x0, vh, vw, wt in lay:
            b = self.readers[(s, r, c, j)].read()
            if b is None:
                return None
            part = torch.frombuffer(bytearray(b), dtype=torch.uint8).to(DEV).view(vh, vw, 3).permute(2, 0, 1).float()
            out[:, y0:y0 + vh, x0:x0 + vw] += part * (wt / 255)
        return out

    @torch.no_grad()
    def detail(self, raw_streams: list[torch.Tensor]) -> list[torch.Tensor]:
        """Next frame's detail grids, one per stream (3, 2*TILE_H*2, 2*TILE_W*2), from the raw (unfiltered)
        lens views the pre-pass saw."""
        s_ = self.SCALE
        out = []
        for si, stream in enumerate(raw_streams):
            grid = torch.zeros((3, 2 * TILE_H * s_, 2 * TILE_W * s_), device=DEV)
            for r, c in self.tiles[si] if si < len(self.tiles) else []:
                sr = self._sr_tile(si, r, c)
                if sr is None:
                    continue
                src = stream[:, r * TILE_H:(r + 1) * TILE_H, c * TILE_W:(c + 1) * TILE_W][None]
                base = F.interpolate(src, scale_factor=s_, mode="bicubic", align_corners=False)[0]
                d = (sr - base)[None]
                # remove what is not detail: a model colour/brightness shift and low-frequency drift
                k, p = self.k, len(self.k) // 2
                low = F.conv2d(F.pad(d, (p, p, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
                low = F.conv2d(F.pad(low, (0, 0, p, p), mode="replicate"), k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)
                grid[:, r * TILE_H * s_:(r + 1) * TILE_H * s_, c * TILE_W * s_:(c + 1) * TILE_W * s_] = (d - low)[0]
            out.append(grid)
        return out


def _ramps(L: int, spans: list) -> list[torch.Tensor]:
    """Per-window 1-D blend weights (linear over the inner overlaps) that sum to 1 at every position."""
    pos = torch.arange(L, device=DEV, dtype=torch.float32) + 0.5
    ws = []
    for i, (s, e) in enumerate(spans):
        w = torch.ones(L, device=DEV)
        if i > 0:
            w = torch.minimum(w, ((pos - s) / max(spans[i - 1][1] - s, 1)).clamp(0, 1))
        if i < len(spans) - 1:
            w = torch.minimum(w, ((e - pos) / max(e - spans[i + 1][0], 1)).clamp(0, 1))
        ws.append(w.clamp_min(1e-6) * ((pos > s) & (pos < e)))
    tot = torch.stack(ws).sum(0)
    return [w / tot for w in ws]


def used_tiles(rig, cams: set[int]) -> list[set]:
    """Camera indices -> per stream set of (row, col) tiles."""
    out = [set(), set()]
    for ci in cams:
        cam = rig.cams[ci]
        out[cam.stream].add(cam.tile)
    return out
