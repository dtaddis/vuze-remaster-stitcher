"""Clip discovery and the render loop (decode -> GPU stitch -> encode)."""
from __future__ import annotations

import hashlib
import math
import os
import re
import threading
import time
import warnings
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable

import torch

from . import spatial
from .ffmpeg import video_info
from .gpu import DEV, GpuStitcher, View, nv12_to_rgb, rgb_to_yuv420
from .rig import LAYOUT, load_rig

warnings.filterwarnings("ignore", message="The given buffer is not writable")

CLIP_RE = re.compile(r"^[A-Z]{3}_\d{4}$", re.I)
EYES = {"L": [1, 3, 5, 7], "R": [0, 2, 4, 6]}     # odd cameras are the left eye
GPU_LOCK = threading.Lock()                         # held per frame, so editor stills can interleave with renders


# ----------------------------------------------------------------------------------------------
# clips
# ----------------------------------------------------------------------------------------------
@dataclass
class Clip:
    id: str
    name: str
    shoot: str
    video: str
    calib: str | None
    csv: str | None

    @staticmethod
    def make_id(video: str) -> str:
        return hashlib.sha1(os.path.normcase(os.path.abspath(video)).encode()).hexdigest()[:12]


def _serial_from_csv(csv: Path) -> str | None:
    try:
        with open(csv, "r", errors="replace") as f:
            for _ in range(5):
                line = f.readline()
                if line.startswith("serial_number="):
                    return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return None


def find_clips(root: str | Path, max_depth: int = 4) -> list[Clip]:
    root = Path(root)
    clips: list[Clip] = []
    calibs: dict[str, str] = {}
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).parts) - root_depth
        if depth >= max_depth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.startswith((".", "$"))]
        for fn in filenames:
            if fn.upper().startswith("VUZ") and fn.lower().endswith(".yml"):
                calibs.setdefault(fn[:-4].upper(), str(Path(dirpath) / fn))
        for fn in filenames:
            stem, ext = os.path.splitext(fn)
            if ext.lower() != ".mp4" or not CLIP_RE.match(stem):
                continue
            d = Path(dirpath)
            ymls = sorted(d.glob("VUZ*.yml"))
            csvs = [p for p in d.glob(stem + ".CSV")] + [p for p in d.glob(stem + ".csv")]
            # only Vuze clips: a calibration file alongside, or the camera's per-frame CSV log
            if not ymls and not (csvs and _serial_from_csv(csvs[0])):
                continue
            video = str(d / fn)
            shoot = d.parent.name if d.name.upper() == stem.upper() else d.name
            clips.append(Clip(Clip.make_id(video), stem, shoot, video,
                              str(ymls[0]) if ymls else None, str(csvs[0]) if csvs else None))
    # clips without a calibration file next to them: use the camera's calibration found elsewhere
    for c in clips:
        if c.calib is None and c.csv:
            serial = _serial_from_csv(Path(c.csv))
            if serial and f"VUZ{serial}".upper() in calibs:
                c.calib = calibs[f"VUZ{serial}".upper()]
    clips.sort(key=lambda c: (c.shoot, c.name))
    return clips


# ----------------------------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------------------------
@dataclass
class RenderSettings:
    mode: str = "180"            # "180" -> VR180 side-by-side, "360" -> 360 over-under
    eye_width: int = 3840        # per-eye width (360: height = width/2; 180: square)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    start: float = 0.0
    end: float | None = None
    codec: str = "hevc"
    bits: int = 10
    cq: int = 18
    preset: str = "p6"
    audio_stream: int = 0
    gop: int | None = None
    metadata: bool = True
    # stitching quality
    stitch: str = "basic"        # "basic" (fast blend) | "hq" (depth-based ODS + flow seams)
    ipd_mm: float = 64.0
    flow_refine: bool = True
    sr_model: str | None = None  # e.g. "realesrgan-x2" (hq only): upscale the native views before stitching
    sr_strength: float = 0.8

    def hq_options(self):
        from .hq import HQOptions
        return HQOptions(ipd_mm=self.ipd_mm, flow_refine=self.flow_refine,
                         occlusion=os.environ.get("VUZE_OCCLUSION", "0") == "1",
                         sr_model=self.sr_model or None, sr_strength=self.sr_strength,
                         temporal_denoise=float(os.environ.get("VUZE_MCF", "0.6")))

    def out_size(self) -> tuple[int, int]:
        w = self.eye_width
        return (2 * w, w) if self.mode == "180" else (w, w)


class Cancelled(Exception):
    pass


def output_name(clip_name: str, s: RenderSettings) -> str:
    """DeoVR/Skybox/HereSphere style suffixes so players detect the format from the name."""
    w, h = s.out_size()
    tag = "180_LR" if s.mode == "180" else "360_TB"
    return f"{clip_name}_{tag}_{w}x{h}.mp4"


def make_stitcher(rig, s: RenderSettings):
    """Returns a callable streams -> (L, R) for the chosen stitch mode and output format."""
    view = View(s.yaw, s.pitch, s.roll)
    if s.mode == "180":
        size, lon = (s.eye_width, s.eye_width), (-math.pi / 2, math.pi / 2)
    else:
        size, lon = (s.eye_width, s.eye_width // 2), None
    if s.stitch == "hq":
        from .hq import HQStitcher
        return HQStitcher(rig, *size, view, lon or (-math.pi, math.pi), s.hq_options())
    st = GpuStitcher(rig, *size, EYES, view, **({"lon_range": lon} if lon else {}))
    return lambda streams: (st.render(streams, "L"), st.render(streams, "R"))


def render(clip_video: str, calib: str, out_path: str | Path, s: RenderSettings,
           progress: Callable[[float, str], None] | None = None,
           cancel: threading.Event | None = None) -> dict:
    info = video_info(clip_video)
    if info["video_streams"] < 2:
        raise ValueError("expected two video streams (Vuze camera)")
    fw, fh = info["width"], info["height"]
    fps = info["fps"]
    end = s.end if s.end is not None else info["duration"]
    start = max(0.0, s.start)
    dur = max(0.0, end - start)
    n_expected = max(1, int(round(dur * fps)))

    rig = load_rig(calib, LAYOUT)
    w, h = s.out_size()
    with GPU_LOCK:                                    # free the editor's cached still stitchers
        _STILL_CACHE.clear()
        torch.cuda.empty_cache()
    st = make_stitcher(rig, s)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".partial.mp4")
    from .video import Encoder, StreamReader
    readers = [StreamReader(clip_video, i, fw, fh, start, dur) for i in range(2)]
    enc = Encoder(tmp, w, h, info["fps_num"], info["fps_den"], s.codec, s.bits, s.cq, s.preset,
                  audio_src=clip_video, audio_stream=s.audio_stream, audio_start=start, duration=dur, gop=s.gop)
    n, t0, last = 0, time.time(), 0.0
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            bufs = [r.read() for r in readers]
            if any(b is None for b in bufs):
                break
            with torch.no_grad(), GPU_LOCK:
                streams = [nv12_to_rgb(torch.frombuffer(b, dtype=torch.uint8).to(DEV, non_blocking=True), fw, fh)
                           for b in bufs]
                L, R = st(streams)
                frame = torch.cat([L, R], dim=2 if s.mode == "180" else 1)
                enc.write(rgb_to_yuv420(frame, s.bits))
            n += 1
            now = time.time()
            if progress and (n == 1 or now - last > 1.0):
                last, el = now, now - t0
                rate = f"{n / el:.1f} fps" if n >= el else f"{el / n:.1f} s/frame"
                eta = (n_expected - n) * el / n
                progress(min(n / n_expected, 0.999), f"{n}/{n_expected} frames, {rate}, {eta / 60:.0f} min left")
        enc.close()
    except BaseException:
        enc.abort()
        for r in readers:
            r.close()
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    for r in readers:
        r.close()
    if s.metadata:
        spatial.inject(tmp, "lr" if s.mode == "180" else "tb", s.mode)
    os.replace(tmp, out_path)
    el = time.time() - t0
    if progress:
        progress(1.0, f"done: {n} frames in {el:.0f}s ({n / max(el, 1e-6):.1f} fps)")
    return {"frames": n, "seconds": el, "path": str(out_path), "settings": asdict(s)}


@torch.no_grad()
def still(clip_video: str, calib: str, t: float, s: RenderSettings) -> tuple[torch.Tensor, torch.Tensor]:
    """Stitch the single frame at time t with settings s; returns (L, R) (3,H,W) float on the GPU."""
    from .video import StreamReader
    info = video_info(clip_video)
    fw, fh = info["width"], info["height"]
    t = min(max(0.0, t), max(0.0, info["duration"] - 2 / info["fps"]))
    readers = [StreamReader(clip_video, i, fw, fh, t, 1.5 / info["fps"]) for i in range(2)]
    try:
        bufs = [r.read() for r in readers]
    finally:
        for r in readers:
            r.close()
    if any(b is None for b in bufs):
        raise ValueError(f"could not decode a frame at {t:.2f}s")
    with GPU_LOCK:
        streams = [nv12_to_rgb(torch.frombuffer(b, dtype=torch.uint8).to(DEV), fw, fh) for b in bufs]
        key = (calib, s.mode, s.eye_width, s.yaw, s.pitch, s.roll, s.stitch, s.ipd_mm, s.flow_refine, s.sr_model, s.sr_strength)
        st = _STILL_CACHE.get(key)
        if st is None:
            for k in [k for k in _STILL_CACHE if k[6] == s.stitch]:   # keep one per stitch kind (A/B)
                del _STILL_CACHE[k]
            st = _STILL_CACHE[key] = make_stitcher(load_rig(calib, LAYOUT), s)
        elif hasattr(st, "reset"):
            st.reset()
        L, R = st(streams)
        torch.cuda.synchronize()
    return L, R


_STILL_CACHE: dict = {}


def proxy_settings() -> RenderSettings:
    """Low-res 360 over-under H.264 used by the editor: browser friendly, keyframe every 15 frames for scrubbing."""
    return RenderSettings(mode="360", eye_width=2048, codec="h264", bits=8, cq=24, preset="p4", gop=15, metadata=False)
