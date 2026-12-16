"""Clip discovery and the render loop (decode -> GPU stitch -> encode)."""
from __future__ import annotations

import hashlib
import logging
import math
import os
import queue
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
from .flashvsr import is_flashvsr
from .rig import LAYOUT, load_rig

log = logging.getLogger(__name__)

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
    camera: str = "Vuze"          # "Vuze" | "Vuze+"
    calib_source: str = "own"     # "own" (file next to the clip or the same camera's) | "model" (another
                                  # camera of the same model or the nominal one; refined from the footage)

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


CALIB_DIR = Path(__file__).resolve().parent / "calib"
NOMINAL = {"Vuze": CALIB_DIR / "vuze_nominal.yml", "Vuze+": CALIB_DIR / "vuze_plus_nominal.yml"}
REFINED_DIR = Path(__file__).resolve().parents[1] / "work" / "calib"
CALIB_PREFIXES = ("VUZ", "VZP")        # Vuze, Vuze+ serial number prefixes (calibration files are <serial>.yml)


def camera_model(serial: str | None) -> str:
    return "Vuze+" if serial and serial.upper().startswith("VZP") else "Vuze"


def _is_calib(fn: str) -> bool:
    return fn.upper().startswith(CALIB_PREFIXES) and fn.lower().endswith(".yml")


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
            if _is_calib(fn):
                calibs.setdefault(fn[:-4].upper(), str(Path(dirpath) / fn))
        for fn in filenames:
            stem, ext = os.path.splitext(fn)
            if ext.lower() != ".mp4" or not CLIP_RE.match(stem):
                continue
            d = Path(dirpath)
            ymls = sorted(p for p in d.glob("*.yml") if _is_calib(p.name))
            csvs = [p for p in d.glob(stem + ".CSV")] + [p for p in d.glob(stem + ".csv")]
            # only Vuze clips: a calibration file alongside, or the camera's per-frame CSV log
            if not ymls and not (csvs and _serial_from_csv(csvs[0])):
                continue
            video = str(d / fn)
            shoot = d.parent.name if d.name.upper() == stem.upper() else d.name
            serial = _serial_from_csv(csvs[0]) if csvs else None
            calib = None
            if serial:                                        # prefer the recording camera's own file
                calib = next((str(p) for p in ymls if p.stem.upper() == serial.upper()), None)
            if calib is None and ymls:
                calib = str(ymls[0])
                serial = serial or ymls[0].stem
            clips.append(Clip(Clip.make_id(video), stem, shoot, video, calib, str(csvs[0]) if csvs else None,
                              camera=camera_model(serial)))
    # clips without a calibration file next to them: the same camera's calibration found elsewhere,
    # else another camera of the same model (refined from the footage when rendering, see selfcal.py)
    for c in clips:
        if c.calib is not None:
            continue
        serial = _serial_from_csv(Path(c.csv)) if c.csv else None
        serial = serial.upper() if serial else None
        if serial and not serial.startswith(CALIB_PREFIXES):
            serial = "VUZ" + serial                       # very early firmware wrote the bare number
        if serial and serial in calibs:
            c.calib = calibs[serial]
            continue
        same_model = sorted(v for k, v in calibs.items() if camera_model(k) == c.camera)
        if same_model:
            c.calib, c.calib_source = same_model[0], "model"
        else:                                             # nominal calibration shipped with the app
            c.calib, c.calib_source = str(NOMINAL[c.camera]), "model"
    clips.sort(key=lambda c: (c.shoot, c.name))
    return clips


_CALIB_LOCK = threading.Lock()


def resolve_calib(clip: Clip, mode: str = "auto", progress: Callable[[float, str], None] | None = None) -> str:
    """Auto uses a validated camera profile if available and refines borrowed rigs per clip."""
    if clip.calib is None:
        raise ValueError("no calibration available for this clip")
    if mode == "off":
        return clip.calib
    if mode == "auto" and clip.calib_source == "own":
        from . import profiles
        return profiles.applied(clip) or clip.calib
    out = REFINED_DIR / f"{clip.id}.json"
    with _CALIB_LOCK:
        if out.exists():
            try:
                import json
                if Path(json.loads(out.read_text())["base"]) == Path(clip.calib).resolve():
                    return str(out)
            except (OSError, ValueError, KeyError):
                pass
        from . import selfcal
        selfcal.refine(clip.video, clip.calib, out, progress=progress)
    return str(out)


# ----------------------------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------------------------
@dataclass
class RenderSettings:
    mode: str = "180"            # "180" -> VR180 side-by-side, "360" -> 360 over-under
    eye_width: int = 4096        # per-eye width (360: height = width/2; 180: square). VR180 4096 = 8192x4096,
                                 # the most Quest 3 decodes (Meta's limit for 180 SBS at 60 fps)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    start: float = 0.0
    end: float | None = None
    codec: str = "av1"           # "av1" | "hevc" | "h264" (8-bit); see video.default_codec()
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
    sr_model: str | None = None  # "flashvsr-x2" (video SR pre-pass, see flashvsr.py), "realesrgan-x2", ...
                                 # (hq only): upscale the native views before stitching
    sr_strength: float = 0.8
    decode_half: bool = False    # decode at half resolution (previews, basic stitch only)
    calib_refine: str = "auto"   # profile or factory, per-clip for borrowed | "on" per-clip | "off" factory
    native_pair: bool = False    # older jobs and CLI calls keep full ODS unless explicitly enabled
    layered_depth: bool = False
    motion_stitch: bool = False

    def hq_options(self):
        from .hq import HQOptions
        return HQOptions(ipd_mm=self.ipd_mm, flow_refine=self.flow_refine, native_pair=self.native_pair,
                         layered_depth=self.layered_depth, motion_stitch=self.motion_stitch,
                         occlusion=os.environ.get("VUZE_OCCLUSION", "0") == "1",
                         sr_model=self.sr_model or None, sr_strength=self.sr_strength,
                         temporal_denoise=float(os.environ.get("VUZE_MCF", "0.6")))

    def out_size(self) -> tuple[int, int]:
        w = self.eye_width
        return (2 * w, w) if self.mode == "180" else (w, w)


class Cancelled(Exception):
    pass


class Paused(Exception):
    """A resumable render stopped between frames at the user's request; the frames done so far are kept."""

    def __init__(self, done: int, total: int):
        super().__init__(f"paused at frame {done} of {total}")
        self.done, self.total = done, total


class _Either:
    """is_set() of either of two events (the FlashVSR pre-pass stops for a cancel or a pause alike)."""

    def __init__(self, *evs):
        self.evs = [e for e in evs if e is not None]

    def is_set(self) -> bool:
        return any(e.is_set() for e in self.evs)


WARMUP_FRAMES = 8        # a resumed HQ render re-runs this many frames before the pause point (discarded) so
                         # its temporal filters (lens-view denoise, depth smoothing) are settled again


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


def _load_segments(parts_dir: Path) -> list[dict]:
    meta = parts_dir / "segments.json"
    try:
        import json
        segs = json.loads(meta.read_text())
    except (OSError, ValueError):
        return []
    ok = []
    for g in segs:                       # a missing or empty file ends the usable list
        f = parts_dir / g["file"]
        if not f.exists() or f.stat().st_size == 0:
            break
        ok.append(g)
    return ok


def _save_segments(parts_dir: Path, segs: list[dict]):
    import json
    tmp = parts_dir / "segments.json.tmp"
    tmp.write_text(json.dumps(segs, indent=1))
    os.replace(tmp, parts_dir / "segments.json")


def render(clip_video: str, calib: str, out_path: str | Path, s: RenderSettings,
           progress: Callable[[float, str], None] | None = None,
           cancel: threading.Event | None = None, pause: threading.Event | None = None,
           parts_dir: str | Path | None = None) -> dict:
    """Render s.start..s.end of the clip to out_path.

    parts_dir: makes the render resumable. The video is then encoded in segments kept there; `pause` stops
    it between frames (raising Paused) with the finished frames saved, and calling render() again with the
    same settings and parts_dir carries on from there. The segments are joined (no re-encode) and the audio
    added at the end. An HQ render re-runs WARMUP_FRAMES frames before the resume point, so the seam is
    not visible. Without parts_dir: one pass straight to the output, and `pause` is ignored."""
    info = video_info(clip_video)
    if info["video_streams"] < 2:
        raise ValueError("expected two video streams (Vuze camera)")
    fw, fh = info["width"], info["height"]
    fps = info["fps"]
    end = s.end if s.end is not None else info["duration"]
    start = max(0.0, s.start)
    dur = max(0.0, end - start)
    n_expected = max(1, int(round(dur * fps)))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".partial.mp4")
    segmented = parts_dir is not None
    segs: list[dict] = []
    if segmented:
        parts_dir = Path(parts_dir)
        parts_dir.mkdir(parents=True, exist_ok=True)
        segs = _load_segments(parts_dir)
    done = sum(g["frames"] for g in segs)
    t0 = time.time()
    n = 0
    if done < n_expected:
        n = _render_frames(clip_video, calib, info, s, start, dur, n_expected, done, fps, tmp, segs, parts_dir,
                           progress, cancel, pause)
    if segmented:
        if progress:
            progress(0.999, "joining segments and adding the audio")
        from .video import join_segments
        join_segments([parts_dir / g["file"] for g in segs], tmp, audio_src=clip_video, audio_stream=s.audio_stream,
                      audio_start=start, duration=dur)
    if s.metadata:
        spatial.inject(tmp, "lr" if s.mode == "180" else "tb", s.mode)
    os.replace(tmp, out_path)
    if segmented:
        import shutil
        shutil.rmtree(parts_dir, ignore_errors=True)
    el = time.time() - t0
    if progress:
        resumed = f", {n} in this run" if done else ""
        progress(1.0, f"done: {done + n} frames{resumed} in {el:.0f}s ({n / max(el, 1e-6):.1f} fps)")
    return {"frames": done + n, "seconds": el, "path": str(out_path), "settings": asdict(s)}


def _render_frames(clip_video, calib, info, s, start, dur, n_expected, done, fps, tmp, segs, parts_dir,
                   progress, cancel, pause) -> int:
    """Stitch and encode frames done..n_expected-1: to tmp (with audio) in one pass, or as the next segment
    in parts_dir. Returns the number of frames encoded."""
    fw, fh = info["width"], info["height"]
    segmented = parts_dir is not None
    rig = load_rig(calib, LAYOUT)
    w, h = s.out_size()
    with GPU_LOCK:                                    # free the editor's cached still stitchers
        _STILL_CACHE.clear()
        torch.cuda.empty_cache()
    st = make_stitcher(rig, s)
    warm = min(done, WARMUP_FRAMES) if s.stitch == "hq" else 0
    k0 = done - warm                                  # first frame decoded (of the render's range)
    src = None
    if s.stitch == "hq" and is_flashvsr(s.sr_model):
        try:
            src = _flashvsr_prepass(st, rig, clip_video, info, start, dur, n_expected, s, progress,
                                    _Either(cancel, pause if segmented else None), skip=k0)
        except Cancelled:
            if segmented and pause is not None and pause.is_set() and not (cancel is not None and cancel.is_set()):
                raise Paused(done, n_expected)
            raise

    from .video import Encoder, StreamReader
    # a resume seeks to the same start as the first run and drops k0 frames, so it lands on exactly the
    # next frame (a seek to start + k0/fps could be a frame out, from rounding)
    if s.decode_half and s.stitch == "basic":
        fw, fh = fw // 2, fh // 2
        readers = [StreamReader(clip_video, i, fw, fh, start, dur, resize=(fw, fh), codec=info["codec"],
                                skip_frames=k0) for i in range(2)]
    else:
        readers = [StreamReader(clip_video, i, fw, fh, start, dur, skip_frames=k0) for i in range(2)]
    seg_file = parts_dir / f"seg{len(segs):03d}.mp4" if segmented else tmp
    enc = Encoder(seg_file, w, h, info["fps_num"], info["fps_den"], s.codec, s.bits, s.cq, s.preset,
                  audio_src=None if segmented else clip_video, audio_stream=s.audio_stream, audio_start=start,
                  duration=dur, gop=s.gop)
    n, t0, last = 0, time.time(), 0.0
    p0 = 0.0 if src is None else src.share          # progress bar share already used by the pre-pass
    cat_dim = 2 if s.mode == "180" else 1
    # HQ: pipeline two frames. This thread runs the first half of frame t+1 (temporal filter, depth: mostly
    # RAFT, long GPU kernels) while a second thread runs frame t's eye renders (thousands of small kernels
    # driven from Python) on its own CUDA stream, so each fills the other's gaps. Same results as in order.
    # It holds two frames' working sets in two allocator pools, though. Measured (RTX 4090, VR180, 0.7 VRAM
    # cap): 15-20% faster up to 3456 per eye, and at 4096 without video SR; at 4096 with FlashVSR detail it
    # needs 22 GB, spills or runs out, and is 2.3x SLOWER (8.4 vs 3.6 s/frame). VUZE_PIPELINE=1/0 forces it.
    mode = os.environ.get("VUZE_PIPELINE", "auto")
    big = w * h > 24e6 and is_flashvsr(s.sr_model)
    pipelined = (s.stitch == "hq" and getattr(st, "pipelinable", False) and torch.cuda.is_available()
                 and (mode == "1" or (mode == "auto" and not big)))
    back = _EyeRenderThread(st, enc, cat_dim, s.bits) if pipelined else None
    paused = False
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if segmented and pause is not None and pause.is_set():
                paused = True
                break
            bufs = [r.read() for r in readers]
            if any(b is None for b in bufs):
                break
            with torch.no_grad(), GPU_LOCK:
                streams = [nv12_to_rgb(torch.frombuffer(b, dtype=torch.uint8).to(DEV, non_blocking=True), fw, fh)
                           for b in bufs]
                if warm > 0:                          # resuming: settle the temporal filters, output discarded
                    if progress:
                        progress(p0 + (1 - p0) * done / n_expected, f"resuming at frame {done}: warming up")
                    st(streams)
                    warm -= 1
                    if warm == 0:
                        t0 = time.time()              # the speed shown counts only frames that are kept
                    continue
                if back is not None and getattr(st, "oom", 0) and mode != "1":
                    # short of GPU memory (another app may hold some): finish the frames in flight, then
                    # go on one frame at a time rather than thrash
                    back.close()
                    back = None
                    torch.cuda.empty_cache()
                    log.info("render: GPU memory is short; continuing without frame pipelining")
                if back is not None:
                    back.put(st.prepare(streams))
                else:
                    L, R = st(streams)
                    enc.write(rgb_to_yuv420(torch.cat([L, R], dim=cat_dim), s.bits))
            n += 1
            now = time.time()
            if progress and (n == 1 or now - last > 1.0):
                last, el = now, now - t0
                rate = f"{n / el:.1f} fps" if n >= el else f"{el / n:.1f} s/frame"
                eta = (n_expected - done - n) * el / n
                progress(min(p0 + (1 - p0) * (done + n) / n_expected, 0.999),
                         f"stitching {done + n}/{n_expected} frames, {rate}, {eta / 60:.0f} min left")
        if back is not None:
            back.close()
        enc.close()
    except BaseException:
        if back is not None:
            back.abort()
        enc.abort()
        if src is not None:
            src.close()
        for r in readers:
            r.close()
        try:
            seg_file.unlink(missing_ok=True)          # earlier segments stay: a resume can still use them
        except OSError:
            pass
        raise
    for r in readers:
        r.close()
    if src is not None:
        src.close()
    if segmented:
        if n > 0:
            segs.append({"file": seg_file.name, "frames": n})
            _save_segments(parts_dir, segs)
        else:
            seg_file.unlink(missing_ok=True)
        if paused:
            raise Paused(done + n, n_expected)
    return n


class _EyeRenderThread:
    """Second stage of the pipelined HQ render: eye renders + colour conversion + encoder hand-off, in
    frame order, on its own CUDA stream. The queue holds one prepared frame, so the two stages stay at
    most one frame apart."""

    def __init__(self, st, enc, cat_dim: int, bits: int):
        self.st, self.enc, self.cat_dim, self.bits = st, enc, cat_dim, bits
        self.q: queue.Queue = queue.Queue(maxsize=1)
        self.err: BaseException | None = None
        self.stop = False
        self.stream = torch.cuda.Stream()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def put(self, prepared):
        ev = torch.cuda.Event()
        ev.record()                                  # prepared tensors are complete on the producer's stream
        while True:
            if self.err is not None:
                raise self.err
            try:
                self.q.put((prepared, ev), timeout=0.5)
                return
            except queue.Full:
                continue

    def _run(self):
        try:
            while True:
                item = self.q.get()
                if item is None or self.stop:
                    return
                prepared, ev = item
                with torch.no_grad(), torch.cuda.stream(self.stream):
                    self.stream.wait_event(ev)
                    L, R = self.st.finish(prepared)
                    # synchronous download: this stream's work is complete before the frame's tensors
                    # (allocated on the producer's stream) are released below
                    buf = rgb_to_yuv420(torch.cat([L, R], dim=self.cat_dim), self.bits)
                del prepared, L, R
                self.enc.write(buf)
        except BaseException as e:  # noqa: BLE001  (re-raised on the producer's thread)
            self.err = e
            while True:                              # keep draining so the producer never blocks
                try:
                    if self.q.get(timeout=0.5) is None:
                        return
                except queue.Empty:
                    continue

    def close(self):
        self.q.put(None)
        self.thread.join()
        if self.err is not None:
            raise self.err

    def abort(self):
        self.stop = True
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout=60)

def _decode_at(clip_video: str, info: dict, t: float, n: int = 1) -> list[list[torch.Tensor]]:
    """n consecutive frames from time t: [[stream0, stream1], ...] on the GPU."""
    from .video import StreamReader
    fw, fh = info["width"], info["height"]
    readers = [StreamReader(clip_video, i, fw, fh, t, (n + 0.5) / info["fps"]) for i in range(2)]
    out = []
    try:
        for _ in range(n):
            bufs = [r.read() for r in readers]
            if any(b is None for b in bufs):
                break
            out.append([nv12_to_rgb(torch.frombuffer(b, dtype=torch.uint8).to(DEV), fw, fh) for b in bufs])
    finally:
        for r in readers:
            r.close()
    return out


def probe_used_cameras(st, clip_video: str, info: dict, times: list[float]) -> set[int]:
    """Cameras the HQ stitcher draws on for this view, over a few frames of the range (detail off)."""
    st.ods.used_frac = {}
    for t in times:
        frames = _decode_at(clip_video, info, t)
        if not frames:
            continue
        st.reset()
        with torch.no_grad(), GPU_LOCK:
            st(frames[0])
    st.reset()
    # lenses touching only a sliver of the view (e.g. the back pair at a VR180 window's edges) add
    # nothing visible but would cost a full FlashVSR pass each; they simply get no SR detail
    return {c for c, f in st.ods.used_frac.items() if f > 0.002}


def _flashvsr_prepass(st, rig, clip_video, info, start, dur, n_frames, s, progress, cancel, skip: int = 0):
    from .flashvsr import FlashVSRSource, lens_regions, used_tiles
    if progress:
        progress(0.0, "FlashVSR: finding the lenses this view uses")
    times = [start + dur * f for f in (0.02, 0.5, 0.95)]
    cams = probe_used_cameras(st, clip_video, info, times)
    with GPU_LOCK:
        regions = lens_regions(st.ods, rig, cams)
    src = FlashVSRSource(s.sr_model, clip_video, start, n_frames, f"{info['fps_num']}/{info['fps_den']}",
                         info["width"], info["height"], used_tiles(rig, cams), regions)
    # progress bar share of the pre-pass, from the expected costs (~4 s/frame for the stitch itself)
    pre = src.eta_seconds()
    src.share = pre / (pre + n_frames * 4.0)
    with GPU_LOCK:
        torch.cuda.empty_cache()                   # give the FlashVSR process the room
    try:
        src.prepare(progress=(lambda f, m: progress(src.share * f, m)) if progress else None, cancel=cancel)
    except InterruptedError:
        raise Cancelled()
    src.open(skip=skip)                            # a resumed render starts part-way into the range
    st.sr_source = src
    return src


@torch.no_grad()
def still(clip_video: str, calib: str, t: float, s: RenderSettings,
          progress: Callable[[float, str], None] | None = None,
          cancel: threading.Event | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Stitch the single frame at time t with settings s; returns (L, R) (3,H,W) float on the GPU."""
    from .video import StreamReader
    prog = progress or (lambda f, m: None)
    info = video_info(clip_video)
    fw, fh = info["width"], info["height"]
    t = min(max(0.0, t), max(0.0, info["duration"] - 2 / info["fps"]))
    if s.stitch == "hq" and is_flashvsr(s.sr_model):
        return _still_flashvsr(clip_video, calib, t, s, info, prog, cancel)
    prog(0.05, "decoding the frame")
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
        key = (calib, s.mode, s.eye_width, s.yaw, s.pitch, s.roll, s.stitch, s.ipd_mm, s.flow_refine,
               s.sr_model, s.sr_strength, s.native_pair, s.layered_depth, s.motion_stitch)
        st = _STILL_CACHE.get(key)
        if st is None:
            prog(0.25, "loading the stitcher" + (" and its models" if s.stitch == "hq" else ""))
            # keep one per kind (stitch, upscaled or not), so the editor's still variants don't evict each other
            for k in [k for k in _STILL_CACHE if (k[6], k[9] is None) == (s.stitch, s.sr_model is None)]:
                del _STILL_CACHE[k]
            st = _STILL_CACHE[key] = make_stitcher(load_rig(calib, LAYOUT), s)
        elif hasattr(st, "reset"):
            st.reset()
        prog(0.6, "stitching" + (" (depth, flow, upscaling)" if s.sr_model and s.stitch == "hq"
                                 else " (depth and flow)" if s.stitch == "hq" else ""))
        L, R = st(streams)
        torch.cuda.synchronize()
    return L, R


_STILL_CACHE: dict = {}


def release_gpu():
    """Hand the GPU memory back to the system: drop the cached still stitchers and upscaler, collect the
    render's stitcher if a reference cycle (or the stopping exception's traceback) still holds it, and
    empty torch's allocator cache, which otherwise keeps every freed block for reuse. For when a render
    stops (done, paused, cancelled or failed), so a paused job leaves the GPU free for other work."""
    import gc
    from . import sr
    with GPU_LOCK:
        _STILL_CACHE.clear()
        sr._CACHE.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def native_eye_width(calib: str, mode: str) -> int:
    """Eye width matching the lenses' own resolution: their focal length (pixels per radian at the lens
    centre, ~547 on Vuze, i.e. ~9.5 px per degree) spread over the eye's 180 or 360 degrees, to 16 px."""
    import numpy as np
    f = float(np.mean([c.K[0, 0] for c in load_rig(calib, LAYOUT).cams]))
    return int(round(f * math.pi * (1 if mode == "180" else 2) / 16)) * 16
FVSR_STILL_HISTORY = 16                               # frames of history FlashVSR sees before a still


def _still_flashvsr(clip_video, calib, t, s, info, prog=lambda f, m: None, cancel=None):
    """A still with video SR: FlashVSR runs over the frames leading up to t (it needs history), then the
    last one is stitched with that detail."""
    from .flashvsr import FlashVSRSource, lens_regions, used_tiles
    prog(0.01, "finding the lenses this view uses")
    fps = info["fps"]
    t0 = max(0.0, t - FVSR_STILL_HISTORY / fps)
    n = int(round((t - t0) * fps)) + 1
    rig = load_rig(calib, LAYOUT)
    with GPU_LOCK:
        _STILL_CACHE.clear()
        torch.cuda.empty_cache()
    st = make_stitcher(rig, s)
    cams = probe_used_cameras(st, clip_video, info, [t])
    with GPU_LOCK:
        regions = lens_regions(st.ods, rig, cams)
    src = FlashVSRSource(s.sr_model, clip_video, t0, n, f"{info['fps_num']}/{info['fps_den']}",
                         info["width"], info["height"], used_tiles(rig, cams), regions)
    with GPU_LOCK:
        torch.cuda.empty_cache()
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    try:
        src.prepare(progress=lambda f, m: prog(0.05 + 0.85 * f, m), cancel=cancel)
    except InterruptedError:
        raise Cancelled()
    prog(0.92, "stitching with the upscaled detail")
    src.open(skip=n - 1)
    st.sr_source = src
    frames = _decode_at(clip_video, info, t0, n)         # same seek as the pre-pass: last = frame at t
    try:
        with GPU_LOCK:
            st.reset()
            L, R = st(frames[-1])
            torch.cuda.synchronize()
    finally:
        src.close()
    del st
    return L, R


def proxy_settings() -> RenderSettings:
    """Low-res 360 over-under H.264 used by the editor: browser friendly, keyframe every 15 frames for scrubbing."""
    return RenderSettings(mode="360", eye_width=2048, codec="h264", bits=8, cq=24, preset="p4", gop=15, metadata=False,
                          decode_half=True)


class FramePreview:
    """Single basic-stitched 360 over-under frames on demand, for clips without a preview video.
    Keeps the decoders open, so stepping forward (frame by frame or playing) only decodes the new frames."""
    WIDTH = 2048

    def __init__(self):
        self.lock = threading.Lock()
        self.key = None
        self.readers = None
        self.next_idx = None
        self.stitcher = None
        self.stitch_key = None

    def _close(self):
        if self.readers:
            for r in self.readers:
                r.close()
        self.readers = None

    def _near(self, clip_video: str, idx: int) -> bool:
        """The open decoders reach frame idx by decoding forward (NVDEC: a few ms a frame)."""
        return self.key == clip_video and self.readers is not None and self.next_idx <= idx <= self.next_idx + 45

    def cheap(self, clip_video: str, t: float) -> bool:
        """frame() would answer quickly: no other request is decoding and no reopen (~0.2-1 s) is needed."""
        if self.lock.locked() or self.key != clip_video:
            return False
        return self._near(clip_video, int(round(t * self.fps)))

    @torch.no_grad()
    def frame(self, clip_video: str, calib: str, t: float) -> torch.Tensor:
        """(3, W, W) RGB float on the GPU: 360 over-under, left eye on top."""
        from .video import StreamReader
        with self.lock:
            info = video_info(clip_video)
            fps = info["fps"]
            fw, fh = info["width"] // 2, info["height"] // 2
            idx = int(round(max(0.0, min(t, info["duration"] - 1.5 / fps)) * fps))
            self.fps = fps
            if not self._near(clip_video, idx):
                self._close()
                ts = idx / fps
                self.readers = [StreamReader(clip_video, i, fw, fh, ts, None, prefetch=3,
                                             resize=(fw, fh), codec=info["codec"], quick_start=True)
                                for i in range(2)]
                self.key, self.next_idx = clip_video, idx
            bufs = None
            while self.next_idx <= idx:
                bufs = [r.read() for r in self.readers]
                if any(b is None for b in bufs):
                    self._close()
                    raise ValueError(f"could not decode a frame at {t:.2f}s")
                self.next_idx += 1
            if self.stitch_key != calib:
                s = RenderSettings(mode="360", eye_width=self.WIDTH, stitch="basic")
                self.stitcher = make_stitcher(load_rig(calib, LAYOUT), s)
                self.stitch_key = calib
            with GPU_LOCK:
                streams = [nv12_to_rgb(torch.frombuffer(b, dtype=torch.uint8).to(DEV), fw, fh) for b in bufs]
                L, R = self.stitcher(streams)
                return torch.cat([L, R], 1)


class KeyframeIndex:
    """Every keyframe of a clip (each 0.5 s on Vuze cameras), basic-stitched at 1024 px and kept as JPEG.
    Built in the background when the editor opens a clip, in one pass that decodes only the keyframes:
    opening a Vuze file and seeking costs 0.2-1 s, so a timeline click shows the nearest keyframe at once
    and the exact frame follows."""
    WIDTH = 1024

    def __init__(self, clip_video: str, calib: str):
        self.clip_video, self.calib = clip_video, calib
        self.times: list[float] = []
        self.jpegs: list[bytes] = []
        self.lock = threading.Lock()
        self.done = False
        self.error: str | None = None
        self._stop = threading.Event()
        self._procs: list = []
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()
        for p in self._procs:
            if p.poll() is None:
                p.kill()

    def nearest(self, t: float) -> tuple[bytes, float] | None:
        with self.lock:
            if not self.times:
                return None
            import bisect
            i = bisect.bisect_left(self.times, t)
            cands = [j for j in (i - 1, i) if 0 <= j < len(self.times)]
            j = min(cands, key=lambda j: abs(self.times[j] - t))
            if not self.done and i >= len(self.times) and t - self.times[j] > 1.0:
                return None                     # not decoded that far yet
            return self.jpegs[j], self.times[j]

    def _run(self):
        import subprocess
        import cv2
        from .ffmpeg import tool
        try:
            info = video_info(self.clip_video)
            w, h = info["width"] // 4 // 2 * 2, info["height"] // 4 // 2 * 2
            nbytes = w * h * 3 // 2
            procs, stamps = [], []
            for i in range(2):
                p = subprocess.Popen(
                    [tool("ffmpeg"), "-v", "info", "-nostdin", "-probesize", "100000", "-analyzeduration", "0",
                     "-skip_frame", "nokey", "-i", self.clip_video, "-map", f"0:v:{i}",
                     "-vf", f"showinfo,scale={w}:{h}:flags=fast_bilinear", "-fps_mode", "passthrough",
                     "-f", "rawvideo", "-pix_fmt", "nv12", "-"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                q: queue.Queue = queue.Queue()

                def times(p=p, q=q):                       # showinfo logs each frame's timestamp
                    for line in p.stderr:
                        m = re.search(rb"pts_time:\s*([-0-9.]+)", line)
                        if m:
                            q.put(float(m.group(1)))
                    q.put(None)
                threading.Thread(target=times, daemon=True).start()
                procs.append(p)
                stamps.append(q)
            self._procs = procs
            st = make_stitcher(load_rig(self.calib, LAYOUT), RenderSettings(mode="360", eye_width=self.WIDTH, stitch="basic"))
            while not self._stop.is_set():
                bufs = [p.stdout.read(nbytes) for p in procs]
                if any(len(b) < nbytes for b in bufs):
                    break
                ts = [q.get(timeout=30) for q in stamps]
                if any(x is None for x in ts):
                    break
                with torch.no_grad(), GPU_LOCK:
                    L, R = st([nv12_to_rgb(torch.frombuffer(b, dtype=torch.uint8).to(DEV), w, h) for b in bufs])
                    img = (torch.cat([L, R], 1).clamp(0, 1).permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()
                ok, jpg = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self.lock:
                    self.times.append(ts[0])
                    self.jpegs.append(jpg.tobytes())
        except Exception as e:  # noqa: BLE001 - only a preview aid; the exact frame path still works
            self.error = str(e)
        finally:
            self.stop()
            self.done = True
