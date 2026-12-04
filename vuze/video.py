"""Streaming decode (NVDEC via ffmpeg) and encode (NVENC via ffmpeg) through pipes."""
from __future__ import annotations

import functools
import queue
import subprocess
import threading
from pathlib import Path

from .ffmpeg import tool, video_info

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@functools.lru_cache(maxsize=None)
def av1_nvenc_ok() -> bool:
    """Whether this GPU can encode AV1 with NVENC (RTX 40 series or later): encodes one tiny 10-bit frame."""
    try:
        r = subprocess.run([tool("ffmpeg"), "-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=c=gray:s=256x256:d=0.04",
                            "-pix_fmt", "p010le", "-c:v", "av1_nvenc", "-frames:v", "1", "-f", "null", "-"],
                           capture_output=True, timeout=30, creationflags=_NO_WINDOW)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def default_codec() -> str:
    """AV1 where the GPU can encode it (Quest 3 and later decode it in hardware, and it is smaller at the same
    quality); HEVC otherwise."""
    return "av1" if av1_nvenc_ok() else "hevc"


class StreamReader:
    """Decodes one video stream of a file to raw NV12 frames, on a background thread."""

    def __init__(self, path: str | Path, stream: int, width: int, height: int,
                 start: float = 0.0, duration: float | None = None, hwaccel: bool = True, prefetch: int = 6,
                 resize: tuple[int, int] | None = None, codec: str | None = None, quick_start: bool = False,
                 skip_frames: int = 0):
        """resize=(w, h) with the stream's codec name: scale inside the NVDEC decoder (cheap previews);
        width/height are then the output size. quick_start: first frame as soon as possible (seeking in
        the editor) with a minimal probe (the MP4 index has all it needs; saves ~65 ms).
        skip_frames: drop this many frames after `start` (decoded, not sent): exactly the frames a reader
        from `start` would have returned first, which a seek to a later time can't promise. `duration`
        still counts from `start`."""
        self.frame_bytes = width * height * 3 // 2
        cmd = [tool("ffmpeg"), "-v", "error", "-nostdin"]
        if quick_start:
            cmd += ["-probesize", "100000", "-analyzeduration", "0"]
        if resize and codec:
            cmd += ["-c:v", f"{codec}_cuvid", "-resize", f"{resize[0]}x{resize[1]}"]
        elif hwaccel:
            cmd += ["-hwaccel", "cuda"]
        if start > 0:
            cmd += ["-ss", f"{start:.6f}"]
        cmd += ["-i", str(path)]
        if skip_frames > 0:
            fps = video_info(path)["fps"]
            cmd += ["-vf", f"trim=start_frame={int(skip_frames)},setpts=PTS-STARTPTS"]
            if duration is not None:
                duration = max(duration - skip_frames / fps, 0.5 / fps)
        if duration is not None:
            cmd += ["-t", f"{duration:.6f}"]
        cmd += ["-map", f"0:v:{stream}", "-f", "rawvideo", "-pix_fmt", "nv12", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     bufsize=self.frame_bytes * 2, creationflags=_NO_WINDOW)
        self.q: queue.Queue = queue.Queue(maxsize=prefetch)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while True:
                buf = self.proc.stdout.read(self.frame_bytes)
                if not buf or len(buf) < self.frame_bytes:
                    break
                self.q.put(buf)
        finally:
            self.q.put(None)

    def read(self) -> bytes | None:
        return self.q.get()

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


class Encoder:
    """Encodes raw NV12/P010 frames written from Python, muxing audio from the source file."""

    def __init__(self, out: str | Path, width: int, height: int, fps_num: int, fps_den: int,
                 codec: str = "hevc", bits: int = 10, cq: int = 18, preset: str = "p6",
                 audio_src: str | Path | None = None, audio_stream: int = 0,
                 audio_start: float = 0.0, duration: float | None = None, gop: int | None = None):
        pix_in = "nv12" if bits == 8 else "p010le"
        cmd = [tool("ffmpeg"), "-v", "error", "-y", "-nostdin",
               "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{width}x{height}",
               "-framerate", f"{fps_num}/{fps_den}", "-i", "-"]
        if audio_src is not None:
            if audio_start > 0:
                cmd += ["-ss", f"{audio_start:.6f}"]
            cmd += ["-i", str(audio_src)]
        cmd += ["-map", "0:v"]
        if audio_src is not None:
            cmd += ["-map", f"1:a:{audio_stream}?", "-c:a", "aac", "-b:a", "256k"]
            if duration is not None:
                cmd += ["-t", f"{duration:.6f}"]
        if codec == "hevc":
            cmd += ["-c:v", "hevc_nvenc", "-profile:v", "main10" if bits == 10 else "main", "-tag:v", "hvc1"]
        elif codec == "h264":
            if bits != 8:
                raise ValueError("h264 path is 8-bit only")
            cmd += ["-c:v", "h264_nvenc", "-profile:v", "high"]
        elif codec == "av1":
            cmd += ["-c:v", "av1_nvenc"]
        else:
            raise ValueError(codec)
        cmd += ["-preset", preset, "-tune", "hq", "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
                "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
        if gop:
            cmd += ["-g", str(gop)]
        cmd += [str(out)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
        self.q: queue.Queue = queue.Queue(maxsize=4)
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while True:
                buf = self.q.get()
                if buf is None:
                    break
                self.proc.stdin.write(buf)
        except (BrokenPipeError, OSError) as e:
            self.error = str(e)
        finally:
            try:
                self.proc.stdin.close()
            except OSError:
                pass

    def write(self, buf: bytes):
        if self.error:
            raise RuntimeError(f"encoder failed: {self.error}: {self.stderr()}")
        self.q.put(buf)

    def stderr(self) -> str:
        try:
            return self.proc.stderr.read().decode(errors="replace") if self.proc.poll() is not None else ""
        except Exception:
            return ""

    def close(self) -> int:
        self.q.put(None)
        self.thread.join()
        err = self.proc.stderr.read().decode(errors="replace")
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg encoder exited {rc}: {err.strip()}")
        return rc

    def abort(self):
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        if self.proc.poll() is None:
            self.proc.kill()


def join_segments(segments: list[Path], out: str | Path, audio_src: str | Path | None = None, audio_stream: int = 0,
                  audio_start: float = 0.0, duration: float | None = None):
    """Joins video-only segments of one encode (same codec and settings: a render that was paused and
    resumed) without re-encoding, and muxes the source's audio for the whole range."""
    out = Path(out)
    lst = out.with_name(out.stem + ".segments.txt")
    lst.write_text("".join(f"file '{Path(p).resolve().as_posix()}'\n" for p in segments), encoding="utf-8")
    cmd = [tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-f", "concat", "-safe", "0", "-i", str(lst)]
    if audio_src is not None:
        if audio_start > 0:
            cmd += ["-ss", f"{audio_start:.6f}"]
        cmd += ["-i", str(audio_src)]
    cmd += ["-map", "0:v", "-c:v", "copy"]
    if audio_src is not None:
        cmd += ["-map", f"1:a:{audio_stream}?", "-c:a", "aac", "-b:a", "256k"]
        if duration is not None:
            cmd += ["-t", f"{duration:.6f}"]
    cmd += [str(out)]
    try:
        r = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
        if r.returncode != 0:
            raise RuntimeError(f"joining the render's segments failed: {r.stderr.decode(errors='replace').strip()[-800:]}")
    finally:
        lst.unlink(missing_ok=True)
