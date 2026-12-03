"""Locating and probing with ffmpeg."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

_CANDIDATES = [r"C:\Program Files\ffmpeg\bin"]


@lru_cache
def tool(name: str) -> str:
    env = os.environ.get("VUZE_FFMPEG_DIR")
    dirs = ([env] if env else []) + _CANDIDATES
    for d in dirs:
        p = Path(d) / f"{name}.exe"
        if p.exists():
            return str(p)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"{name} not found; set VUZE_FFMPEG_DIR")


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        [tool("ffprobe"), "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, check=True, text=True)
    return json.loads(out.stdout)


def video_info(path: str | Path) -> dict:
    """Cached per file (path, size, mtime); returns a copy."""
    st = os.stat(path)
    return dict(_video_info(str(path), st.st_size, st.st_mtime_ns))


@lru_cache(maxsize=512)
def _video_info(path: str, size: int, mtime: int) -> dict:
    info = probe(path)
    vids = [s for s in info["streams"] if s["codec_type"] == "video"]
    auds = [s for s in info["streams"] if s["codec_type"] == "audio"]
    num, den = (int(x) for x in vids[0]["r_frame_rate"].split("/"))
    return {
        "width": vids[0]["width"], "height": vids[0]["height"], "codec": vids[0].get("codec_name", "h264"),
        "fps_num": num, "fps_den": den, "fps": num / den,
        "duration": float(info["format"]["duration"]),
        "frames": int(vids[0].get("nb_frames", 0)) or None,
        "video_streams": len(vids), "audio_streams": len(auds),
    }
