"""Vuze remaster editor: local web server.

  uv run python -m editor            -> http://127.0.0.1:8180
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import traceback
import uuid
from dataclasses import asdict, fields
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from vuze.ffmpeg import video_info
from vuze.pipeline import Cancelled, Clip, RenderSettings, find_clips, output_name, proxy_settings, render, still
from vuze.sr import available_models

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "editor"
PROXIES = WORK / "proxies"
PROJECTS = WORK / "projects"
STILLS = WORK / "stills"
STATE_FILE = WORK / "state.json"
LIBRARY_CACHE = WORK / "library.json"
for d in (PROXIES, PROJECTS, STILLS):
    d.mkdir(parents=True, exist_ok=True)

DEFAULT_STATE = {"roots": [r"H:\Photos1"], "output_dir": str(ROOT / "output")}
SETTING_KEYS = {f.name for f in fields(RenderSettings)}


def load_json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def save_json(p: Path, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, p)


# ----------------------------------------------------------------------------------------------
# clip registry
# ----------------------------------------------------------------------------------------------
class Library:
    def __init__(self):
        self.lock = threading.Lock()
        self.clips: dict[str, Clip] = {}
        self.info: dict[str, dict] = {}
        self.scanned = False

    def scan(self, roots: list[str]):
        found: dict[str, Clip] = {}
        for r in roots:
            if Path(r).exists():
                for c in find_clips(r):
                    found[c.id] = c
        with self.lock:
            self.clips = found
            self.scanned = True
        save_json(LIBRARY_CACHE, {"roots": roots, "clips": [asdict(c) for c in found.values()]})

    def load_cached(self, roots: list[str]) -> bool:
        cache = load_json(LIBRARY_CACHE, None)
        if not cache or cache.get("roots") != roots:
            return False
        self.clips = {c["id"]: Clip(**c) for c in cache["clips"]}
        self.scanned = True
        return True

    def get(self, cid: str) -> Clip:
        c = self.clips.get(cid)
        if c is None:
            raise HTTPException(404, "unknown clip")
        return c

    def clip_info(self, cid: str) -> dict:
        if cid not in self.info:
            self.info[cid] = video_info(self.get(cid).video)
        return self.info[cid]


def proxy_path(cid: str) -> Path:
    return PROXIES / f"{cid}.mp4"


def thumb_path(c: Clip) -> Path | None:
    d = Path(c.video).parent
    for pat in (f"{c.name}_508_254.jpg", f"{c.name}_152_76.jpg"):
        p = d / pat
        if p.exists():
            return p
    return None


def default_settings() -> dict:
    s = asdict(RenderSettings())
    s["eye_width"] = 2880
    s["stitch"] = "hq"
    return s


def clip_settings(cid: str) -> dict:
    s = default_settings()
    s.update({k: v for k, v in load_json(PROJECTS / f"{cid}.json", {}).items() if k in SETTING_KEYS})
    return s


# ----------------------------------------------------------------------------------------------
# jobs (one GPU worker)
# ----------------------------------------------------------------------------------------------
class Jobs:
    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.cancels: dict[str, threading.Event] = {}
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, kind: str, clip: Clip, settings: RenderSettings, out: Path) -> dict:
        for j in self.jobs.values():
            if j["status"] in ("queued", "running") and j["output"] == str(out):
                return j
        jid = uuid.uuid4().hex[:8]
        job = {"id": jid, "kind": kind, "clip_id": clip.id, "clip": f"{clip.shoot} / {clip.name}",
               "status": "queued", "progress": 0.0, "message": "queued", "output": str(out),
               "settings": asdict(settings), "created": time.time()}
        self.jobs[jid] = job
        self.cancels[jid] = threading.Event()
        self.q.put((jid, clip, settings, out))
        return job

    def cancel(self, jid: str):
        if jid in self.cancels:
            self.cancels[jid].set()
            if self.jobs[jid]["status"] == "queued":
                self.jobs[jid].update(status="cancelled", message="cancelled")

    def _worker(self):
        while True:
            jid, clip, settings, out = self.q.get()
            job = self.jobs[jid]
            if job["status"] == "cancelled":
                continue
            job.update(status="running", message="starting", started=time.time())

            def prog(p, m, job=job):
                job.update(progress=p, message=m)
            try:
                render(clip.video, clip.calib, out, settings, progress=prog, cancel=self.cancels[jid])
                job.update(status="done", progress=1.0)
            except Cancelled:
                job.update(status="cancelled", message="cancelled")
            except Exception as e:  # noqa: BLE001 - report any failure to the UI
                traceback.print_exc()
                job.update(status="error", message=str(e)[-600:])
            job["finished"] = time.time()


# ----------------------------------------------------------------------------------------------
# app
# ----------------------------------------------------------------------------------------------
app = FastAPI(title="Vuze Remaster Editor")
lib = Library()
jobs = Jobs()


def state() -> dict:
    s = dict(DEFAULT_STATE)
    s.update(load_json(STATE_FILE, {}))
    return s


@app.get("/api/state")
def get_state():
    return state()


@app.put("/api/state")
def put_state(body: dict = Body(...)):
    s = state()
    for k in ("roots", "output_dir"):
        if k in body:
            s[k] = body[k]
    save_json(STATE_FILE, s)
    if "roots" in body:
        lib.scan(s["roots"])
    return s


@app.get("/api/clips")
def list_clips(refresh: bool = False):
    roots = state()["roots"]
    if refresh or not (lib.scanned or lib.load_cached(roots)):
        lib.scan(roots)
    return [{**asdict(c), "has_proxy": proxy_path(c.id).exists(), "has_thumb": thumb_path(c) is not None}
            for c in lib.clips.values()]


@app.get("/api/clips/{cid}")
def get_clip(cid: str):
    c = lib.get(cid)
    return {**asdict(c), "info": lib.clip_info(cid), "settings": clip_settings(cid),
            "has_proxy": proxy_path(cid).exists()}


@app.put("/api/clips/{cid}/settings")
def put_settings(cid: str, body: dict = Body(...)):
    lib.get(cid)
    s = clip_settings(cid)
    s.update({k: v for k, v in body.items() if k in SETTING_KEYS})
    save_json(PROJECTS / f"{cid}.json", s)
    return s


@app.get("/api/clips/{cid}/thumb")
def get_thumb(cid: str):
    p = thumb_path(lib.get(cid))
    if p is None:
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/clips/{cid}/proxy.mp4")
def get_proxy(cid: str):
    p = proxy_path(cid)
    if not p.exists():
        raise HTTPException(404, "proxy not built")
    return FileResponse(p, media_type="video/mp4")


@app.post("/api/clips/{cid}/proxy")
def make_proxy(cid: str):
    c = lib.get(cid)
    if c.calib is None:
        raise HTTPException(400, "no calibration file for this clip")
    return jobs.submit("proxy", c, proxy_settings(), proxy_path(cid))


@app.post("/api/clips/{cid}/render")
def make_render(cid: str, body: dict = Body(...)):
    c = lib.get(cid)
    if c.calib is None:
        raise HTTPException(400, "no calibration file for this clip")
    s = RenderSettings(**{k: v for k, v in clip_settings(cid).items() if k in SETTING_KEYS})
    for k, v in body.items():
        if k in SETTING_KEYS:
            setattr(s, k, v)
    out_dir = Path(state()["output_dir"])
    name = output_name(c.name, s)
    if s.start > 0 or s.end is not None:
        name = name.replace(".mp4", f"_{s.start:.1f}-{(s.end if s.end is not None else 0):.1f}s.mp4")
    return jobs.submit("render", c, s, out_dir / c.shoot / name)


@app.get("/api/models")
def list_models():
    return available_models()


@app.post("/api/clips/{cid}/still")
def make_still(cid: str, body: dict = Body(...)):
    """Full-quality single frame at body["t"] with the clip's settings (overridable), as SBS/OU JPEG."""
    import cv2
    import torch
    c = lib.get(cid)
    if c.calib is None:
        raise HTTPException(400, "no calibration file for this clip")
    s = RenderSettings(**{k: v for k, v in clip_settings(cid).items() if k in SETTING_KEYS})
    for k, v in body.items():
        if k in SETTING_KEYS:
            setattr(s, k, v)
    t = float(body.get("t", 0.0))
    t0 = time.time()
    L, R = still(c.video, c.calib, t, s)
    secs = time.time() - t0
    frame = torch.cat([L, R], dim=2 if s.mode == "180" else 1)
    img = (frame.clamp(0, 1).permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()[..., ::-1]
    tag = f"{s.stitch}{'_' + Path(s.sr_model).stem if (s.sr_model and s.stitch == 'hq') else ''}"
    name = f"{cid}_{t:.3f}_{s.mode}_{s.yaw:.1f}_{s.pitch:.1f}_{s.roll:.1f}_{s.eye_width}_{tag}.jpg"
    cv2.imwrite(str(STILLS / name), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    olds = sorted(STILLS.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
    for p in olds[:-40]:
        p.unlink(missing_ok=True)
    return {"url": f"/api/stills/{name}", "seconds": secs, "stitch": tag, "mode": s.mode,
            "width": img.shape[1], "height": img.shape[0]}


@app.get("/api/stills/{name}")
def get_still(name: str):
    p = STILLS / Path(name).name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/jobs")
def list_jobs():
    return sorted(jobs.jobs.values(), key=lambda j: -j["created"])


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: str):
    jobs.cancel(jid)
    return jobs.jobs.get(jid)


@app.post("/api/reveal")
def reveal(body: dict = Body(...)):
    p = Path(body["path"])
    if p.exists():
        subprocess.Popen(["explorer", "/select,", str(p)])
    elif p.parent.exists():
        os.startfile(p.parent)  # type: ignore[attr-defined]
    else:
        raise HTTPException(404)
    return {"ok": True}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
