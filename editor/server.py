"""Vuze Remaster Stitcher (VRS): local web server for the editor.

  uv run python -m editor            -> http://127.0.0.1:8180
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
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
from vuze.video import default_codec
from vuze.pipeline import (REFINED_DIR, Cancelled, Clip, FramePreview, KeyframeIndex, Paused, RenderSettings,
                           release_gpu,
                           find_clips, native_eye_width, output_name,
                           proxy_settings, render, resolve_calib, still)
from vuze import flashvsr, profiles
from vuze.power import keep_awake
from vuze.sr import available_models

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "editor"
PROXIES = WORK / "proxies"
PROJECTS = WORK / "projects"            # per clip: the editor's current settings (saved as you edit)
SAVED = WORK / "saved_projects"         # named projects: a clip + its settings, trim included
STILLS = WORK / "stills"
PARTS = WORK / "render_parts"           # finished segments of paused / interrupted renders, per job
STATE_FILE = WORK / "state.json"
LIBRARY_CACHE = WORK / "library.json"
JOBS_FILE = WORK / "jobs.json"
for d in (PROXIES, PROJECTS, SAVED, STILLS, PARTS):
    d.mkdir(parents=True, exist_ok=True)

DEFAULT_STATE = {"roots": [r"H:\Photos1" if Path(r"H:\Photos1").is_dir() else str(Path.home() / "Videos")],
                 "output_dir": str(ROOT / "output"), "proxy_fps": 55.0}
SETTING_KEYS = {f.name for f in fields(RenderSettings)}
LIBRARY_VERSION = 2          # bump when clip discovery changes, to rescan instead of using the cache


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
        save_json(LIBRARY_CACHE, {"version": LIBRARY_VERSION, "roots": roots, "clips": [asdict(c) for c in found.values()]})

    def load_cached(self, roots: list[str]) -> bool:
        cache = load_json(LIBRARY_CACHE, None)
        if not cache or cache.get("roots") != roots or cache.get("version") != LIBRARY_VERSION:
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


def preview_calib(c: Clip) -> str:
    """Previews never wait for a self-calibration, but use one once it exists."""
    refined = REFINED_DIR / f"{c.id}.json"
    return str(refined) if (c.calib_source != "own" and refined.exists()) else c.calib


SETTINGS_VERSION = 4         # 2: FlashVSR became the default upscaler; 3: FlashVSR+ did; 4: AV1 at 8192x4096
DEFAULT_EYE_WIDTH = {"180": 4096, "360": 5760}   # 8192x4096 SBS / 5760x5760 OU: about the most Quest 3 decodes


def default_sr_model() -> str | None:
    fv = flashvsr.default()
    if fv:
        return fv
    sr = available_models()
    return sr[0]["id"] if sr else None


def default_settings() -> dict:
    s = asdict(RenderSettings())
    s["eye_width"] = DEFAULT_EYE_WIDTH[s["mode"]]
    s["codec"] = default_codec()
    s["stitch"] = "hq"
    s["native_pair"] = True
    s["sr_model"] = default_sr_model()
    return s


def clip_settings(cid: str) -> dict:
    s = default_settings()
    saved = load_json(PROJECTS / f"{cid}.json", {})
    v = saved.get("settings_version", 1)
    if v < 2 or (v < 3 and saved.get("sr_model") == "flashvsr-x2"):   # saved under an older default: take the new one
        saved.pop("sr_model", None)
    if v < 4:                     # left at the old defaults (HEVC, 2880 / 3840 per eye): take the new ones
        if saved.get("codec") == "hevc":
            saved.pop("codec")
        if saved.get("eye_width") == {"180": 2880, "360": 3840}.get(saved.get("mode", "180")):
            saved.pop("eye_width")
    s.update({k: v for k, v in saved.items() if k in SETTING_KEYS})
    if "native_pair" not in saved and s["ipd_mm"] != RenderSettings.ipd_mm:
        s["native_pair"] = False  # respect a previously customised full-view IPD
    if "eye_width" not in saved:
        s["eye_width"] = DEFAULT_EYE_WIDTH.get(s["mode"], s["eye_width"])
    return s


# ----------------------------------------------------------------------------------------------
# jobs (one GPU worker)
# ----------------------------------------------------------------------------------------------
class Jobs:
    """Renders run one at a time; previews have their own worker so they never wait behind a long render
    (the GPU is shared per frame through pipeline.GPU_LOCK).

    Renders can be paused and resumed: the frames done so far are kept as segments (PARTS / job id). The
    render list is saved to disk, so after the app is closed mid-render the job is still there, paused,
    and resumes where it stopped."""

    ACTIVE = ("queued", "running", "pausing")

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.cancels: dict[str, threading.Event] = {}
        self.pauses: dict[str, threading.Event] = {}
        self.lock = threading.RLock()
        self.closing = False                  # set by Quit: start nothing new
        self.queues = {"render": queue.Queue(), "proxy": queue.Queue()}
        self._load()
        for q in self.queues.values():
            threading.Thread(target=self._worker, args=(q,), daemon=True).start()

    # ---- persistence (render jobs only; previews are rebuilt on demand) ----
    def _load(self):
        for j in load_json(JOBS_FILE, []):
            if j.get("kind") != "render":
                continue
            if j["status"] in self.ACTIVE:
                segs = load_json(PARTS / j["id"] / "segments.json", [])
                done = sum(g.get("frames", 0) for g in segs) if isinstance(segs, list) else 0
                j.update(status="paused", message="interrupted (the app was closed)"
                         + (f" · {done} frames kept" if done else "") + " · Resume carries on")
            self.jobs[j["id"]] = j

    def save(self):
        with self.lock:
            keep = sorted((j for j in self.jobs.values() if j["kind"] == "render"), key=lambda j: j["created"])[-100:]
            try:
                save_json(JOBS_FILE, keep)
            except OSError:
                traceback.print_exc()

    def _set(self, job: dict, **kw):
        job.update(**kw)
        self.save()

    # ---- control ----
    def submit(self, kind: str, clip: Clip, settings: RenderSettings, out: Path, project: dict | None = None) -> dict:
        with self.lock:
            for j in self.jobs.values():
                if j["status"] in self.ACTIVE + ("paused",) and j["output"] == str(out):
                    return j
            jid = uuid.uuid4().hex[:8]
            job = {"id": jid, "kind": kind, "clip_id": clip.id, "clip": f"{clip.shoot} / {clip.name}",
                   "project": (project or {}).get("name"), "project_id": (project or {}).get("id"),
                   "status": "queued", "progress": 0.0, "message": "queued", "output": str(out),
                   "settings": asdict(settings), "created": time.time()}
            self.jobs[jid] = job
        self._enqueue(job)
        return job

    def _enqueue(self, job: dict):
        self.cancels[job["id"]] = threading.Event()
        self.pauses[job["id"]] = threading.Event()
        if job["kind"] == "render":
            self.save()
        self.queues["proxy" if job["kind"] == "proxy" else "render"].put(job["id"])

    def drop_proxies(self, keep_clip: str):
        """Abandon preview-video builds for other clips: they were queued as the user browsed, and would
        otherwise run one after another ahead of (and alongside) the clip being looked at now."""
        for jid, j in list(self.jobs.items()):
            if j["kind"] == "proxy" and j["clip_id"] != keep_clip and j["status"] in ("queued", "running"):
                self.cancel(jid)

    def cancel(self, jid: str):
        j = self.jobs.get(jid)
        if j is None:
            return
        if jid in self.cancels:
            self.cancels[jid].set()
        if j["status"] in ("queued", "paused", "error"):
            self._set(j, status="cancelled", message="cancelled")
            shutil.rmtree(PARTS / jid, ignore_errors=True)

    def pause(self, jid: str):
        j = self.jobs.get(jid)
        if j is None or j["kind"] != "render":
            return
        if j["status"] == "queued":
            self._set(j, status="paused", message="paused before it started")
        elif j["status"] == "running":
            self.pauses[jid].set()
            j.update(status="pausing", message="pausing after the current frame…")

    def resume(self, jid: str):
        j = self.jobs.get(jid)
        if j is None or j["kind"] != "render" or j["status"] not in ("paused", "error"):
            return
        j.update(status="queued", message="queued (resumes where it stopped)")
        self._enqueue(j)

    def dismiss(self, jid: str):
        j = self.jobs.get(jid)
        if j is not None and j["status"] in ("done", "cancelled", "error"):
            self.jobs.pop(jid, None)
            shutil.rmtree(PARTS / jid, ignore_errors=True)
            self.save()

    def close(self, timeout: float = 90.0):
        """For Quit: start nothing new, pause running renders after their current frame (so the frames done
        are kept and Resume carries on next time), drop preview builds, and wait for them to stop."""
        self.closing = True
        for jid, j in list(self.jobs.items()):
            if j["status"] == "running":
                if j["kind"] == "render":
                    self.pause(jid)
                else:
                    self.cancels[jid].set()
        end = time.time() + timeout
        while time.time() < end and any(j["status"] in ("running", "pausing") for j in self.jobs.values()):
            time.sleep(0.25)
        self.save()

    def _worker(self, q: queue.Queue):
        while True:
            jid = q.get()
            job = self.jobs.get(jid)
            if job is None or job["status"] != "queued" or self.closing:
                continue                          # cancelled or paused while it waited, or the app is quitting
            try:
                ensure_library()
                clip = lib.get(job["clip_id"])
            except HTTPException:
                self._set(job, status="error", message="the clip is no longer in the library")
                continue
            settings = RenderSettings(**{k: v for k, v in job["settings"].items() if k in SETTING_KEYS})
            out = Path(job["output"])
            job.update(status="running", message="starting", started=time.time())

            def prog(p, m, job=job):
                if job["status"] == "pausing":
                    job.update(progress=p)
                else:
                    job.update(progress=p, message=m)
            with keep_awake():
                try:
                    if job["kind"] == "proxy":
                        calib = preview_calib(clip)
                        r = render(clip.video, calib, out, settings, progress=prog, cancel=self.cancels[jid])
                    else:
                        # Keep the same lens corrections across pause/resume, even after a profile rebuild.
                        calib = job.get("render_calib")
                        if not calib:
                            mode = settings.calib_refine
                            # A partial render from before camera profiles used the factory
                            # file for Auto with an owned rig. Finish it the same way.
                            if mode == "auto" and clip.calib_source == "own" and (PARTS / jid / "segments.json").exists():
                                mode = "off"
                            calib = resolve_calib(clip, mode, progress=prog)
                            self._set(job, render_calib=calib)
                        r = render(clip.video, calib, out, settings, progress=prog, cancel=self.cancels[jid],
                                   pause=self.pauses[jid], parts_dir=PARTS / jid)
                    job.update(status="done", progress=1.0)
                    if job["kind"] == "proxy" and r["seconds"] > 5:
                        st = state()
                        st["proxy_fps"] = round(0.5 * st.get("proxy_fps", r["frames"] / r["seconds"])
                                                + 0.5 * r["frames"] / r["seconds"], 1)
                        save_json(STATE_FILE, st)
                except Paused as e:
                    job.update(status="paused", progress=min(job["progress"], 0.999),
                               message=f"paused at frame {e.done} of {e.total}")
                except Cancelled:
                    job.update(status="cancelled", message="cancelled")
                    shutil.rmtree(PARTS / jid, ignore_errors=True)
                except Exception as e:  # noqa: BLE001 - report any failure to the UI
                    traceback.print_exc()
                    job.update(status="error", message=str(e)[-600:])
                finally:
                    release_gpu()                 # a paused (or finished) render leaves the GPU free
            job["finished"] = time.time()
            if job["kind"] == "render":
                self.save()


class Tasks:
    """Interactive work the editor waits on (stills, calibration): runs at once on its own thread, reports
    progress, can be cancelled; the editor polls /api/tasks/{id}."""

    def __init__(self):
        self.tasks: dict[str, dict] = {}
        self.cancels: dict[str, threading.Event] = {}

    def start(self, kind: str, fn, lock: threading.Lock | None = None) -> dict:
        tid = uuid.uuid4().hex[:8]
        task = {"id": tid, "kind": kind, "status": "running", "progress": 0.0, "message": "starting",
                "result": None, "created": time.time()}
        cancel = self.cancels[tid] = threading.Event()
        self.tasks[tid] = task

        def prog(p, m):                 # never raises: work checks `cancel` itself where it is safe to stop
            task.update(progress=float(p), message=m)

        def run():
            with keep_awake():
                run_task()

        def run_task():
            try:
                if lock is not None and not lock.acquire(blocking=False):
                    task["message"] = "waiting for the previous still to finish"
                    while not lock.acquire(timeout=0.25):
                        if cancel.is_set():
                            raise Cancelled()
                try:
                    task.update(result=fn(prog, cancel), status="done", progress=1.0, message="done")
                finally:
                    if lock is not None:
                        lock.release()
            except (Cancelled, InterruptedError):
                task.update(status="cancelled", message="cancelled")
            except Exception as e:  # noqa: BLE001 - report any failure to the UI
                traceback.print_exc()
                task.update(status="error", message=str(e)[-600:])
        threading.Thread(target=run, daemon=True).start()
        for old in sorted(self.tasks.values(), key=lambda x: x["created"])[:-50]:
            if old["status"] != "running":
                self.tasks.pop(old["id"], None)
                self.cancels.pop(old["id"], None)
        return task

    def cancel(self, tid: str):
        if tid in self.cancels:
            self.cancels[tid].set()

    def close(self, timeout: float = 15.0):
        for tid, t in list(self.tasks.items()):
            if t["status"] == "running":
                self.cancel(tid)
        end = time.time() + timeout
        while time.time() < end and any(t["status"] == "running" for t in self.tasks.values()):
            time.sleep(0.25)


# ----------------------------------------------------------------------------------------------
# app
# ----------------------------------------------------------------------------------------------
app = FastAPI(title="Vuze Remaster Stitcher")
lib = Library()
jobs = Jobs()
tasks = Tasks()
SERVER = None                           # the uvicorn.Server, set by editor/__main__.py so Quit can stop it
_quitting = threading.Event()
_HEAVY_STILL = threading.Lock()        # depth / FlashVSR stills one at a time (a FlashVSR still needs ~20 GB)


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


def ensure_library(refresh: bool = False):
    roots = state()["roots"]
    if refresh or not (lib.scanned or lib.load_cached(roots)):
        lib.scan(roots)


@app.get("/api/clips")
def list_clips(refresh: bool = False):
    ensure_library(refresh)
    return [{**asdict(c), "has_proxy": proxy_path(c.id).exists(), "has_thumb": thumb_path(c) is not None}
            for c in lib.clips.values()]


@app.get("/api/clips/{cid}")
def get_clip(cid: str):
    c = lib.get(cid)
    info = lib.clip_info(cid)
    nframes = info.get("frames") or info["duration"] * info["fps"]
    return {**asdict(c), "info": info, "settings": clip_settings(cid),
            "has_proxy": proxy_path(cid).exists(),
            "proxy_eta": nframes / max(1.0, float(state().get("proxy_fps", 55.0))),
            "profile_serial": profiles.serial(c),
            "profile": (profiles.lookup(c) or {}).get("stats"),
            "calib_refined": (REFINED_DIR / f"{cid}.json").exists()}


@app.put("/api/clips/{cid}/settings")
def put_settings(cid: str, body: dict = Body(...)):
    lib.get(cid)
    s = clip_settings(cid)
    s.update({k: v for k, v in body.items() if k in SETTING_KEYS})
    save_json(PROJECTS / f"{cid}.json", {**s, "settings_version": SETTINGS_VERSION})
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


frame_preview = FramePreview()
keyframes: dict[str, KeyframeIndex] = {}           # clip id -> index, the few most recently opened clips
_kf_lock = threading.Lock()


@app.post("/api/clips/{cid}/open")
def open_clip(cid: str):
    """The editor switched to this clip: drop other clips' queued preview builds and, if it has no preview
    video, index its keyframes so timeline clicks can show something at once."""
    c = lib.get(cid)
    jobs.drop_proxies(cid)
    if c.calib is None or proxy_path(cid).exists():
        return {"ok": True}
    calib = preview_calib(c)
    with _kf_lock:
        for k in [k for k, v in keyframes.items() if k != cid and not v.done]:
            keyframes[k].stop()                   # don't let an old clip's index compete for the disk
        cur = keyframes.get(cid)
        if cur is None or cur.calib != calib or (cur.done and cur.error):
            if cur:
                cur.stop()
            keyframes[cid] = KeyframeIndex(c.video, calib)
        else:
            keyframes[cid] = keyframes.pop(cid)   # most recent last
        while len(keyframes) > 4:
            keyframes.pop(next(iter(keyframes))).stop()
    return {"ok": True}


@app.get("/api/clips/{cid}/frame.jpg")
def get_frame(cid: str, t: float = 0.0, quick: bool = False):
    """One basic-stitched 360 over-under frame (left eye on top) for viewing clips without a preview video.
    quick: if the exact frame would take a while (a seek reopens the decoders), answer at once with the
    nearest keyframe instead, marked X-Exact: 0, so the editor shows it and then asks for the exact one."""
    import cv2
    from fastapi.responses import Response
    c = lib.get(cid)
    if c.calib is None:
        raise HTTPException(400, "no calibration file for this clip")
    if quick and not frame_preview.cheap(c.video, t):
        kf = keyframes.get(cid)
        hit = kf.nearest(t) if kf and kf.calib == preview_calib(c) else None
        if hit:
            jpg, kt = hit
            exact = abs(kt - t) < 0.5 / max(1.0, float(lib_fps(c)))
            return Response(jpg, media_type="image/jpeg",
                            headers={"Cache-Control": "no-store", "X-Exact": "1" if exact else "0"})
    try:
        f = frame_preview.frame(c.video, preview_calib(c), t)
    except ValueError as e:
        raise HTTPException(416, str(e))
    img = (f.clamp(0, 1).permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()[..., ::-1]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Exact": "1"})


def lib_fps(c: Clip) -> float:
    return video_info(c.video)["fps"]


@app.post("/api/clips/{cid}/calibrate")
def calibrate(cid: str):
    """Self-calibrate now (also happens automatically before rendering when needed). Returns a task."""
    c = lib.get(cid)

    def work(prog, cancel):
        def cal_prog(f, m):
            if cancel.is_set():
                raise Cancelled()
            prog(f, m)
        out = resolve_calib(c, "on", progress=cal_prog)
        return {"path": out, "stats": load_json(Path(out), {}).get("stats")}
    return tasks.start("calibrate", work)


@app.post("/api/clips/{cid}/profile")
def build_profile(cid: str):
    c = lib.get(cid)
    candidates = list(lib.clips.values())

    def work(prog, cancel):
        def report(f, m):
            if cancel.is_set():
                raise Cancelled()
            prog(f, m)
        data = profiles.build(c, candidates, report)
        return {"serial": data["serial"], "stats": data["stats"], "clips": len(data["training"])}
    return tasks.start("profile", work)


@app.get("/api/tasks/{tid}")
def get_task(tid: str):
    if tid not in tasks.tasks:
        raise HTTPException(404, "unknown task")
    return tasks.tasks[tid]


@app.post("/api/tasks/{tid}/cancel")
def cancel_task(tid: str):
    tasks.cancel(tid)
    return {"ok": True}


@app.get("/api/clips/{cid}/keyframes")
def keyframe_progress(cid: str):
    """How far the keyframe index of this clip has got (the editor shades the timeline with it)."""
    kf = keyframes.get(cid)
    if kf is None:
        return {"active": False}
    return {"active": True, "done": kf.done, "upto": kf.times[-1] if kf.times else 0.0, "count": len(kf.times)}


@app.post("/api/clips/{cid}/render")
def make_render(cid: str, body: dict = Body(...)):
    """body: settings (override the clip's), and project_id: the render is then named after the project."""
    c = lib.get(cid)
    if c.calib is None:
        raise HTTPException(400, "no calibration file for this clip")
    s = RenderSettings(**{k: v for k, v in clip_settings(cid).items() if k in SETTING_KEYS})
    for k, v in body.items():
        if k in SETTING_KEYS:
            setattr(s, k, v)
    out_dir = Path(state()["output_dir"])
    project = load_project(body["project_id"]) if body.get("project_id") else None
    if project is not None and project["clip_id"] != cid:
        project = None
    if project is not None:
        name = output_name(safe_name(project["name"]), s)
    else:
        name = output_name(c.name, s)
        if s.start > 0 or s.end is not None:
            name = name.replace(".mp4", f"_{s.start:.1f}-{(s.end if s.end is not None else 0):.1f}s.mp4")
    return jobs.submit("render", c, s, out_dir / c.shoot / name, project=project)


# ----------------------------------------------------------------------------------------------
# named projects: a clip with its settings (trim, direction, stitching, upscaling, encoding)
# ----------------------------------------------------------------------------------------------
def safe_name(name: str) -> str:
    """A project name as a file name (Windows-safe)."""
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return n[:120] or "project"


def project_path(pid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{8,32}", pid):
        raise HTTPException(404, "unknown project")
    return SAVED / f"{pid}.json"


def load_project(pid: str) -> dict:
    p = load_json(project_path(pid), None)
    if p is None:
        raise HTTPException(404, "unknown project")
    return p


def project_summary(p: dict) -> dict:
    c = lib.clips.get(p["clip_id"])
    st = p.get("settings", {})
    return {k: p.get(k) for k in ("id", "name", "clip_id", "created", "modified")} | {
        "clip": f"{c.shoot} / {c.name}" if c else p.get("clip_label", "?"),
        "found": c is not None, "has_thumb": bool(c and thumb_path(c)),
        "start": st.get("start", 0.0), "end": st.get("end"), "mode": st.get("mode"),
        "sr_model": st.get("sr_model"), "stitch": st.get("stitch")}


def _clean_settings(body: dict) -> dict:
    return {k: v for k, v in (body or {}).items() if k in SETTING_KEYS}


@app.get("/api/projects")
def list_projects():
    ensure_library()
    ps = [load_json(f, None) for f in SAVED.glob("*.json")]
    return sorted((project_summary(p) for p in ps if p), key=lambda p: -(p.get("modified") or 0))


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    ensure_library()
    p = load_project(pid)
    # Give legacy projects a stable value independent of the clip's last working settings.
    st = p["settings"]
    st.setdefault("native_pair", st.get("ipd_mm", RenderSettings.ipd_mm) == RenderSettings.ipd_mm)
    st.setdefault("layered_depth", False)
    st.setdefault("motion_stitch", False)
    return p | project_summary(p)


@app.post("/api/projects")
def create_project(body: dict = Body(...)):
    """body: name, clip_id, settings. Returns the new project."""
    c = lib.get(body["clip_id"])
    name = str(body.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "the project needs a name")
    now = time.time()
    p = {"id": uuid.uuid4().hex[:12], "name": name[:200], "clip_id": c.id, "clip_video": c.video,
         "clip_label": f"{c.shoot} / {c.name}", "settings": _clean_settings(body.get("settings")),
         "created": now, "modified": now}
    save_json(project_path(p["id"]), p)
    return p | project_summary(p)


@app.put("/api/projects/{pid}")
def update_project(pid: str, body: dict = Body(...)):
    """body: name and/or settings (replaced as a whole)."""
    p = load_project(pid)
    if "name" in body:
        name = str(body["name"] or "").strip()
        if not name:
            raise HTTPException(400, "the project needs a name")
        p["name"] = name[:200]
    if "settings" in body:
        p["settings"] = _clean_settings(body["settings"])
    p["modified"] = time.time()
    save_json(project_path(pid), p)
    return p | project_summary(p)


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    project_path(pid).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/models")
def list_models():
    """Video SR (FlashVSR, default) first, then single-image models."""
    return flashvsr.available() + [{**m, "video": False} for m in available_models()]


@app.post("/api/clips/{cid}/still")
def make_still(cid: str, body: dict = Body(...)):
    """Full-quality single frame at body["t"] with the clip's settings (overridable), as SBS/OU JPEG.
    body["native"]: the same stitch without upscaling, at the lenses' native resolution (seconds, not minutes).
    Returns a task; its result has the image's url."""
    c = lib.get(cid)
    if c.calib is None:
        raise HTTPException(400, "no calibration file for this clip")
    s = RenderSettings(**{k: v for k, v in clip_settings(cid).items() if k in SETTING_KEYS})
    for k, v in body.items():
        if k in SETTING_KEYS:
            setattr(s, k, v)
    t = float(body.get("t", 0.0))

    def work(prog, cancel):
        import cv2
        import torch
        t0 = time.time()
        calibrated = []

        def cal_prog(f, m):
            if cancel.is_set():
                raise Cancelled()               # in-process, safe to stop between steps
            calibrated.append(1)
            prog(0.4 * f, m)
        calib = resolve_calib(c, s.calib_refine, progress=cal_prog)
        if body.get("native"):
            s.sr_model, s.eye_width = None, native_eye_width(calib, s.mode)
        lo = 0.4 if calibrated else 0.0
        L, R = still(c.video, calib, t, s, progress=lambda f, m: prog(lo + (1 - lo) * f, m), cancel=cancel)
        secs = time.time() - t0
        prog(0.98, "saving")
        frame = torch.cat([L, R], dim=2 if s.mode == "180" else 1)
        img = (frame.clamp(0, 1).permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()[..., ::-1]
        tag = f"{s.stitch}{'_' + Path(s.sr_model).stem if (s.sr_model and s.stitch == 'hq') else ''}"
        if s.stitch == "hq" and s.native_pair and s.mode == "180" and s.yaw % 90 == s.pitch == s.roll == 0:
            tag += "_pair"
        if s.stitch == "hq" and s.layered_depth:
            tag += "_layers"
        name = f"{cid}_{t:.3f}_{s.mode}_{s.yaw:.1f}_{s.pitch:.1f}_{s.roll:.1f}_{s.eye_width}_{tag}.jpg"
        cv2.imwrite(str(STILLS / name), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        olds = sorted(STILLS.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        for p in olds[:-40]:
            p.unlink(missing_ok=True)
        return {"url": f"/api/stills/{name}", "seconds": secs, "stitch": tag, "mode": s.mode,
                "width": img.shape[1], "height": img.shape[0]}
    # the basic stitch is light and quick; depth and FlashVSR stills queue behind each other
    return tasks.start("still", work, lock=None if s.stitch == "basic" else _HEAVY_STILL)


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


@app.post("/api/jobs/{jid}/pause")
def pause_job(jid: str):
    jobs.pause(jid)
    return jobs.jobs.get(jid)


@app.post("/api/jobs/{jid}/resume")
def resume_job(jid: str):
    jobs.resume(jid)
    return jobs.jobs.get(jid)


@app.post("/api/jobs/{jid}/dismiss")
def dismiss_job(jid: str):
    jobs.dismiss(jid)
    return {"ok": True}


@app.post("/api/quit")
def quit_app():
    """Close VRS: running renders pause (they resume where they stopped next time), then the server exits."""
    if not _quitting.is_set():
        _quitting.set()
        pausing = sum(j["status"] == "running" and j["kind"] == "render" for j in jobs.jobs.values())

        def stop():
            tasks.close()
            jobs.close()
            if SERVER is not None:
                SERVER.should_exit = True
            else:                       # started some other way (e.g. the uvicorn command): Ctrl+C ourselves
                signal.raise_signal(signal.SIGINT)
        threading.Thread(target=stop, daemon=True).start()
        return {"ok": True, "pausing": pausing}
    return {"ok": True, "pausing": 0}


@app.get("/api/ping")
def ping():
    return {"ok": True}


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


@app.middleware("http")
async def revalidate_static(request, call_next):
    """The page's own files: browsers must check for a newer version each time (cheap: 304 when unchanged),
    or after an update they can mix an old index.html with a new app.js."""
    resp = await call_next(request)
    if not request.url.path.startswith("/api/"):
        resp.headers.setdefault("Cache-Control", "no-cache")
    return resp


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
