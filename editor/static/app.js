"use strict";
const $ = s => document.querySelector(s);
const api = async (method, url, body) => {
  const r = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};
// Long work on the server (stills, calibration) runs as a task: start it, then poll its progress.
// onProgress(task) sees {progress 0..1, message}; returns the task's result, or throws its error.
const runTask = async (method, url, body, onProgress) => {
  let task = await api(method, url, body);
  while (task.status === "running") {
    if (onProgress) onProgress(task);
    await new Promise(r => setTimeout(r, 300));
    task = await api("GET", `/api/tasks/${task.id}`);
  }
  if (task.status === "done") return task.result;
  throw new Error(task.status === "cancelled" ? "cancelled" : task.message || "failed");
};
const cancelTask = id => id && api("POST", `/api/tasks/${id}/cancel`).catch(() => {});
const fmtTime = t => {
  if (t == null || !isFinite(t)) return "–";
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
};
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const wrap180 = a => ((a + 180) % 360 + 360) % 360 - 180;

const WIDTHS = { "180": [1920, 2048, 2880, 3840, 4096], "360": [2880, 3840, 4096, 5760, 7680] };
const DEFAULT_W = { "180": 4096, "360": 5760 };   // 8192x4096 SBS / 5760x5760 OU

const S = {
  clips: [], clip: null, info: null, settings: null, fps: 30000 / 1001,
  panoEye: 0, outMode: "frame", look: { yaw: 0, pitch: 0, fov: 100 },
  jobs: [], dirty: true, saveTimer: null,
  project: null,          // the open named project {id, name, clip_id, settings (as saved)}, or null
  projects: [], libTab: "clips",
};

// ------------------------------------------------------------------------------------------
// video + GL
// ------------------------------------------------------------------------------------------
const video = document.createElement("video");
video.crossOrigin = "anonymous"; video.preload = "auto"; video.muted = true; video.loop = false; video.playsInline = true;
const pano = new GLView($("#pano"), PANO_FRAG);
const out = new GLView($("#out"), OUT_FRAG);

function onFrame() {
  if (video.readyState >= 2) { pano.upload(video); out.upload(video); S.dirty = true; }
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(onFrame);
}
if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(onFrame);
video.addEventListener("seeked", () => { if (video.readyState >= 2) { pano.upload(video); out.upload(video); S.dirty = true; } });
video.addEventListener("loadeddata", () => { pano.upload(video); out.upload(video); S.dirty = true; });
video.addEventListener("play", () => $("#play").textContent = "❚❚");
video.addEventListener("pause", () => $("#play").textContent = "▶");

// Without a preview video the clip is shown frame by frame: the server stitches each requested frame
// (basic stitch, ~1 s after a jump, ~40 ms per step forward), so scrubbing, stepping and slow playback work.
const P = { frameMode: false, t: 0, playing: false, loading: false, want: null };
const curTime = () => (P.frameMode ? P.t : video.currentTime);
const isPaused = () => (P.frameMode ? !P.playing : video.paused);
function seek(t) {
  t = clamp(t, 0, Math.max(0, dur() - 1 / S.fps));
  if (P.frameMode) { P.t = t; requestFrame(); } else video.currentTime = t;
}
function pause() {
  if (P.frameMode) { P.playing = false; $("#play").textContent = "▶"; } else video.pause();
}
function play() {
  if (P.frameMode) { P.playing = true; $("#play").textContent = "❚❚"; requestFrame(); } else video.play();
}
// Frame-by-frame view: one request in flight; the newest wanted time wins. A request may first come back
// with the nearest keyframe (X-Exact: 0: the exact frame needs the decoders reopened, ~0.2-1 s), which is
// shown at once and followed by the exact frame.
async function requestFrame(exact = false) {
  if (!S.clip) return;
  if (P.loading) { P.want = P.t; return; }
  P.loading = true;
  const cid = S.clip.id, t = P.t;
  let approx = false;
  try {
    const r = await fetch(`/api/clips/${cid}/frame.jpg?t=${t.toFixed(4)}${exact ? "" : "&quick=1"}`);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    approx = r.headers.get("X-Exact") === "0";
    const bmp = await createImageBitmap(await r.blob());
    if (S.clip && S.clip.id === cid && P.frameMode) { pano.upload(bmp); out.upload(bmp); S.dirty = true; }
    bmp.close();
  } catch (e) { console.error(e); P.playing = false; $("#play").textContent = "▶"; }
  P.loading = false;
  if (!P.frameMode || !S.clip) return;
  // another clip was opened while this one loaded: its first frame was asked for meanwhile
  if (S.clip.id !== cid || (P.want != null && P.want !== t)) { P.want = null; requestFrame(); return; }
  P.want = null;
  if (approx) { requestFrame(true); return; }
  if (P.playing) {
    const b = S.settings.end ?? dur();
    if (P.t + 1 / S.fps >= b) { pause(); return; }
    P.t = Math.round((P.t + 1 / S.fps) * S.fps) / S.fps;
    requestFrame();
  }
}

function frameLoop() {
  if (!video.requestVideoFrameCallback && !video.paused && video.readyState >= 2) { pano.upload(video); out.upload(video); S.dirty = true; }
  // stop at the out point while playing
  if (S.settings && !P.frameMode && !video.paused && S.settings.end != null && video.currentTime >= S.settings.end) {
    video.pause(); video.currentTime = S.settings.end;
  }
  updatePlayhead();
  if (S.dirty) { draw(); S.dirty = false; }
  requestAnimationFrame(frameLoop);
}
requestAnimationFrame(frameLoop);
new ResizeObserver(() => { S.dirty = true; }).observe($("#workspace"));

function draw() {
  const st = S.settings || { mode: "180", yaw: 0, pitch: 0, roll: 0 };
  const is180 = st.mode === "180" ? 1 : 0;
  const M = colMajor(rotMatrix(st.yaw, st.pitch, st.roll));
  pano.fit(2);
  pano.draw({ M, fmt180: is180, eye: S.panoEye });
  let aspect;
  if (S.outMode === "look") aspect = null;
  else if (S.outMode === "sbs") aspect = is180 ? 2 : 1;
  else aspect = is180 ? 1 : 2;
  const sz = out.fit(aspect);
  const omode = { frame: 0, sbs: 1, ana: 2, look: 3 }[S.outMode];
  const Lk = colMajor(rotMatrix(S.look.yaw, S.look.pitch, 0));
  const tanHalf = Math.tan(S.look.fov * Math.PI / 360);
  out.draw({ M, fmt180: is180, omode, Lk, tanHalf, aspect: sz.w / Math.max(1, sz.h) });
}

// ------------------------------------------------------------------------------------------
// settings
// ------------------------------------------------------------------------------------------
function setSetting(patch, { save = true, sync = true } = {}) {
  if (!S.settings) return;
  Object.assign(S.settings, patch);
  if (sync) syncInspector();
  updateProjectBar();
  S.dirty = true;
  if (save) {
    clearTimeout(S.saveTimer);
    const cid = S.clip.id, body = { ...S.settings };
    S.saveTimer = setTimeout(() => api("PUT", `/api/clips/${cid}/settings`, body).catch(console.error), 300);
  }
}

function syncInspector() {
  const st = S.settings; if (!st) return;
  for (const k of ["yaw", "pitch", "roll"]) {
    const v = Math.round(st[k] * 10) / 10;
    if (document.activeElement !== $("#" + k)) $("#" + k).value = v;
    $("#" + k + "R").value = v;
  }
  document.querySelectorAll("#fmt button").forEach(b => b.classList.toggle("on", b.dataset.v === st.mode));
  $("#outLabel").textContent = st.mode === "180" ? "VR180 output" : "360 output";
  const ws = WIDTHS[st.mode];
  $("#eyeWidth").innerHTML = ws.map(w => `<option value="${w}">${w} px</option>`).join("");
  $("#eyeWidth").value = st.eye_width;
  const fw = st.mode === "180" ? 2 * st.eye_width : st.eye_width, fh = st.mode === "180" ? st.eye_width : st.eye_width;
  $("#frameLbl").textContent = `${fw} × ${fh}`;
  $("#cq").value = st.cq; $("#cqLbl").textContent = `CQ ${st.cq}`;
  $("#codec").value = st.codec === "av1" ? "av1" : "hevc";
  document.querySelectorAll("#stitchSeg button").forEach(b => b.classList.toggle("on", b.dataset.v === st.stitch));
  $("#hqOpts").classList.toggle("off", st.stitch !== "hq");
  $("#srOpts").classList.toggle("off", st.stitch !== "hq");
  $("#srModel").value = st.sr_model || "";
  $("#srStrength").value = st.sr_strength; $("#srLbl").textContent = `${Math.round(st.sr_strength * 100)}%`;
  $("#srStrength").disabled = !st.sr_model;
  const srm = (S.models || []).find(m => m.id === st.sr_model);
  $("#srHint").textContent = st.stitch !== "hq" ? "Upscaling needs the Depth + flow stitch." :
    !st.sr_model ? "Off: renders use the lenses' native detail." :
    srm && srm.video ? "Video upscaler: runs over the trimmed range before stitching (slow; cached, and resumes if paused)." :
    "Single-frame upscaler: runs on every frame as it is stitched.";
  $("#stillBtn").disabled = st.stitch !== "hq" || !st.sr_model;
  const aligned = st.mode === "180" && st.yaw % 90 === 0 && st.pitch === 0 && st.roll === 0;
  const pairActive = st.stitch === "hq" && aligned && st.native_pair;
  $("#nativePair").checked = !!st.native_pair;
  $("#nativePair").disabled = st.stitch !== "hq" || !aligned;
  $("#pairHint").textContent = st.mode !== "180" ? "Available in VR180." :
    !aligned ? "Use Snap to lens pair and Level to enable this option." :
    pairActive ? "The central 60° × 60° uses the camera’s eye spacing. IPD applies toward the edges." :
    "Depth and IPD apply across the whole view.";
  $("#ipdTitle").textContent = pairActive ? "Edge IPD" : "IPD";
  $("#ipd").value = st.ipd_mm; $("#ipdLbl").textContent = `${st.ipd_mm} mm`;
  $("#flowRefine").checked = !!st.flow_refine;
  $("#layeredDepth").checked = !!st.layered_depth;
  $("#motionStitch").checked = !!st.motion_stitch;
  const dur = S.info ? S.info.duration : null, a = st.start || 0, b = st.end ?? dur;
  const est = estimateSpeed(st), nfr = b != null ? (b - a) * S.fps : null;
  $("#speedLbl").textContent = est.fps >= 1 ? `${est.fps.toFixed(0)} fps` :
    `${(1 / est.fps).toFixed(1)} s/frame` + (nfr ? ` · ~${fmtDuration(nfr / est.fps)} for this range` : "");
  if (document.activeElement !== $("#inTime")) $("#inTime").value = a > 0 ? fmtTime(a) : "";
  if (document.activeElement !== $("#outTime")) $("#outTime").value = st.end != null ? fmtTime(st.end) : "";
  $("#lenLbl").textContent = b != null ? fmtTime(b - a) + (a > 0 || st.end != null ? ` of ${fmtTime(dur)}` : "") : "–";
  $("#calibRefine").value = st.calib_refine || "auto";
  if (S.clip) {
    const borrowed = S.clip.calib_source !== "own", refine = (st.calib_refine || "auto");
    const p = S.clip.profile;
    const source = refine === "on" || (refine === "auto" && borrowed)
      ? (S.clip.calib_refined ? "clip refined ✓" : "refines before render")
      : refine === "auto" && p ? "camera profile ✓" : borrowed ? "borrowed calibration" : "factory calibration";
    $("#calibSrc").textContent = `${S.clip.camera} · ${source}`;
    $("#profileRow").hidden = !S.clip.profile_serial;
    $("#profileSrc").textContent = p ? `Validation ${p.before_px.toFixed(2)} → ${p.after_px.toFixed(2)} px` : S.clip.profile_serial || "";
    $("#profileSrc").title = S.clip.profile_serial || "";
  }
  updateTrack();
}

// rough throughput model (RTX 4090), from measured renders; px = output pixels per frame (both eyes)
function estimateSpeed(st) {
  const px = (st.mode === "180" ? 2 * st.eye_width * st.eye_width : st.eye_width * st.eye_width) / 29.5e6;
  if (st.stitch !== "hq") return { fps: Math.min(37, 18 / Math.max(px, 0.05)) };
  // measured at VR180 (pipelined render loop): 2.3 s/frame at 2880/eye, 2.7 at 3840/eye (px = 1),
  // 5.9 with Real-ESRGAN 2x (includes the motion-compensated temporal filter of the 8 lens views)
  const m = (S.models || []).find(m => m.id === st.sr_model);
  let sr = 0;
  if (m && m.video) {
    // FlashVSR pre-pass: per lens the view uses per frame. VR180 draws on all 8 lenses, but FlashVSR+ only
    // upscales the part of each it samples (~0.75 of their area: ~6 lens units); 360 needs all 8 whole.
    // +30% for v1.1's chunk
    // warm-up (FlashVSR+ streams each lens continuously)
    const warm = m.id.startsWith("flashvsr-plus") ? 1.0 : 1.3;
    const lenses = st.mode === "180" ? (m.id.startsWith("flashvsr-plus") ? 6 : 8) : 8;
    sr = m.cost * lenses * warm + 0.3 + 0.5 * px;
  } else if (st.sr_model) sr = 2.7 + 0.5 * px;
  const spf = 1.76 + 0.4 * px + (st.flow_refine ? 0.54 * px : 0) + sr;
  return { fps: 1 / spf };
}
function fmtDuration(s) {
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}

function bindAngle(k, min, max) {
  const num = $("#" + k), rng = $("#" + k + "R");
  const set = v => { v = parseFloat(v); if (!isFinite(v)) return; setSetting({ [k]: k === "yaw" ? wrap180(v) : clamp(v, min, max) }); };
  num.addEventListener("change", () => set(num.value));
  rng.addEventListener("input", () => set(rng.value));
}
bindAngle("yaw", -180, 180); bindAngle("pitch", -90, 90); bindAngle("roll", -45, 45);

$("#fmt").addEventListener("click", e => {
  const v = e.target.dataset.v; if (!v || !S.settings) return;
  const ew = WIDTHS[v].includes(S.settings.eye_width) ? S.settings.eye_width : DEFAULT_W[v];
  setSetting({ mode: v, eye_width: ew });
});
$("#eyeWidth").addEventListener("change", e => setSetting({ eye_width: parseInt(e.target.value) }));
$("#cq").addEventListener("input", e => setSetting({ cq: parseInt(e.target.value) }));
$("#codec").addEventListener("change", e => setSetting({ codec: e.target.value, bits: 10 }));
$("#snapPair").addEventListener("click", () => S.settings && setSetting({ yaw: wrap180(Math.round(S.settings.yaw / 90) * 90) }));
$("#levelBtn").addEventListener("click", () => setSetting({ pitch: 0, roll: 0 }));
$("#stitchSeg").addEventListener("click", e => { const v = e.target.dataset.v; if (v && S.settings) setSetting({ stitch: v }); });
$("#srModel").addEventListener("change", e => setSetting({ sr_model: e.target.value || null }));
$("#srStrength").addEventListener("input", e => setSetting({ sr_strength: parseFloat(e.target.value) }));
$("#ipd").addEventListener("input", e => setSetting({ ipd_mm: parseFloat(e.target.value) }));
$("#nativePair").addEventListener("change", e => setSetting({ native_pair: e.target.checked }));
$("#flowRefine").addEventListener("change", e => setSetting({ flow_refine: e.target.checked }));
$("#layeredDepth").addEventListener("change", e => setSetting({ layered_depth: e.target.checked }));
$("#motionStitch").addEventListener("change", e => setSetting({ motion_stitch: e.target.checked }));
$("#calibRefine").addEventListener("change", e => setSetting({ calib_refine: e.target.value }));
$("#calibBtn").addEventListener("click", () => calibrate(false));
$("#profileBtn").addEventListener("click", () => calibrate(true));
async function calibrate(profile) {
  if (!S.clip) return;
  const b = $(profile ? "#profileBtn" : "#calibBtn"), cid = S.clip.id, label = b.textContent;
  $("#calibBtn").disabled = $("#profileBtn").disabled = true;
  b.textContent = "Calibrating…";
  const bar = $("#calibBar"); bar.hidden = false; bar.firstElementChild.style.width = "0%";
  try {
    const r = await runTask("POST", `/api/clips/${cid}/${profile ? "profile" : "calibrate"}`, undefined, task => {
      b.textContent = `Calibrating… ${Math.round(task.progress * 100)}%`;
      bar.firstElementChild.style.width = (task.progress * 100) + "%"; bar.title = task.message;
    });
    const st = r.stats || {};
    if (profile) {
      if (st.accepted && S.clip?.profile_serial === r.serial) {
        S.clip.profile = (await api("GET", `/api/clips/${S.clip.id}`)).profile;
        syncInspector();
      }
      alert(`Fitted ${r.serial} on ${r.clips} other clips. Median error on the validation clip went from ` +
        `${st.before_px.toFixed(2)} to ${st.after_px.toFixed(2)} px. ` +
        (st.accepted ? "Profile saved. Auto uses it for stills and exports." : "Validation failed. Existing calibration unchanged."));
      return;
    }
    if (S.clip?.id === cid) { S.clip.calib_refined = true; syncInspector(); }
    alert(`Calibration refined from ${st.matches_used} lens-overlap matches: ` +
      `median misalignment ${(st.before_median_inliers_px ?? 0).toFixed(2)} px → ${(st.after_median_px ?? 0).toFixed(2)} px.`);
    if (P.frameMode) requestFrame();
  } catch (e) { alert(e.message); }
  finally { $("#calibBtn").disabled = $("#profileBtn").disabled = false; b.textContent = label; bar.hidden = true; }
}

// ------------------------------------------------------------------------------------------
// stills at the playhead: a = current settings (full quality), n = same stitch without upscaling at native
// resolution (quick), b = basic stitch
// ------------------------------------------------------------------------------------------
const still = { t: 0, which: "a", prev: "b", eye: "both", imgs: {}, busy: {}, info: {}, prog: {}, tasks: {} };
async function loadModels() {
  try {
    const ms = await api("GET", "/api/models");
    S.models = ms;
    const grp = (video, label) => {
      const xs = ms.filter(m => !!m.video === video);
      return xs.length ? `<optgroup label="${label}">` + xs.map(m => `<option value="${m.id}">${esc(m.label)}</option>`).join("") + `</optgroup>` : "";
    };
    $("#srModel").innerHTML = `<option value="">Off</option>` + grp(true, "Video SR (uses neighbouring frames)") + grp(false, "Single-frame");
  } catch (e) { console.error(e); }
  syncInspector();
}
async function fetchStill(which) {
  if (still.imgs[which] || still.busy[which]) return;
  still.busy[which] = true; still.prog[which] = null; drawStill();
  const t = still.t, body = { ...S.settings, t };
  if (which === "b") body.stitch = "basic";
  if (which === "n") body.native = true;
  try {
    const r = await runTask("POST", `/api/clips/${S.clip.id}/still`, body, task => {
      if (still.t !== t) return;
      still.tasks[which] = task.id; still.prog[which] = task;
      if (still.which === which) drawStill();
    });
    const img = new Image();
    img.src = r.url;
    await img.decode();
    if (still.t !== t) return;
    still.imgs[which] = img; still.info[which] = r;
  } catch (e) { if (still.t === t) still.info[which] = { error: e.message }; }
  finally { if (still.t === t) { still.busy[which] = false; delete still.tasks[which]; } }
  drawStill();
}
function cancelStills() {
  for (const id of Object.values(still.tasks)) cancelTask(id);
  still.tasks = {};
}
function drawStill() {
  const img = still.imgs[still.which], info = still.info[still.which], cv = $("#stillCanvas");
  const vsr = (S.models || []).some(m => m.video && m.id === S.settings.sr_model) && still.which === "a";
  const busy = still.busy[still.which], pr = still.prog[still.which];
  const head = vsr ? "Rendering full-quality frame (FlashVSR runs over the preceding frames first, about 1–3 min)"
    : still.which === "n" ? "Stitching at native resolution" : still.which === "b" ? "Basic stitch" : "Rendering full-quality frame";
  $("#stillMsg").innerHTML = busy
    ? `<div class="still-progress"><div>${esc(head)}</div><div class="bar"><div style="width:${((pr ? pr.progress : 0) * 100).toFixed(1)}%"></div></div>` +
      `<small>${esc(pr ? pr.message : "starting")}${pr ? ` · ${Math.round(pr.progress * 100)}%` : ""}</small></div>`
    : info && info.error && info.error !== "cancelled" ? `Failed: ${esc(info.error)}` : "";
  if (!img) { cv.width = cv.height = 0; $("#stillInfo").textContent = ""; return; }
  const is180 = info.mode === "180", W = img.naturalWidth, H = img.naturalHeight;
  let sx = 0, sy = 0, sw = W, sh = H;
  if (still.eye !== "both") {
    const i = still.eye === "L" ? 0 : 1;
    if (is180) { sw = W / 2; sx = i * sw; } else { sh = H / 2; sy = i * sh; }
  }
  cv.width = sw; cv.height = sh;
  cv.getContext("2d").drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
  $("#stillInfo").textContent = `${info.width}×${info.height} · ${info.stitch} · ${info.seconds.toFixed(1)} s`;
}
function openStill(which = "a") {
  if (!S.clip || !S.settings) return;
  pause();
  cancelStills();
  Object.assign(still, { t: curTime(), imgs: {}, busy: {}, info: {}, prog: {}, tasks: {}, which, prev: "b" });
  $("#stillWhich").querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === which));
  $("#stillTitle").textContent = `${S.clip.name} @ ${fmtTime(still.t)}`;
  $("#stillView").classList.add("fit");
  $("#stillDlg").showModal();
  fetchStill(which);
}
$("#stillBtn").addEventListener("click", () => openStill("a"));
$("#stitchStillBtn").addEventListener("click", () => openStill("n"));
$("#stillClose").addEventListener("click", () => $("#stillDlg").close());
$("#stillDlg").addEventListener("close", () => { cancelStills(); still.t = -1; });   // stop work nobody will see
$("#stillWhich").addEventListener("click", e => {
  const v = e.target.dataset.v; if (!v) return;
  $("#stillWhich").querySelectorAll("button").forEach(b => b.classList.toggle("on", b === e.target));
  if (v !== still.which) still.prev = still.which;
  still.which = v; fetchStill(v); drawStill();
});
$("#stillEye").addEventListener("click", e => {
  const v = e.target.dataset.v; if (!v) return;
  $("#stillEye").querySelectorAll("button").forEach(b => b.classList.toggle("on", b === e.target));
  still.eye = v; drawStill();
});
$("#stillView").addEventListener("click", e => {
  const v = $("#stillView"), cv = $("#stillCanvas");
  if (!cv.width) return;
  if (v.classList.contains("fit")) {
    const r = cv.getBoundingClientRect(), fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
    v.classList.remove("fit");
    v.scrollLeft = fx * cv.width - v.clientWidth / 2; v.scrollTop = fy * cv.height - v.clientHeight / 2;
  } else v.classList.add("fit");
});
$("#stillDlg").addEventListener("keydown", e => {
  if (e.key === "Tab") {
    e.preventDefault();
    $("#stillWhich").querySelector(`[data-v="${still.prev}"]`).click();      // A/B: the last two viewed
  }
});

function segment(sel, cb) {
  $(sel).addEventListener("click", e => {
    const v = e.target.dataset.v; if (v == null) return;
    $(sel).querySelectorAll("button").forEach(b => b.classList.toggle("on", b === e.target));
    cb(v); S.dirty = true;
  });
}
segment("#panoEye", v => S.panoEye = parseInt(v));
segment("#outMode", v => { S.outMode = v; $("#out").style.cursor = "grab"; });

// ------------------------------------------------------------------------------------------
// aiming: click/drag on the 360 view; grab-drag on the output view
// ------------------------------------------------------------------------------------------
function panoAim(e) {
  const r = $("#pano").getBoundingClientRect();
  const u = clamp((e.clientX - r.left) / r.width, 0, 1), v = clamp((e.clientY - r.top) / r.height, 0, 1);
  setSetting({ yaw: Math.round(wrap180((u * 2 - 1) * 180) * 2) / 2, pitch: Math.round(clamp((0.5 - v) * 180, -90, 90) * 2) / 2 });
}
$("#pano").addEventListener("pointerdown", e => { if (!S.settings) return; $("#pano").setPointerCapture(e.pointerId); panoAim(e); });
$("#pano").addEventListener("pointermove", e => { if (e.buttons & 1 && S.settings) panoAim(e); });

let grab = null;
$("#out").addEventListener("pointerdown", e => {
  if (!S.settings) return;
  $("#out").setPointerCapture(e.pointerId); $("#out").style.cursor = "grabbing";
  grab = { x: e.clientX, y: e.clientY, yaw: S.settings.yaw, pitch: S.settings.pitch, ly: S.look.yaw, lp: S.look.pitch };
});
$("#out").addEventListener("pointermove", e => {
  if (!grab) return;
  const r = $("#out").getBoundingClientRect(), st = S.settings;
  const dx = e.clientX - grab.x, dy = e.clientY - grab.y;
  if (S.outMode === "look") {
    const degPerPx = S.look.fov / r.height;
    S.look.yaw = clamp(grab.ly - dx * degPerPx, -180, 180);
    S.look.pitch = clamp(grab.lp + dy * degPerPx, -89, 89);
    S.dirty = true;
    return;
  }
  let eyeW = r.width, eyeH = r.height;
  if (S.outMode === "sbs") { if (st.mode === "180") eyeW /= 2; else eyeH /= 2; }
  const spanX = st.mode === "180" ? 180 : 360;
  setSetting({
    yaw: Math.round(wrap180(grab.yaw - dx / eyeW * spanX) * 2) / 2,
    pitch: Math.round(clamp(grab.pitch + dy / eyeH * 180, -90, 90) * 2) / 2,
  });
});
const endGrab = () => { grab = null; $("#out").style.cursor = "grab"; };
$("#out").addEventListener("pointerup", endGrab);
$("#out").addEventListener("pointercancel", endGrab);
$("#out").addEventListener("wheel", e => {
  if (S.outMode !== "look") return;
  e.preventDefault();
  S.look.fov = clamp(S.look.fov * Math.exp(e.deltaY * 0.001), 30, 140); S.dirty = true;
}, { passive: false });

// ------------------------------------------------------------------------------------------
// transport + timeline
// ------------------------------------------------------------------------------------------
const dur = () => (S.info ? S.info.duration : 0);
function updatePlayhead() {
  if (!S.info) return;
  $("#playhead").style.left = (curTime() / dur() * 100) + "%";
  $("#timeNow").textContent = fmtTime(curTime());
}
function updateTrack() {
  if (!S.info || !S.settings) return;
  const a = S.settings.start || 0, b = S.settings.end ?? dur();
  $("#trackRange").style.left = (a / dur() * 100) + "%";
  $("#trackRange").style.width = ((b - a) / dur() * 100) + "%";
  $("#hIn").style.left = (a / dur() * 100) + "%";
  $("#hOut").style.left = (b / dur() * 100) + "%";
  $("#timeDur").textContent = fmtTime(dur());
}
const trackTime = e => { const r = $("#track").getBoundingClientRect(); return clamp((e.clientX - r.left) / r.width, 0, 1) * dur(); };
const snapFrame = t => Math.round(t * S.fps) / S.fps;
let trackDrag = null;
$("#track").addEventListener("pointerdown", e => {
  if (!S.info) return;
  $("#track").setPointerCapture(e.pointerId);
  trackDrag = e.target.id === "hIn" ? "in" : e.target.id === "hOut" ? "out" : "seek";
  trackMove(e);
});
$("#track").addEventListener("pointermove", e => { if (trackDrag) trackMove(e); });
$("#track").addEventListener("pointerup", () => trackDrag = null);
function trackMove(e) {
  const t = snapFrame(trackTime(e)), st = S.settings;
  if (trackDrag === "seek") { seek(t); return; }
  if (trackDrag === "in") setInOut(Math.min(t, (st.end ?? dur()) - 0.1), st.end);
  else setInOut(st.start, Math.max(t, (st.start || 0) + 0.1));
  seek(t);
}
function setInOut(a, b) {
  a = clamp(a || 0, 0, dur());
  if (b != null && b >= dur() - 0.5 / S.fps) b = null;
  setSetting({ start: Math.round(a * 1000) / 1000, end: b == null ? null : Math.round(b * 1000) / 1000 });
}
$("#play").addEventListener("click", togglePlay);
function togglePlay() {
  if (!S.info) return;
  if (isPaused()) {
    const b = S.settings.end ?? dur();
    if (curTime() >= b - 0.05 || curTime() < (S.settings.start || 0)) seek(S.settings.start || 0);
    play();
  } else pause();
}
const setInHere = () => S.settings && setInOut(Math.min(snapFrame(curTime()), (S.settings.end ?? dur()) - 0.1), S.settings.end);
const setOutHere = () => S.settings && setInOut(S.settings.start, Math.max(snapFrame(curTime()), (S.settings.start || 0) + 0.1));
$("#setIn").addEventListener("click", setInHere); $("#setIn2").addEventListener("click", e => { e.preventDefault(); setInHere(); });
$("#setOut").addEventListener("click", setOutHere); $("#setOut2").addEventListener("click", e => { e.preventDefault(); setOutHere(); });
// typed trim points: m:ss.ff, h:mm:ss or seconds; empty = clip start/end
function parseTime(v) {
  v = v.trim(); if (!v) return null;
  let t = 0; for (const p of v.split(":")) { const x = parseFloat(p); if (!isFinite(x)) return NaN; t = t * 60 + x; }
  return t;
}
$("#inTime").addEventListener("change", e => {
  const t = parseTime(e.target.value); if (Number.isNaN(t)) { syncInspector(); return; }
  setInOut(Math.min(t ?? 0, (S.settings.end ?? dur()) - 0.1), S.settings.end); seek(S.settings.start || 0);
});
$("#outTime").addEventListener("change", e => {
  const t = parseTime(e.target.value); if (Number.isNaN(t)) { syncInspector(); return; }
  setInOut(S.settings.start, t == null ? null : Math.max(t, (S.settings.start || 0) + 0.1)); seek(S.settings.end ?? dur());
});
$("#clearIO").addEventListener("click", () => setInOut(0, null));
$("#mute").addEventListener("click", () => { video.muted = !video.muted; $("#mute").textContent = video.muted ? "🔇" : "🔊"; });

document.addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && (e.key === "s" || e.key === "S")) {
    e.preventDefault();
    if (S.settings && !document.querySelector("dialog[open]")) saveProject();
    return;
  }
  if (e.target.closest("input, textarea, select") || !S.settings || $("#stillDlg").open) return;
  const step = e.shiftKey ? 1 : 1 / S.fps;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowRight") { pause(); seek(curTime() + step); }
  else if (e.key === "ArrowLeft") { pause(); seek(curTime() - step); }
  else if (e.key === "i" || e.key === "I") $("#setIn").click();
  else if (e.key === "o" || e.key === "O") $("#setOut").click();
  else if (e.key === "s" || e.key === "S") { if (e.shiftKey) openStill("n"); else if (!$("#stillBtn").disabled) openStill("a"); }
  else if (e.key === "[") seek(S.settings.start || 0);
  else if (e.key === "]") seek(S.settings.end ?? dur());
});

// ------------------------------------------------------------------------------------------
// library
// ------------------------------------------------------------------------------------------
async function loadClips(refresh = false) {
  $("#clipList").innerHTML = `<div class="empty">Scanning…</div>`;
  try { S.clips = await api("GET", "/api/clips" + (refresh ? "?refresh=1" : "")); }
  catch (e) { $("#clipList").innerHTML = `<div class="empty">${e.message}</div>`; return; }
  renderClipList();
}
function renderClipList() {
  const f = $("#filter").value.toLowerCase();
  const list = S.clips.filter(c => !f || (c.shoot + " " + c.name).toLowerCase().includes(f));
  if (!list.length) { $("#clipList").innerHTML = `<div class="empty">No Vuze clips found. Set library folders via “Folders…”.</div>`; return; }
  let html = "", shoot = null;
  for (const c of list) {
    if (c.shoot !== shoot) { shoot = c.shoot; html += `<div class="shoot">${esc(shoot)}</div>`; }
    html += `<div class="clip ${S.clip && S.clip.id === c.id ? "sel" : ""}" data-id="${c.id}">
      ${c.has_thumb ? `<img loading="lazy" src="/api/clips/${c.id}/thumb">` : `<div class="noimg"></div>`}
      <div class="meta"><div class="name">${esc(c.name)}</div>
      <div class="sub">${c.has_proxy ? `<span class="badge ok">preview ✓</span>` : ""}
      ${c.camera === "Vuze+" ? `<span class="badge">Vuze+</span>` : ""}
      ${!c.calib ? `<span class="badge" style="color:var(--err)">no calib</span>` : c.calib_source !== "own" ? `<span class="badge warn" title="This camera's calibration file was not found; another camera's is used and refined from the footage">borrowed calib</span>` : ""}</div></div></div>`;
  }
  $("#clipList").innerHTML = html;
}
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
$("#filter").addEventListener("input", () => { renderClipList(); renderProjectList(); });
$("#rescan").addEventListener("click", () => loadClips(true));
$("#clipList").addEventListener("click", e => {
  const el = e.target.closest(".clip"); if (!el || !confirmLeaveProject()) return;
  openClip(el.dataset.id);
});

// opts.project: open the clip as this named project (its saved settings replace the clip's current ones)
async function openClip(id, opts = {}) {
  pause(); P.frameMode = false;
  const c = await api("GET", `/api/clips/${id}`);
  S.clip = c; S.info = c.info; S.fps = c.info.fps;
  S.project = opts.project || null;
  S.settings = S.project ? { ...c.settings, ...S.project.settings } : c.settings;
  if (S.project) api("PUT", `/api/clips/${id}/settings`, { ...S.settings }).catch(console.error);
  S.look = { yaw: 0, pitch: 0, fov: 100 };
  $("#clipTitle").textContent = `${c.shoot} / ${c.name} · ${fmtTime(c.info.duration)}`;
  history.replaceState(null, "", S.project ? "#p=" + S.project.id : "#" + id);
  renderClipList(); renderProjectList(); syncInspector(); updateProjectBar();
  video.removeAttribute("src"); video.load();
  pano.hasFrame = false;
  showPanoMsg(""); showBanner(null);
  // tells the server to drop other clips' queued preview builds and to index this clip's keyframes
  api("POST", `/api/clips/${id}/open`).catch(() => {}).finally(() => pollJobs());
  if (c.has_proxy) { loadProxy(); return; }
  // frame by frame straight away; the preview video is built in the background when it is quick,
  // otherwise on request (with an estimate of how long it takes)
  P.frameMode = true; P.t = S.settings.start || 0; requestFrame();
  const running = (S.jobs || []).find(j => j.kind === "proxy" && j.clip_id === id && (j.status === "running" || j.status === "queued"));
  if (running || c.proxy_eta < 45) buildProxy();
  else showBanner(`Frame-by-frame view (server-stitched). <button class="ghost small" id="proxyBtn">Build preview video · ~${fmtDuration(c.proxy_eta)}</button> for smooth playback`);
}
async function buildProxy() {
  if (!S.clip) return;
  showBanner(`Building preview video… <div class="bar"><div id="proxyBar"></div></div><small id="proxyMsg"></small>`);
  try { await api("POST", `/api/clips/${S.clip.id}/proxy`); } catch (e) { showBanner(esc(e.message)); }
  pollJobs();
}
function showBanner(html) { const b = $("#panoBanner"); b.hidden = !html; b.innerHTML = html || ""; }
$("#panoBanner").addEventListener("click", e => { if (e.target.id === "proxyBtn") buildProxy(); });
function loadProxy() {
  showPanoMsg(""); showBanner(null);
  const t = P.frameMode ? P.t : (S.settings.start || 0), wasPlaying = P.frameMode && P.playing;
  P.frameMode = false; P.playing = false;
  video.src = `/api/clips/${S.clip.id}/proxy.mp4?v=${Date.now()}`;
  video.addEventListener("loadedmetadata", () => { video.currentTime = t; if (wasPlaying) video.play(); }, { once: true });
}
function showPanoMsg(html) { $("#panoMsg").innerHTML = html; }

// ------------------------------------------------------------------------------------------
// rendering + jobs
// ------------------------------------------------------------------------------------------
$("#renderBtn").addEventListener("click", async () => {
  if (!S.clip) return;
  $("#renderBtn").disabled = true;
  const body = { ...S.settings };
  if (S.project && S.project.clip_id === S.clip.id) body.project_id = S.project.id;
  try { await api("POST", `/api/clips/${S.clip.id}/render`, body); pollJobs(); }
  catch (e) { alert(e.message); }
  finally { setTimeout(() => $("#renderBtn").disabled = false, 600); }
});

let pollTimer = null;
async function pollJobs() {
  clearTimeout(pollTimer);
  try { S.jobs = await api("GET", "/api/jobs"); } catch { S.jobs = []; }
  renderJobs();
  // proxy progress for the open clip
  if (S.clip && !S.clip.has_proxy) {
    const pj = S.jobs.find(j => j.kind === "proxy" && j.clip_id === S.clip.id);
    if (pj) {
      if (pj.status === "done") {
        S.clip.has_proxy = true;
        const c = S.clips.find(c => c.id === S.clip.id); if (c) c.has_proxy = true;
        renderClipList(); loadProxy();
      } else if (pj.status === "error") showBanner(`Preview video failed: ${esc(pj.message)}`);
      else if ($("#proxyBar")) { $("#proxyBar").style.width = (pj.progress * 100) + "%"; $("#proxyMsg").textContent = pj.message; }
    }
  }
  const kfBusy = await pollKeyframes();
  const active = kfBusy || S.jobs.some(j => ["running", "queued", "pausing"].includes(j.status));
  pollTimer = setTimeout(pollJobs, active ? 1000 : 5000);
}
// how far the open clip's keyframe index has got (timeline clicks within it show a frame at once)
async function pollKeyframes() {
  const el = $("#trackKf");
  if (!S.clip || !P.frameMode) { el.hidden = true; return false; }
  const cid = S.clip.id;
  let k;
  try { k = await api("GET", `/api/clips/${cid}/keyframes`); } catch { return false; }
  if (!S.clip || S.clip.id !== cid || !k.active || k.done) { el.hidden = true; return !!(k && k.active && !k.done); }
  el.hidden = false; el.style.width = (100 * Math.min(1, k.upto / dur())) + "%";
  el.title = `Indexing keyframes for quick seeking: ${fmtTime(k.upto)} of ${fmtTime(dur())}`;
  return true;
}
function renderJobs() {
  const list = S.jobs.filter(j => j.kind === "render" || j.status === "error");
  if (!list.length) { $("#jobs").innerHTML = `<div class="empty">No jobs yet</div>`; return; }
  const btn = (act, id, label, title = "") => `<button class="ghost small" data-act="${act}" data-id="${id}" title="${title}">${label}</button>`;
  $("#jobs").innerHTML = list.map(j => {
    const file = j.output.split(/[\\/]/).pop(), live = j.status === "running" || j.status === "queued";
    return `
    <div class="job ${j.status}">
      <div class="top"><span class="title">${esc(j.project || file)}</span><span class="badge">${j.status}</span></div>
      <div class="msg">${j.project ? esc(file) + " · " : ""}${esc(j.clip)} · ${esc(j.message || "")}</div>
      <div class="bar"><div style="width:${(j.progress * 100).toFixed(1)}%"></div></div>
      <div class="acts">
        ${live && j.kind === "render" ? btn("pause", j.id, "Pause", "Stop after the current frame; the frames done so far are kept") : ""}
        ${j.status === "paused" ? btn("resume", j.id, "Resume", "Carry on from where it stopped") : ""}
        ${j.status === "error" && j.kind === "render" ? btn("resume", j.id, "Retry", "Try again from the last finished segment") : ""}
        ${live || j.status === "paused" || j.status === "pausing" ? btn("cancel", j.id, "Cancel", "Stop and delete the partial render") : ""}
        ${j.status === "done" ? `<button class="ghost small" data-reveal="${esc(j.output)}">Show in folder</button>` : ""}
        ${["done", "cancelled", "error"].includes(j.status) ? btn("dismiss", j.id, "Remove", "Remove from this list (the video file stays)") : ""}
      </div>
    </div>`;
  }).join("");
}
$("#jobs").addEventListener("click", async e => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.reveal) { api("POST", "/api/reveal", { path: b.dataset.reveal }).catch(err => alert(err.message)); return; }
  const act = b.dataset.act, id = b.dataset.id; if (!act) return;
  if (act === "cancel") {
    const j = S.jobs.find(j => j.id === id);
    if (j && (j.status === "paused" || j.progress > 0.05) && !confirm("Cancel this render and delete what it has done so far?")) return;
  }
  b.disabled = true;
  try { await api("POST", `/api/jobs/${id}/${act}`); } catch (err) { alert(err.message); }
  pollJobs();
});

// ------------------------------------------------------------------------------------------
// projects: a clip with its trim and settings, saved under a name
// ------------------------------------------------------------------------------------------
function projectDirty() {
  if (!S.project || !S.settings) return false;
  const saved = S.project.settings || {};
  return Object.keys(saved).some(k => JSON.stringify(saved[k] ?? null) !== JSON.stringify(S.settings[k] ?? null));
}
function updateProjectBar() {
  const el = $("#projName"), dirty = projectDirty();
  el.classList.toggle("none", !S.project);
  el.innerHTML = S.project ? esc(S.project.name) + (dirty ? `<span class="dirty" title="Unsaved changes">●</span>` : "") : "No project";
  $("#projSave").disabled = !S.settings || (!!S.project && !dirty);
  $("#projSaveAs").disabled = !S.settings;
  document.title = (S.project ? (dirty ? "• " : "") + S.project.name + " · " : "") + "Vuze Remaster Stitcher";
}
function confirmLeaveProject() {
  return !projectDirty() || confirm(`“${S.project.name}” has unsaved changes. Leave it without saving?`);
}
window.addEventListener("beforeunload", e => { if (projectDirty()) { e.preventDefault(); e.returnValue = ""; } });

async function loadProjects() {
  try { S.projects = await api("GET", "/api/projects"); } catch (e) { console.error(e); S.projects = []; }
  renderProjectList();
}
function renderProjectList() {
  const f = $("#filter").value.toLowerCase();
  const list = S.projects.filter(p => !f || (p.name + " " + p.clip).toLowerCase().includes(f));
  if (!list.length) {
    $("#projList").innerHTML = `<div class="empty">${S.projects.length ? "No matching projects" : "No projects yet. Open a clip, set the trim and settings, then “Save as…” in the header."}</div>`;
    return;
  }
  $("#projList").innerHTML = list.map(p => {
    const trim = (p.start || 0) > 0 || p.end != null ? `${fmtTime(p.start || 0)}–${p.end != null ? fmtTime(p.end) : "end"}` : "whole clip";
    const when = p.modified ? new Date(p.modified * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "";
    return `<div class="proj ${S.project && S.project.id === p.id ? "sel" : ""}" data-id="${p.id}" title="${esc(p.clip)}">
      ${p.has_thumb ? `<img loading="lazy" src="/api/clips/${p.clip_id}/thumb">` : `<div class="noimg"></div>`}
      <div class="meta"><div class="name">${esc(p.name)}</div>
        <div class="sub">${esc(p.clip.split(" / ").pop())} · ${trim}${p.mode ? ` · ${p.mode === "180" ? "VR180" : "360"}` : ""}${p.found ? "" : ` · <span style="color:var(--err)">clip not found</span>`}</div>
        <div class="sub">${when}</div></div>
      <div class="acts"><button class="ghost" data-pact="rename" title="Rename">✎</button><button class="ghost" data-pact="delete" title="Delete project (the clip and renders stay)">✕</button></div>
    </div>`;
  }).join("");
}
$("#projList").addEventListener("click", async e => {
  const el = e.target.closest(".proj"); if (!el) return;
  const id = el.dataset.id, act = e.target.dataset.pact, p = S.projects.find(p => p.id === id);
  if (act === "rename") {
    const name = await askName("Rename project", p.name, "Rename");
    if (!name) return;
    const r = await api("PUT", `/api/projects/${id}`, { name }).catch(err => alert(err.message));
    if (r && S.project && S.project.id === id) { S.project.name = r.name; updateProjectBar(); }
    loadProjects();
  } else if (act === "delete") {
    if (!confirm(`Delete the project “${p.name}”? The clip and any renders are not affected.`)) return;
    await api("DELETE", `/api/projects/${id}`).catch(err => alert(err.message));
    if (S.project && S.project.id === id) { S.project = null; updateProjectBar(); history.replaceState(null, "", "#" + S.clip.id); }
    loadProjects();
  } else openProject(id);
});
async function openProject(id) {
  if (S.project && S.project.id === id) return;
  if (!confirmLeaveProject()) return;
  let p;
  try { p = await api("GET", `/api/projects/${id}`); } catch (e) { alert(e.message); return; }
  if (!p.found) { alert(`The clip of “${p.name}” (${p.clip}) is not in the library. Check the library folders.`); return; }
  await openClip(p.clip_id, { project: p });
}
// the name dialog: resolves to the trimmed name, or null if cancelled
function askName(title, value, okLabel) {
  return new Promise(resolve => {
    const dlg = $("#projDlg");
    $("#projDlgTitle").textContent = title; $("#projDlgOk").textContent = okLabel;
    $("#projNameIn").value = value || "";
    dlg.returnValue = "";
    dlg.addEventListener("close", () => resolve(dlg.returnValue === "ok" ? $("#projNameIn").value.trim() || null : null), { once: true });
    dlg.showModal();
    $("#projNameIn").select();
  });
}
async function saveProject() {
  if (!S.settings) return;
  if (!S.project) return saveProjectAs();
  try {
    const r = await api("PUT", `/api/projects/${S.project.id}`, { settings: { ...S.settings } });
    S.project = { ...S.project, settings: r.settings, modified: r.modified };
  } catch (e) { alert(e.message); }
  updateProjectBar(); loadProjects();
}
async function saveProjectAs() {
  if (!S.clip || !S.settings) return;
  const name = await askName("Save project as", S.project ? S.project.name + " copy" : S.clip.name, "Save");
  if (!name) return;
  try {
    S.project = await api("POST", "/api/projects", { name, clip_id: S.clip.id, settings: { ...S.settings } });
    history.replaceState(null, "", "#p=" + S.project.id);
  } catch (e) { alert(e.message); }
  updateProjectBar(); loadProjects();
}
// Enter would submit with the form's first button (Cancel): make it mean OK
$("#projNameIn").addEventListener("keydown", e => {
  if (e.key === "Enter") { e.preventDefault(); $("#projDlg").close("ok"); }
});
$("#projSave").addEventListener("click", saveProject);
$("#projSaveAs").addEventListener("click", saveProjectAs);
$("#libTabs").addEventListener("click", e => {
  const v = e.target.dataset.v; if (!v) return;
  S.libTab = v;
  $("#libTabs").querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === v));
  $("#clipList").hidden = v !== "clips"; $("#projList").hidden = v !== "projects";
  $("#filter").placeholder = v === "clips" ? "Filter clips…" : "Filter projects…";
  if (v === "projects") loadProjects();
});

// ------------------------------------------------------------------------------------------
// folders dialog
// ------------------------------------------------------------------------------------------
$("#settingsBtn").addEventListener("click", async () => {
  const st = await api("GET", "/api/state");
  $("#rootsIn").value = st.roots.join("\n"); $("#outDirIn").value = st.output_dir;
  $("#folders").showModal();
});
$("#folders").addEventListener("close", async () => {
  if ($("#folders").returnValue !== "ok") return;
  const roots = $("#rootsIn").value.split("\n").map(s => s.trim()).filter(Boolean);
  await api("PUT", "/api/state", { roots, output_dir: $("#outDirIn").value.trim() });
  loadClips(true);
});

// ------------------------------------------------------------------------------------------
// quit
// ------------------------------------------------------------------------------------------
$("#quitBtn").addEventListener("click", async () => {
  try { S.jobs = await api("GET", "/api/jobs"); } catch { /* use what we have */ }
  const renders = S.jobs.filter(j => j.kind === "render" && ["running", "pausing", "queued"].includes(j.status)).length;
  const msg = renders
    ? `Quit VRS?\n\n${renders} render${renders > 1 ? "s are" : " is"} in progress or queued. Running renders pause after the current frame and Resume carries on where they stopped next time you start VRS.`
    : "Quit VRS?";
  if (!confirm(msg)) return;
  clearTimeout(pollTimer);
  const r = await api("POST", "/api/quit").catch(() => ({ pausing: 0 }));
  const box = document.createElement("div");
  box.className = "quit-screen";
  box.innerHTML = `<h2>Vuze Remaster Stitcher</h2><p id="quitMsg">${r.pausing ? "Pausing renders after the current frame…" : "Closing…"}</p>`;
  document.body.replaceChildren(box);
  for (;;) {                                   // wait for the server to go away
    await new Promise(res => setTimeout(res, 500));
    try { await fetch("/api/ping", { cache: "no-store" }); } catch { break; }
  }
  $("#quitMsg").textContent = "VRS has closed. You can close this tab. Start it again with run.bat.";
  window.close();                              // works only if a script opened the tab; harmless otherwise
});

// ------------------------------------------------------------------------------------------
(async function init() {
  loadModels();
  await loadClips();
  await loadProjects();
  pollJobs();
  updateProjectBar();
  const h = location.hash.slice(1);
  if (h.startsWith("p=")) openProject(h.slice(2));
  else if (h && S.clips.some(c => c.id === h)) openClip(h);
})();
