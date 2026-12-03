"use strict";
const $ = s => document.querySelector(s);
const api = async (method, url, body) => {
  const r = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};
const fmtTime = t => {
  if (t == null || !isFinite(t)) return "–";
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
};
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const wrap180 = a => ((a + 180) % 360 + 360) % 360 - 180;

const WIDTHS = { "180": [1920, 2048, 2880, 3840, 4096], "360": [2880, 3840, 4096, 5760, 7680] };
const DEFAULT_W = { "180": 2880, "360": 3840 };

const S = {
  clips: [], clip: null, info: null, settings: null, fps: 30000 / 1001,
  panoEye: 0, outMode: "frame", look: { yaw: 0, pitch: 0, fov: 100 },
  jobs: [], dirty: true, saveTimer: null,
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

function frameLoop() {
  if (!video.requestVideoFrameCallback && !video.paused && video.readyState >= 2) { pano.upload(video); out.upload(video); S.dirty = true; }
  // stop at the out point while playing
  if (S.settings && !video.paused && S.settings.end != null && video.currentTime >= S.settings.end) {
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
  $("#srModel").value = st.sr_model || "";
  $("#srStrength").value = st.sr_strength; $("#srLbl").textContent = `${Math.round(st.sr_strength * 100)}%`;
  $("#srStrength").disabled = !st.sr_model;
  $("#ipd").value = st.ipd_mm; $("#ipdLbl").textContent = `${st.ipd_mm} mm`;
  $("#flowRefine").checked = !!st.flow_refine;
  const dur = S.info ? S.info.duration : null, a = st.start || 0, b = st.end ?? dur;
  const est = estimateSpeed(st), nfr = b != null ? (b - a) * S.fps : null;
  $("#speedLbl").textContent = est.fps >= 1 ? `${est.fps.toFixed(0)} fps` :
    `${(1 / est.fps).toFixed(1)} s/frame` + (nfr ? ` · ~${fmtDuration(nfr / est.fps)} for this range` : "");
  $("#inLbl").textContent = a > 0 ? fmtTime(a) : "start";
  $("#outLbl").textContent = st.end != null ? fmtTime(st.end) : "end";
  $("#lenLbl").textContent = b != null ? fmtTime(b - a) : "–";
  updateTrack();
}

// rough throughput model (RTX 4090), from measured renders; px = output pixels per frame (both eyes)
function estimateSpeed(st) {
  const px = (st.mode === "180" ? 2 * st.eye_width * st.eye_width : st.eye_width * st.eye_width) / 29.5e6;
  if (st.stitch !== "hq") return { fps: Math.min(37, 18 / Math.max(px, 0.05)) };
  // measured at VR180 3840/eye (px = 1): ~3.7 s/frame, ~7 s/frame with Real-ESRGAN 2x
  // (includes ~0.5 s for the motion-compensated temporal filter of the 8 lens views)
  const spf = 1.7 + 1.1 * px + (st.flow_refine ? 0.9 * px : 0) + (st.sr_model ? 2.8 + 0.5 * px : 0);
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
$("#flowRefine").addEventListener("change", e => setSetting({ flow_refine: e.target.checked }));

// ------------------------------------------------------------------------------------------
// full-quality still at the playhead: A = current settings, B = basic stitch
// ------------------------------------------------------------------------------------------
const still = { t: 0, which: "a", eye: "both", imgs: {}, busy: {}, info: {} };
async function loadModels() {
  try {
    const ms = await api("GET", "/api/models");
    $("#srModel").innerHTML = `<option value="">Off</option>` + ms.map(m => `<option value="${m.id}">${m.label}</option>`).join("");
  } catch (e) { console.error(e); }
  syncInspector();
}
async function fetchStill(which) {
  if (still.imgs[which] || still.busy[which]) return;
  still.busy[which] = true; drawStill();
  const t = still.t, body = { ...S.settings, t };
  if (which === "b") body.stitch = "basic";
  try {
    const r = await api("POST", `/api/clips/${S.clip.id}/still`, body);
    const img = new Image();
    img.src = r.url;
    await img.decode();
    if (still.t !== t) return;
    still.imgs[which] = img; still.info[which] = r;
  } catch (e) { still.info[which] = { error: e.message }; }
  finally { if (still.t === t) still.busy[which] = false; }
  drawStill();
}
function drawStill() {
  const img = still.imgs[still.which], info = still.info[still.which], cv = $("#stillCanvas");
  $("#stillMsg").textContent = still.busy[still.which] ? "Rendering full-quality frame… (the first one also loads the models)"
    : info && info.error ? `Failed: ${info.error}` : "";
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
function openStill() {
  if (!S.clip || !S.settings) return;
  video.pause();
  Object.assign(still, { t: video.currentTime, imgs: {}, busy: {}, info: {}, which: "a" });
  $("#stillWhich").querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === "a"));
  $("#stillTitle").textContent = `${S.clip.name} @ ${fmtTime(still.t)}`;
  $("#stillView").classList.add("fit");
  $("#stillDlg").showModal();
  fetchStill("a");
}
$("#stillBtn").addEventListener("click", openStill);
$("#stillClose").addEventListener("click", () => $("#stillDlg").close());
$("#stillWhich").addEventListener("click", e => {
  const v = e.target.dataset.v; if (!v) return;
  $("#stillWhich").querySelectorAll("button").forEach(b => b.classList.toggle("on", b === e.target));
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
    $("#stillWhich").querySelector(`[data-v="${still.which === "a" ? "b" : "a"}"]`).click();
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
  $("#playhead").style.left = (video.currentTime / dur() * 100) + "%";
  $("#timeNow").textContent = fmtTime(video.currentTime);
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
  if (trackDrag === "seek") { video.currentTime = t; return; }
  if (trackDrag === "in") setInOut(Math.min(t, (st.end ?? dur()) - 0.1), st.end);
  else setInOut(st.start, Math.max(t, (st.start || 0) + 0.1));
  video.currentTime = t;
}
function setInOut(a, b) {
  a = clamp(a || 0, 0, dur());
  if (b != null && b >= dur() - 0.5 / S.fps) b = null;
  setSetting({ start: Math.round(a * 1000) / 1000, end: b == null ? null : Math.round(b * 1000) / 1000 });
}
$("#play").addEventListener("click", togglePlay);
function togglePlay() {
  if (!S.info) return;
  if (video.paused) {
    const b = S.settings.end ?? dur();
    if (video.currentTime >= b - 0.05 || video.currentTime < (S.settings.start || 0)) video.currentTime = S.settings.start || 0;
    video.play();
  } else video.pause();
}
$("#setIn").addEventListener("click", () => setInOut(snapFrame(video.currentTime), S.settings.end));
$("#setOut").addEventListener("click", () => setInOut(S.settings.start, snapFrame(video.currentTime)));
$("#clearIO").addEventListener("click", () => setInOut(0, null));
$("#mute").addEventListener("click", () => { video.muted = !video.muted; $("#mute").textContent = video.muted ? "🔇" : "🔊"; });

document.addEventListener("keydown", e => {
  if (e.target.closest("input, textarea, select") || !S.settings || $("#stillDlg").open) return;
  const step = e.shiftKey ? 1 : 1 / S.fps;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowRight") { video.pause(); video.currentTime = Math.min(dur(), video.currentTime + step); }
  else if (e.key === "ArrowLeft") { video.pause(); video.currentTime = Math.max(0, video.currentTime - step); }
  else if (e.key === "i" || e.key === "I") $("#setIn").click();
  else if (e.key === "o" || e.key === "O") $("#setOut").click();
  else if (e.key === "s" || e.key === "S") openStill();
  else if (e.key === "[") video.currentTime = S.settings.start || 0;
  else if (e.key === "]") video.currentTime = S.settings.end ?? dur();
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
      <div class="sub">${c.has_proxy ? `<span class="badge ok">proxy ✓</span>` : `<span class="badge">no proxy</span>`}
      ${c.calib ? "" : `<span class="badge" style="color:var(--err)">no calib</span>`}</div></div></div>`;
  }
  $("#clipList").innerHTML = html;
}
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
$("#filter").addEventListener("input", renderClipList);
$("#rescan").addEventListener("click", () => loadClips(true));
$("#clipList").addEventListener("click", e => { const el = e.target.closest(".clip"); if (el) openClip(el.dataset.id); });

async function openClip(id) {
  video.pause();
  const c = await api("GET", `/api/clips/${id}`);
  S.clip = c; S.info = c.info; S.settings = c.settings; S.fps = c.info.fps;
  S.look = { yaw: 0, pitch: 0, fov: 100 };
  $("#clipTitle").textContent = `${c.shoot} / ${c.name} · ${fmtTime(c.info.duration)}`;
  history.replaceState(null, "", "#" + id);
  renderClipList(); syncInspector();
  video.removeAttribute("src"); video.load();
  pano.hasFrame = false;
  if (c.has_proxy) loadProxy();
  else {
    showPanoMsg(`Building preview proxy…<div class="bar"><div id="proxyBar"></div></div><small id="proxyMsg"></small>`);
    try { await api("POST", `/api/clips/${id}/proxy`); } catch (e) { showPanoMsg(esc(e.message)); }
    pollJobs();
  }
}
function loadProxy() {
  showPanoMsg("");
  video.src = `/api/clips/${S.clip.id}/proxy.mp4?v=${Date.now()}`;
  video.addEventListener("loadedmetadata", () => { video.currentTime = S.settings.start || 0; }, { once: true });
}
function showPanoMsg(html) { $("#panoMsg").innerHTML = html; }

// ------------------------------------------------------------------------------------------
// rendering + jobs
// ------------------------------------------------------------------------------------------
$("#renderBtn").addEventListener("click", async () => {
  if (!S.clip) return;
  $("#renderBtn").disabled = true;
  try { await api("POST", `/api/clips/${S.clip.id}/render`, { ...S.settings }); pollJobs(); }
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
      } else if (pj.status === "error") showPanoMsg(`Proxy failed: ${esc(pj.message)}`);
      else if ($("#proxyBar")) { $("#proxyBar").style.width = (pj.progress * 100) + "%"; $("#proxyMsg").textContent = pj.message; }
    }
  }
  const active = S.jobs.some(j => j.status === "running" || j.status === "queued");
  pollTimer = setTimeout(pollJobs, active ? 1000 : 5000);
}
function renderJobs() {
  const list = S.jobs.filter(j => j.kind === "render" || j.status === "error");
  if (!list.length) { $("#jobs").innerHTML = `<div class="empty">No jobs yet</div>`; return; }
  $("#jobs").innerHTML = list.map(j => `
    <div class="job ${j.status}">
      <div class="top"><span class="title">${esc(j.output.split(/[\\/]/).pop())}</span><span class="badge">${j.status}</span></div>
      <div class="msg">${esc(j.clip)} · ${esc(j.message || "")}</div>
      <div class="bar"><div style="width:${(j.progress * 100).toFixed(1)}%"></div></div>
      <div class="acts">
        ${j.status === "running" || j.status === "queued" ? `<button class="ghost small" data-cancel="${j.id}">Cancel</button>` : ""}
        ${j.status === "done" ? `<button class="ghost small" data-reveal="${esc(j.output)}">Show in folder</button>` : ""}
      </div>
    </div>`).join("");
}
$("#jobs").addEventListener("click", async e => {
  const c = e.target.dataset.cancel, r = e.target.dataset.reveal;
  if (c) { await api("POST", `/api/jobs/${c}/cancel`); pollJobs(); }
  if (r) api("POST", "/api/reveal", { path: r }).catch(err => alert(err.message));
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
(async function init() {
  loadModels();
  await loadClips();
  pollJobs();
  const id = location.hash.slice(1);
  if (id && S.clips.some(c => c.id === id)) openClip(id);
})();
