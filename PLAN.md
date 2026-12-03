# Vuze 3D 360 remaster: plan

## What the footage is (verified on HET_0001)

| Item | Detail |
|---|---|
| Container | 2 × H.264 High, 3200×2176, 29.97 fps, ~60 Mbps each, 8-bit 4:2:0, plus 2 AAC tracks (Vuze+: same streams, 2 PCM tracks) |
| Tiles | Each stream holds 2×2 tiles of 1600×1088. Each tile is stored rotated; turning it 90° CCW gives the upright 1088×1600 image the calibration uses |
| Tile → camera | stream 0: top row = cams 7 (L col) / 6 (R col), bottom = 5 / 4. stream 1: top = 3 / 2, bottom = 1 / 0. Found with `tools/probe_layout.py` |
| Calibration `VUZ*.yml` | Per-camera Kannala–Brandt fisheye with f ≈ 545 px/rad and an image circle of about 190° (Vuze+ `VZP*.yml`: same format and tile layout, different lenses: f ≈ 524 px/rad, image circle radius ~815 px vs ~745, so the circle fills the tile height). `R` maps camera to world (x right, y down, z forward). Lens centres sit on a 65 mm-radius square, ~60 mm apart within each pair |
| Pairs | (0,1) faces 0°, (2,3) faces −90°, (4,5) faces 180°, (6,7) faces +90°. **Odd cameras = left eye** (checked by measured parallax and by text not being mirrored) |
| `HET_*.CSV` | Per frame: per-sensor AWB gains, ISO and shutter, plus IMU data (accelerometer, gyro, magnetometer) |

**Native resolution:** 545 px/rad works out to about **3.4K across 360° per eye**, so the old 4K exports were already slightly upsampled. With 2× super-resolution we can justify about **6.8K per eye** (an "8K" over-under 360), or about 6K × 6K per eye for VR180.

## Can we beat Mistika? Yes, by fixing the real Vuze problem

Mistika VR hides seams with optical flow between neighbouring cameras. But the Vuze's deeper flaw is that its 4 stereo pairs are 90° apart. Facing a pair's axis, stereo is correct. Around ±45°, each eye blends cameras ~90 mm apart, so the stereo baseline rotates the wrong way. Parallax there is inconsistent and can even reverse. The baseline stitch in this repo shows exactly this: parallax looks right on each pair's axis and comes out reversed between pairs.

Our approach is **depth-based omnidirectional stereo (ODS) synthesis**:

1. **Metric depth per pair.** Rectify each pair and run a modern learned stereo network (FoundationStereo / RAFT-Stereo class). The baseline is known, so the depth comes out in real units.
2. **Cross-pair depth.** Adjacent pairs overlap by about 90° (for example cam 1 and cam 2), so triangulate there too. Fuse everything into a 360° depth panorama per frame. Use a video-depth model as a prior for temporal stability, scaled to match the metric stereo depth.
3. **ODS rendering.** For every output pixel and eye, cast the ray from the correct point on the IPD circle and intersect it with the depth panorama. Reproject into the best 2–3 source cameras and blend by visibility and viewing angle. This gives correct stereo in every direction, adjustable IPD, careful near-field handling and a smooth fade to mono at the poles.
4. **Residual seam flow.** After the geometric warp, apply small Mistika-style flow corrections only where they're still needed.
5. **Calibration refinement (done, `vuze/selfcal.py`).** SIFT matches between overlapping lenses on 8 frames; per-lens rotation, principal point and focal length solved jointly from the epipolar constraint (depth-free, the lens positions are fixed by the body), robust loss, coarse-to-fine gates, priors scaled with the match count (a shared focal change of a stereo pair is otherwise nearly unobservable). Recovers a perturbed calibration (5–36 px off) to within 3–11 px of the refined factory one; factory files themselves improve from ~1.3 to ~0.25 px median misalignment. Used automatically when a clip's own calibration is missing.
6. **Colour.** Undo per-sensor AWB drift using the CSV gains, add a vignetting model, match gain across overlaps, and match colour between the left and right eyes.
7. **IMU.** Level the horizon and optionally add rotational stabilisation. This only rotates the output rays, so it costs no extra resampling.

## Upscaling: before or after stitching? **Before, plus a stereo-consistency pass**

**Why before stitching:**

- Stitching resamples and blends. Super-resolution models work best on native, un-resampled pixels, where H.264 block artifacts and sensor noise look the way the models were trained to expect. After stitching, those artifacts are warped differently in every region, the poles are smeared and seams are blended.
- Depth and flow estimation get cleaner, sharper input.
- There's only one resample (upscaled source → output) instead of two.
- It's about 3× cheaper. Before stitching it's 8 × 1600×1088 ≈ 14 MP per frame; after, it would be 2 × 6.8K×3.4K ≈ 46 MP.

**Keeping the stereo consistent.** If each eye is upscaled independently, especially with generative models, the two eyes get different invented detail. That causes shimmer and binocular rivalry. The fix has three parts:

1. **Temporal (video) super-resolution** per view, so each view stays stable over time. Candidates are open BasicVSR++/RealBasicVSR-class models. No proprietary tools (e.g. Topaz): everything runs on open models.
2. **Stereo detail harmonisation.**
   - Split each upscaled view into a *base* layer (what plain bicubic upscaling would give) and a *detail* layer (upscaled minus base).
   - Warp each eye's detail into the other eye using disparity.
   - Where the left-right check passes, use one shared detail layer. Where there's occlusion, each eye keeps its own detail.
   - The result: invented texture is identical in both eyes and sits at the correct depth.

   The same transfer also covers the overlaps between adjacent pairs, because ODS rendering samples several cameras per pixel.
3. **Alternative to evaluate:** stereo super-resolution networks with cross-view attention, such as NAFSSR. They're consistent by design, but the gains are modest.

## Pipeline order

decode (to float) → deblock/denoise + temporal 2× SR per view → stereo detail harmonisation → colour correction → depth (estimated at native resolution, then upsampled) → ODS render to **360 over-under** or **VR180 side-by-side** → encode (HEVC 10-bit NVENC, or a ProRes intermediate) + spatial-media metadata + audio

## Milestones

- **M0 (done):** decode, tile layout, calibration loader, fisheye model and a baseline per-eye stitch. 360 over-under and VR180 side-by-side from a single frame (`tools/stitch_frame.py`).
- **M1 (done):** video pipeline. NVDEC decode → PyTorch `grid_sample` stitch → 10-bit HEVC/AV1 via NVENC, with audio and st3d/sv3d metadata. Runs at about 20 fps for 7680×3840.
- **M1.5 (done, brought forward):** web editor (`uv run python -m editor`). Library scan, a 360 proxy, aiming the VR180 direction (yaw/pitch/roll) by click or drag, in/out trim, a stereo/anaglyph/headset preview and a render queue.
- **M2 (colour done):** photometric matching fitted from the footage itself: shared lens vignetting plus a per-camera RGB gain *and tone-curve exponent*, solved from stereo correspondences and refreshed every 15 frames. A gain alone, fitted on midtones, tinted near-white sky because the cameras' in-camera tone curves differ.
  - On top of that, a two-band blend: low frequencies cross between lenses over ~6°, so residual colour differences (flare, local vignetting error) fade out instead of forming edges.
  - Clipped highlights are down-weighted in favour of lenses that are not clipped there, and kept neutral.
  - Still to do: horizon levelling from the IMU.
- **M3 (done):** depth + ODS stitcher (`vuze/hq.py`).
  - Per frame: RAFT disparity on 8 virtual stereo pairs (4 real ~60 mm pairs plus 4 ~41 mm pairs across neighbouring lenses), a left-right consistency check, then fusion into a 360 range panorama.
  - The range panorama is guided-filtered against a colour render so depth edges follow object edges, then smoothed over time where the scene is still.
  - Rendering: true omni-directional stereo, so every output column has correct parallax for its own direction rather than only on the 4 lens axes. Camera blending favours the lens closest to each eye ray. Optical-flow alignment of the two contributing lenses removes residual seam ghosting in the ±60° latitude band.
  - Result on HET_0001: correct disparity sign in every 22.5° sector, vertical disparity p90 down from 3.6 px to 1.35 px, and no ghosting of nearby people.
  - Camera choice: each lens's weight is proximity × quality³, where quality falls off towards the fisheye edge. Lenses seeing a point from their extreme edge no longer win on proximity alone. Those edges see things right next to the rig (tent straps, the operator) that the depth map can't know about.
  - Directions only the outermost sensor pixels see (the zenith, where the 1600×1088 tile crops the image circle) are filled smoothly instead of showing purple fringes. The nadir under the rig is filled the same way.
  - The 2017 calibration file format (no `CamCenter`, Kannala–Brandt vector) is supported.
  - Lens seams with moving people: where two lenses are blended and optical flow can't align them (a disocclusion at a silhouette), the transition narrows to a short switch instead of a 50/50 average, so there's no see-through ghost.
  - The two-band colour blend estimates each lens's colour *offset* only from the smooth part of its difference to the composite, so near objects in a neighbouring lens can't bleed in as a glow.
  - GPU memory: SR runs one lens tile at a time (peak 17 → 8 GB), and the process caps its allocator at 70% of VRAM (an out-of-memory frame is retried after flushing the cache) (`VUZE_VRAM_FRACTION`). Near the VRAM limit, Windows silently spills into system memory and a render slows 10-100×; this showed up with ComfyUI sharing the card.
  - Known limits: a blown sky stays slightly brighter where one lens is clipped and its neighbour isn't. The experimental occlusion z-buffer (`VUZE_OCCLUSION=1`) is still worse than no occlusion test.
- **M4 (done, open models):** Real-ESRGAN 2× (any spandrel-supported model dropped into `work/models/sr/`) runs on the 8 native views.
  - It is applied as a *detail layer* (SR − bicubic), so colour and geometry come only from the original pixels.
  - Both eyes take their detail from the lens nearest the *centre* ray through each 3D point, so invented texture is identical in L and R and sits at the correct depth (no stereo rivalry).
  - Motion-compensated temporal filtering (`vuze/temporal.py`): each lens view is aligned to the previous frame with RAFT and blended recursively wherever the alignment holds (residual-gated, so there are no trails). This averages sensor noise and compression flicker over ~4 frames before depth and SR. The same flow carries the SR detail layer, which stops GAN shimmer on moving people and with a hand-held or walking camera, where "smooth only where nothing moves" never applied. Flow-warped temporal error (`tools/warp_error.py`) improved 8% on a walking clip.
  - Model choice: Real-ESRGAN x2plus beats SwinIR-M x2 GAN here (similar detail; SwinIR smears faces and is 7× slower). Transformer models are run in overlapping patches.
  - **Video SR (FlashVSR v1.1, now the default):** clearly more real detail than Real-ESRGAN on the lens views (hair, fabric, readable text). It is a streaming video model, so it runs as a pre-pass (`vuze/flashvsr.py`, `vuze/fvsr_worker.py` in the FlashVSR Python environment) over the render range: only the lens tiles the view uses, in 77-frame chunks with 24 frames of warm-up history, cached as HEVC 4:4:4 per (tile, chunk) so it resumes. The stitcher uses (SR − bicubic), high-passed, as the same centre-ray shared detail layer, carried by the motion-compensated recursion (raw FlashVSR output varies more frame to frame than Real-ESRGAN: flow-warped error 19 vs 11 on a crop). ~1.2 s per lens per frame at 2× (tiled DiT 384 px; untiled spills VRAM).
  - **FlashVSR+ turbo (default since 2026-12-03):** OpenImagingLab/FlashVSR_Plus, own venv (torch 2.11 cu128, triton-windows 3.7, its Triton block-sparse attention). Untiled whole lenses (3200×2176 out) peak at 20 GiB and spill out of VRAM next to a desktop (12 s/frame), so the worker splits each lens into the fewest 128-multiple tiles of ≤3.7 MP (two 1664×2176 halves, 128 px linear-blended overlap, no visible seam): 0.83 s per lens-frame vs 1.2 s for v1.1 tiled. Input is padded to 4k+1 frames. Output aligns with the source to <0.5 px (phase correlation), like v1.1. Visually: more natural faces and textures, fewer invented artefacts than v1.1; v1.1 stays selectable.
- **M4.5 (done):** Vuze+ support (same layout, verified with `tools/probe_layout.py`), calibration self-refinement, frame-by-frame viewing without a preview, 2× faster previews (NVDEC decodes at half size), typed trim points.
- **M4.6 (done): speed, same output.**
  - FlashVSR+ pre-pass: each half-lens part runs as ONE continuous stream over the whole range (FlashVSR_Plus's `TemporalVideoStream` input and segment writer), cut into 77-frame cache files as it goes, so the 24 re-run warm-up frames per chunk are gone (bit-identical model output to one-shot inference; only a resumed part re-runs warm-up). The DiT stays on the GPU during segment decodes when VRAM allows (FlashVSR_Plus moves it to the CPU and back every segment: -20%); the worker checks device-wide free VRAM with nvidia-smi (torch's `mem_get_info` doesn't see other processes on Windows) against the measured peak (19.8 GiB reserved per 2176x1664 part, +1 GiB for its NVDEC/NVENC sessions, +0.5 GiB `VUZE_FVSR_MARGIN_GB`) and otherwise offloads, since spilling costs 2-10x (`VUZE_FVSR_RESIDENT=0` forces offloading). To leave it the room, RAFT drops its correlation pyramid after each call (it sat on the module, ~0.5 GB, and fragmented the cache: the render process now holds 1.9 GB during the pre-pass instead of 4.3), and the worker's input prep bicubic-upscales only each part's region (+4 source px, bit-identical) 8 frames at a time. Encoding runs on its own thread; the decoder crops the lens in NVDEC. Parts are blended by the reader. 0.83 -> 0.70 s per lens-frame, more on long clips.
  - RAFT (70% of stitching time): torchvision converted the fp16 correlation pyramid to fp32 on every lookup (4 levels x 12 iterations) and copied the lookup offsets from pageable CPU memory each time, which waits for the GPU queue to drain, so RAFT could never run ahead of the GPU. Both fixed in `depth.raft()` (bit-identical to stock torchvision). Depth pairs of one size, and all motion-filter tiles, go through RAFT in shared batches within a 2.6 GB correlation budget (differences at float-noise level: 0.004-0.01 px mean on confident depth).
  - ODS render: 1024-row strips instead of 512, per-camera checks batched into one GPU sync per strip, lens-share counting on the GPU (and independent of the strip size).
  - Two-stage frame pipeline in `render()`: the next frame's temporal filter + depth run while a second thread renders this frame's eyes on its own CUDA stream (`HQStitcher.prepare`/`finish`; RAFT is per thread). Same output; `VUZE_PIPELINE=0` turns it off.
  - HQ stitching (no SR) 3.34 -> 2.29 s/frame at 2880 per eye; with FlashVSR+ 4.3 -> 2.9 s/frame, and a 1.5 s VR180 clip end to end 501 -> 433 s. Not taken: torch.compile of the FlashVSR+ DiT (3%), its parallel tiny decoder (spills VRAM), channels-last/cudnn.benchmark for RAFT (no gain).
- **Editor responsiveness (done):** opening a clip drops other clips' queued/running preview builds (they used to run one after another, ahead of the clip being viewed). A per-clip keyframe index (`KeyframeIndex`: one ffmpeg pass per stream decoding only keyframes, basic-stitched at 1024 px, JPEG in memory) answers timeline jumps in ~10 ms; the exact frame follows (~0.4-0.5 s: reopening the decoders and the MP4 dominates; an in-process demuxer such as PyAV could cut that). Fixed: 2018-19 Vuze Studio calibration files (CamCenter but no VERSION; Camber shoots) had their lens polynomial read shifted by one, so those clips stitched as garbage.
- **Stills and progress (done):** *Stitched still* (Shift+S): the clip's stitch without upscaling at the lenses' native resolution (focal length x 180/360 degrees: 1712 px per eye for Vuze VR180), ~4 s warm vs 1-3 min with FlashVSR. Stills and calibration run as server tasks (`/api/tasks/{id}`) with stage + percentage, shown as progress bars; closing the still window cancels (FlashVSR's worker is killed); depth/FlashVSR stills run one at a time. The keyframe index shades the timeline as it fills. The FlashVSR worker now exits when the app that started it does (it used to keep the GPU busy after the editor closed). Static files are served no-cache so an update can't mix old and new page files.
- **M5:** further editor features: keyframed direction over time, before/after comparison, batch rendering.
