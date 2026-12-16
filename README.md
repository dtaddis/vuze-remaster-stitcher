# Vuze Remaster Stitcher (VRS)

Re-stitches and remasters footage from the Vuze and Vuze+ 3D 360 cameras (8 lenses, 4 stereo pairs) into a 360 over-under or VR180 side-by-side equirect video, with a depth-based stereo stitch and optional open-source video super-resolution (FlashVSR+, FlashVSR, Real-ESRGAN). It runs locally, in the browser, on an NVIDIA GPU. See [PLAN.md](PLAN.md) for the roadmap.

![The London Eye from the South Bank: a VR180 side-by-side frame stitched by VRS from a Vuze clip](docs/images/london-eye-vr180.jpg)

![Big Ben from across the Thames: a VR180 side-by-side frame stitched by VRS](docs/images/big-ben-vr180.jpg)

*Frames from a 2017 Vuze walk along the South Bank, re-stitched with the depth-based stitch (left eye on the left, right eye on the right).*

Requirements: Windows, an NVIDIA GPU (24 GB for the FlashVSR+ upscaler), ffmpeg with NVENC (looked up in `C:\Program Files\ffmpeg\bin`, `VUZE_FFMPEG_DIR` or `PATH`; e.g. a full build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/)) and [uv](https://docs.astral.sh/uv/) (the installer offers to install it).

## Install and run

Double-click **install.bat**, or in PowerShell:

```powershell
.\install.ps1 -FlashVSRPlus
```

It checks the GPU and ffmpeg, then creates the Python environment (~4.5 GB) and fetches Real-ESRGAN 2x. `-FlashVSRPlus` also installs the FlashVSR+ upscaler into `..\flashvsr-plus`: its code, its own environment and ~7 GB of weights. Leave it out for a quicker install and add it later. `-SwinIR` adds the SwinIR model. Re-running the installer keeps whatever is already in place.

Then double-click **run.bat**, or:

```powershell
uv run python -m editor
```

The editor opens at http://127.0.0.1:8180.

## Editor

![The VRS editor with the London Eye project open](docs/images/editor.jpg)

- **Library** (left) has two tabs:
  - **Clips**: Vuze and Vuze+ clips found under the library folders (default `H:\Photos1`; change them with **Folders…**). A clip counts as Vuze footage if it has a calibration file (`VUZ*.yml` / `VZP*.yml`) or the camera's `.CSV` log next to it.
  - **Projects**: your saved projects (see below), newest first, with the clip, the trim range and the date. Hover one to rename (✎) or delete (✕) it; deleting a project leaves the clip and its renders alone.
  - The filter box filters whichever list is showing.
  - **Calibration:** a clip uses its camera's own calibration file, from its folder or (matched by the serial number in the CSV) from anywhere in the library. If that camera's file can't be found, another camera of the same model stands in (or the bundled nominal one, `vuze/calib/`), marked **borrowed calib**, and before rendering it is refined from the clip itself (see below).
  - **Preview:** a clip opens straight away frame by frame: the server stitches each frame you seek to. In the background it also indexes the clip's keyframes (every 0.5 s; ~10 s for a 2-minute clip), so a click or drag on the timeline shows the nearest one at once and the exact frame follows ~0.5 s later (~40 ms per step forward, so ← / → and slow playback work). For smooth playback, build a 2048×2048 preview video; the button shows an estimate (about 1/3 of the clip's length; short clips build automatically). Previews run in their own queue, so they don't wait behind renders, and opening another clip abandons the previous clips' unfinished previews.
- **Projects**: a project is a clip plus everything you set for it: the trim points, the direction, the stitching, upscaling and encoding settings. **Save as…** in the header names and saves one; **Save** (**Ctrl+S**) updates it. The header shows the open project, with a dot when it has unsaved changes; the app asks before you leave a project with unsaved changes. Renders of a project are named after it (e.g. `Big Ben walk_180_LR_8192x4096.mp4`). The address bar links to the open project (`#p=…`), so a reload reopens it. Projects are stored in `work/editor/saved_projects/`.
- **360° source** (top): the whole sphere. Click or drag to aim the VR180 window; the area outside it is dimmed. Grid lines are every 45°, and the brighter ones are the lens-pair axes, where stereo is best. In 360 mode, the red line marks the output's wrap-around seam.
- **Output** (bottom): shows the output as it will be rendered. Drag to fine-tune the aim. The views are **Frame** (left eye), **Both eyes**, **Anaglyph** (red/cyan glasses) and **Headset** (perspective look-around; drag to look, scroll to zoom).
- The inspector (right), top to bottom:
  - **Output**: VR180 side-by-side or 360 over-under.
  - **Direction**: yaw, pitch and roll of the view.
  - **Trim**: drag the blue handles on the timeline, press **I** / **O** at the playhead, or type start / end times (`1:10.5` or seconds). Renders cover only the trimmed range.
    - **Space** plays and pauses.
    - **← / →** step one frame; hold Shift to step 1 s.
    - **[ ]** jump to the in / out point.
  - **Stitching**:
    - **Depth + flow** (default) estimates depth every frame and renders true omni-directional stereo, so the VR180 window can point anywhere. It also aligns lens seams with optical flow. **IPD** sets the stereo strength. **Basic (fast)** is the old real-time blend.
    - **Use real stereo pair at centre** preserves one physical lens per eye in level VR180 views aimed at 0°, ±90° or 180°. Use **Snap to lens pair** and **Level** to align the view. The editor enables this by default, except for older settings with a customised IPD. Turn it off to use the selected IPD everywhere.
      - Within ±30° in both yaw and elevation, colour and any upscaled detail come straight from the calibrated lens for that eye. This protects nearby silhouettes from depth errors. The camera sets the eye spacing here. From 30° to 52° the viewpoint moves smoothly to the usual depth-based stereo, where **Edge IPD** applies. The outer view still needs the full depth estimate. Objects crossing that transition can still distort.
      - Applies to HQ stills and exports. The fast timeline preview stays on the basic stitch. Tilted, off-axis and 360° outputs automatically use full depth in HQ mode.
    - **Layered depth** (experimental, off by default, `--layered-depth` for stills and renders) keeps separate foreground and background estimates where nearby stereo matches support both. In a depth transition it tests both against the original hit in the lens images, limits the correction, and reduces the influence of a lens that disagrees with two others. It leaves the direct stereo centre alone. Compare both eyes on a stitched still before a long render. Small structures, flat colours and three overlapping depths remain difficult.
    - **Stabilise depth and seams (video)** (`--motion-stitch`, off by default) tracks movement between frames to steady depth. With **Optical-flow seam alignment** it also tracks the visible lenses and steadies the seam separately for each eye. It rejects history when the motion, colour or current geometry disagrees. It works with either depth mode, adds optical-flow passes and has no effect on isolated stills. Compare a short moving section before using it on a full shoot.
    - **Calib.** *Auto* uses a validated camera profile when available, otherwise the camera's factory file. Borrowed calibrations still get refined per clip. Choose **Refine from footage** to use a per-clip fit or **Factory file only** to compare against the original. **Calibrate now** caches a per-clip fit in `work/calib/`.
    - **Build camera profile** fits 2–4 other recordings from the same camera, preferring different shoots. Pick a detailed, well-lit clip for the independent validation. Saving requires a median epipolar error below 1 px, at least 5% improvement, no loss of subpixel matches and checks on all eight lenses. A failed fit leaves the previous profile intact. Profiles live locally in `work/calib/profiles/` and match both the serial and factory optics. Each clip keeps its own image masks. Auto uses them for stills and exports, including the command-line tools unless you pass `--calib`. Timeline proxies are unchanged.
    - **Stitched frame at playhead** (**Shift+S**) renders the current frame with these settings, without upscaling, at the lenses' native resolution (~1700 px per eye for VR180): seconds rather than minutes.
  - **Upscaling** (depth + flow stitch only) super-resolves the lens views 2× before stitching. **Detail** sets how much of the added detail is kept.
    - **FlashVSR+ turbo** (default when installed; otherwise FlashVSR v1.1): a video super-resolution model (one-step diffusion) that uses the neighbouring frames, so it recovers real detail (hair, fabric, text) that single-frame models can't, and is more stable over time. It runs as a pre-pass over the trimmed range, cached in `work/sr_cache/` (an interrupted or paused render resumes it), so renders are slower. FlashVSR+ upscales only the part of each lens the view can draw on (worked out from the lens geometry for any scene depth: a VR180 view uses all 8 lenses but only ~75% of their area) in one worker process for both video streams. A 1-second VR180 clip at 8192×4096 takes ~230 s of pre-pass (model loading included) plus 3.5 s/frame of stitching: ~11 s/frame in all (v1.1 is slower). FlashVSR+ gives the most natural faces and textures; the v1.1 **4×→2×** option gives the most (sometimes invented) detail at ~4× the cost.
    - **Real-ESRGAN 2×**: single-frame, fast.
    - **Upscaled frame at playhead** (**S**) renders the current frame with upscaling. With FlashVSR it runs over the 16 preceding frames (~2.5 min at 4096 per eye).
    - The still window switches between the upscaled, stitched and basic frames; **Tab** flips between the last two viewed for A/B comparison; click to toggle between fit and 100%. Stills and **Calibrate now** show a progress bar; closing the still window cancels a still that is still rendering.
  - **Encoding**: size per eye, quality and codec, with an estimate of the render time.
    - **Defaults:** AV1 10-bit at 8192×4096 for VR180 (4096 per eye) and 5760×5760 for 360. That is about the most a Quest 3 decodes (Meta's limit for VR180 is 8192×4096 at 60 fps), and Quest 3 and later decode AV1 in hardware. Choose **HEVC** for older headsets (Quest 2 and Quest Pro have no AV1 hardware decoding) and players. AV1 encoding needs an RTX 40-series GPU or later; on older cards the default falls back to HEVC. On Windows, playing AV1 needs Microsoft's free AV1 Video Extension.
  - **Render** queues a full-quality render of the in–out range on the GPU. Output files go to `output/<shoot>/` and are named for VR players, e.g. `HET_0001_180_LR_8192x4096.mp4` (or after the project). They also carry standard spherical/stereo metadata (st3d/sv3d) for YouTube and players that read it.
- **Jobs** (under Render): queued, running and finished renders with their progress.
  - **Pause** stops a render after the current frame and keeps what it has done; **Resume** carries on from there (it re-stitches a few frames before the pause point so the temporal filters start warm, and the upscaling pre-pass picks up from its cache). Each run is encoded as a segment in `work/editor/render_parts/`; when the last one finishes they are joined without re-encoding and the audio is added.
  - The job list is saved in `work/editor/jobs.json`. Renders that were running or queued when the app closed come back paused, ready to resume.
  - **Retry** resumes a render that failed; **Cancel** stops one and deletes its partial output; **Remove** clears a finished one from the list.

The working settings of each clip (whether or not it is in a project) are saved as you change them, in `work/editor/projects/`.

## Command line

```powershell
uv run python tools/render.py "H:\...\HET_0001\HET_0001.MP4" --mode 180 --yaw 90 --start 10 --end 20
uv run python tools/render.py "H:\...\HET_0001\HET_0001.MP4" --mode 180 --eye-width 3840 --yaw 127 --hq --sr realesrgan-x2
```

The defaults are VR180, 4096 per eye and AV1 (`--codec hevc` for HEVC). `--hq` selects the depth + flow stitch (`--no-flow`, `--ipd 64`). `--sr` names a model from `work/models/sr/` (`realesrgan-x2`, or the file name of any spandrel-compatible model), and `--sr-strength` scales its detail.

Add `--native-pair` to `tools/render.py` (implies `--hq`) or `tools/still.py` for the direct centre. For example, use `--mode 180 --yaw -90 --pitch 0 --native-pair`. Without this flag the command line keeps the previous viewpoint model.

Speed on an RTX 4090, VR180 at 3840 per eye: about 2.7 s/frame for `--hq` and 5.9 s/frame with `--sr realesrgan-x2`. The basic stitch runs at about 5 fps at 8192×4096. The HQ stitch overlaps the next frame's depth with this frame's eye rendering on a second thread (15–20% faster, same output). That holds two frames in GPU memory, so it is off for FlashVSR renders above ~24 MP (e.g. 8192×4096), where it would run out of VRAM and be 2.3× slower, and it switches off mid-render if memory runs short. `VUZE_PIPELINE=1` / `0` forces it on / off.

FlashVSR runs in a separate Python environment that has it installed (by default the ComfyUI one of an `ai-remaster-pipeline` folder beside this project, with the `ComfyUI-FlashVSR_Ultra_Fast` node and `models/FlashVSR-v1.1`): set `VUZE_FLASHVSR_PYTHON` and `VUZE_FLASHVSR_COMFY` to point elsewhere.

FlashVSR+ (OpenImagingLab/FlashVSR_Plus, Apache-2.0) runs from its own checkout, by default `flashvsr-plus` beside this project (`VUZE_FLASHVSR_PLUS_REPO`), with a `.venv` there (`VUZE_FLASHVSR_PLUS_PYTHON`) and the turbo weights from `ruchangyao/FlashVSR_plus` in `ckpts/turbo/` plus `ckpts/TCDecoder.ckpt`. `install.ps1 -FlashVSRPlus` sets it up. By hand on Windows: Python 3.12 venv, `torch==2.11.0` (cu128), `triton-windows>=3.7,<3.8`, `einops imageio imageio-ffmpeg numpy opencv-python-headless Pillow safetensors tqdm`, then `uv pip install --no-deps -e operators/flashvsr_attn -e .` (`--no-deps` because the attention package asks for `triton`, which has no Windows wheel; `triton-windows` provides it).

Tuning knobs for experiments (environment variables):
- `VUZE_QK`: how strongly lens-edge quality beats ray proximity (default 3).
- `VUZE_THETA`: the lens fade range in degrees (default `60,90`).
- `VUZE_LOWFREQ=0`: turns off the two-band colour blend.
- `VUZE_OCCLUSION=1`: turns on the experimental occlusion test.
- `VUZE_MCF`: strength of the motion-compensated temporal filter (default 0.6; 0 turns it off).
- `VUZE_CONSENSUS`: disagreement threshold for the seam switch (default 0.12; 0 turns it off).
- `VUZE_VRAM_FRACTION`: GPU memory cap (default 0.7).
- `VUZE_FVSR_RESIDENT=0`: makes the FlashVSR+ worker move its model off the GPU while decoding (~18% slower). By default it keeps it there when nvidia-smi shows room for the measured peak plus `VUZE_FVSR_MARGIN_GB` (default 0.5), and the render picks FlashVSR+'s tile size so that it fits (3.6 MP tiles when the GPU is otherwise free, else 2.5 MP: about as fast); running out of VRAM on Windows spills into system memory, which is much slower.

Debug tools:
- `tools/seam_map.py`: shows where lenses are blended.
- `tools/cam_debug.py`: per-lens contributions to a crop.
- `tools/warp_error.py`: temporal stability for moving-camera footage.
- `tools/flicker.py`: temporal stability for tripod footage.

Run `uv run python -m unittest discover -s tests -v` to check projection, ray precision, seam blending and detail alignment. The tests use synthetic textures and the bundled camera profiles, so they need no clips or downloaded model weights.
