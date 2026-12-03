# Vuze Remaster

Re-stitches and remasters footage from the Vuze 3D 360 camera (8 lenses, 4 stereo pairs) into a 360 over-under or VR180 side-by-side equirect video. See [PLAN.md](PLAN.md) for the roadmap.

Requirements: Windows, an NVIDIA GPU, ffmpeg (looked up in `C:\Program Files\ffmpeg\bin`, `VUZE_FFMPEG_DIR` or `PATH`) and [uv](https://docs.astral.sh/uv/).

## Editor

```powershell
uv run python -m editor
```

The editor opens at http://127.0.0.1:8180.

- **Library** (left): Vuze clips found under the library folders (default `H:\Photos1`; change them with **Folders…**). A clip counts as Vuze footage if it has a `VUZ*.yml` calibration or the camera's `.CSV` log next to it. Opening a clip builds a 2048×2048 preview proxy once, which takes about 2 minutes for a 2-minute clip.
- **360° source** (top): the whole sphere. Click or drag to aim the VR180 window; the area outside it is dimmed. Grid lines are every 45°, and the brighter ones are the lens-pair axes, where stereo is best. In 360 mode, the red line marks the output's wrap-around seam.
- **Output** (bottom): shows the output as it will be rendered. Drag to fine-tune the aim. The views are **Frame** (left eye), **Both eyes**, **Anaglyph** (red/cyan glasses) and **Headset** (perspective look-around; drag to look, scroll to zoom).
- **Timeline**: drag the blue handles, or press **I** / **O** to set the in and out points.
  - **Space** plays and pauses.
  - **← / →** step one frame; hold Shift to step 1 s.
  - **[ ]** jump to the in / out point.
- **Render**: queues a full-quality render of the in–out range on the GPU. Output files go to `output/<shoot>/` and are named for VR players, e.g. `HET_0001_180_LR_5760x2880.mp4`. They also carry standard spherical/stereo metadata (st3d/sv3d) for YouTube and players that read it.

Settings are saved per clip in `work/editor/projects/`.

## Command line

```powershell
uv run python tools/render.py "H:\...\HET_0001\HET_0001.MP4" --mode 180 --eye-width 2880 --yaw 90 --start 10 --end 20
```
