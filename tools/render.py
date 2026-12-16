"""Command-line render of a Vuze clip.

  uv run python tools/render.py H:/.../HET_0001/HET_0001.MP4 --mode 180 --yaw 30 --start 10 --end 20
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vuze.pipeline import RenderSettings, output_name, proxy_settings, render
from vuze.profiles import adjacent
from vuze.power import keep_awake

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--calib", help="VUZ*.yml (default: next to the video)")
ap.add_argument("--out", help="output file (default: output/<name>_<format>.mp4)")
ap.add_argument("--mode", choices=["180", "360"], default="180")
ap.add_argument("--eye-width", type=int, default=4096)
ap.add_argument("--yaw", type=float, default=0); ap.add_argument("--pitch", type=float, default=0)
ap.add_argument("--roll", type=float, default=0)
ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float)
ap.add_argument("--codec", help="av1 (default where the GPU encodes it) | hevc | h264"); ap.add_argument("--bits", type=int, default=10)
ap.add_argument("--cq", type=int, default=18)
ap.add_argument("--hq", action="store_true", help="depth-based ODS stitch with optical-flow seams")
ap.add_argument("--layered-depth", action="store_true", help="test two depths at silhouettes (implies --hq)")
ap.add_argument("--motion-stitch", action="store_true", help="track depth and seams over time (implies --hq)")
ap.add_argument("--native-pair", action="store_true",
                help="use the physical stereo pair in the centre of level, 90-degree-aligned VR180 (implies --hq)")
ap.add_argument("--sr", help="upscale model for --hq, e.g. realesrgan-x2")
ap.add_argument("--sr-strength", type=float, default=0.8)
ap.add_argument("--ipd", type=float, default=64.0)
ap.add_argument("--no-flow", action="store_true")
ap.add_argument("--proxy", action="store_true", help="render the editor proxy instead")
a = ap.parse_args()
if a.codec is None:
    from vuze.video import default_codec
    a.codec = default_codec()

video = Path(a.video)
calib = a.calib or adjacent(video)
if calib is None:
    sys.exit("no calibration file found; pass --calib")
if a.proxy:
    s = proxy_settings(); s.start, s.end = a.start, a.end
else:
    s = RenderSettings(mode=a.mode, eye_width=a.eye_width, yaw=a.yaw, pitch=a.pitch, roll=a.roll,
                       start=a.start, end=a.end, codec=a.codec, bits=a.bits, cq=a.cq,
                       stitch="hq" if a.hq or a.native_pair or a.layered_depth or a.motion_stitch else "basic",
                       native_pair=a.native_pair, layered_depth=a.layered_depth, motion_stitch=a.motion_stitch,
                       sr_model=a.sr, sr_strength=a.sr_strength,
                       ipd_mm=a.ipd, flow_refine=not a.no_flow)
out = a.out or str(Path(__file__).resolve().parents[1] / "output" / output_name(video.stem, s))
with keep_awake():
    res = render(str(video), str(calib), out, s,
                 progress=lambda p, m: print(f"\r{p * 100:5.1f}% {m}", end="", flush=True))
print("\n", res["path"])
