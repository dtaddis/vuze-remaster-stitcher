"""High-quality stitcher: per-frame depth (8 virtual stereo pairs, RAFT) -> edge-refined 360 range
panorama with temporal smoothing -> photometric matching -> optional SR detail layers with temporal
smoothing -> depth-based ODS rendering for both eyes."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import depth, stability
from .color import Photometric
from .gpu import DEV, View
from .ods import OdsRenderer
from .rig import Rig
from .sr import TemporalEMA, get_upscaler, upscale_stream_detail
from .temporal import MotionCompensatedFilter


@dataclass
class HQOptions:
    ipd_mm: float = 64.0
    depth_width: int = 2048          # range panorama width
    depth_px_per_deg: float = 6.0    # rectified stereo resolution
    raft_iters: int = 12
    depth_temporal: float = 0.85     # motion-gated smoothing of depth on static parts of the scene (0 = off)
    sr_model: str | None = None      # e.g. "realesrgan-x2"
    sr_strength: float = 0.8
    sr_temporal: float = 0.6
    temporal_denoise: float = 0.6    # motion-compensated recursive filtering of the lens views (0 = off)
    photometric_every: int = 15      # refit colour every N frames (EMA)
    flow_refine: bool = True         # optical-flow alignment of blended cameras after the depth warp
    occlusion: bool = False          # experimental: drop cameras whose view of a point is blocked by a nearer surface
    native_pair: bool = False        # aligned VR180 only: keep the real stereo pair in the centre
    layered_depth: bool = True       # internal switch for comparisons with single-surface rendering
    motion_stitch: bool = False      # carry depth and lens decisions along checked motion


class HQStitcher:
    def __init__(self, rig: Rig, width: int, height: int, view: View, lon_range, opts: HQOptions = HQOptions()):
        self.rig, self.opts = rig, opts
        self.pairs = depth.build_pairs(rig, opts.depth_px_per_deg)
        self.ods = OdsRenderer(rig, width, height, view, lon_range=lon_range, ipd_mm=opts.ipd_mm,
                               occlusion=opts.occlusion, native_pair=opts.native_pair)
        self.centre = OdsRenderer(rig, opts.depth_width, opts.depth_width // 2, ipd_mm=0.0)
        self.pm = Photometric(len(rig.cams))
        self.depth_ema = TemporalEMA(alpha=opts.depth_temporal, down=2) if opts.depth_temporal > 0 else None
        # motion detection for the depth smoothing needs a view that does NOT depend on the estimated depth
        # (otherwise depth jitter looks like motion and switches the smoothing off): fixed-distance render
        self.motion_view = OdsRenderer(rig, opts.depth_width // 2, opts.depth_width // 4, ipd_mm=0.0)
        self.motion_range = torch.full((opts.depth_width // 4, opts.depth_width // 2), 3000.0, device=DEV)
        from .flashvsr import is_flashvsr
        # single-image upscalers run per frame here; video SR (FlashVSR) is computed by a pre-pass and
        # attached by the caller as sr_source (FlashVSRSource)
        self.up = get_upscaler(opts.sr_model) if opts.sr_model and not is_flashvsr(opts.sr_model) else None
        self.sr_source = None
        self._raw = None
        self.detail_ema = [TemporalEMA(alpha=opts.sr_temporal, down=8) for _ in range(2)] if opts.sr_temporal > 0 else None
        self.mcf = MotionCompensatedFilter(alpha=opts.temporal_denoise, detail_alpha=max(opts.sr_temporal, 0.0))             if opts.temporal_denoise > 0 else None
        self.n = 0
        self.oom = 0                     # out-of-memory retries (render() stops pipelining frames after one)
        self.last_range = None
        self.geometry_history = None  # prepare thread only
        self.seam_history = {}        # finish thread only, keyed by eye

    def reset(self):
        """Forget temporal state (for an unrelated frame, e.g. an editor still at another time)."""
        self.n = 0
        self.pm = Photometric(len(self.rig.cams))
        for e in [self.depth_ema] + (self.detail_ema or []):
            if e is not None:
                e.prev = e.prev_guide = None
        self.ods.used = set()
        self.geometry_history = self.last_range = None
        self.seam_history = {}
        if self.mcf is not None:
            self.mcf.reset()

    @torch.no_grad()
    def __call__(self, streams: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.finish(self.prepare(streams))

    @property
    def pipelinable(self) -> bool:
        """prepare() of the next frame may run while finish() of this one is still running (render()
        does that on two CUDA streams). Not with a per-frame single-image upscaler: it chooses its lenses
        from the cameras the previous frame's render used."""
        return self.up is None

    @torch.no_grad()
    def prepare(self, streams: list[torch.Tensor]) -> "Prepared":
        """Everything up to the eye renders: temporal filtering, depth, colour model, SR detail."""
        self._raw = streams
        src_detail = self.sr_source.detail(streams) if self.sr_source is not None else None   # once per frame, in order
        if self.mcf is not None:                        # temporal state: run exactly once per frame
            try:
                streams = self.mcf(streams)
            except torch.OutOfMemoryError:
                self.oom += 1
                torch.cuda.empty_cache()
                streams = self.mcf(streams)
        try:
            return self._prepare(streams, src_detail)
        except torch.OutOfMemoryError:
            # usually fragmentation of the capped cache: release it and try the frame once more
            self.oom += 1
            torch.cuda.empty_cache()
            return self._prepare(streams, src_detail)

    @torch.no_grad()
    def finish(self, f: "Prepared") -> tuple[torch.Tensor, torch.Tensor]:
        """Both eye renders of a prepared frame."""
        try:
            return self._finish(f)
        except torch.OutOfMemoryError:
            self.oom += 1
            torch.cuda.empty_cache()
            return self._finish(f)

    def _prepare(self, streams: list[torch.Tensor], src_detail) -> "Prepared":
        o = self.opts
        pds = depth.pair_disparities(self.pairs, streams, iters=o.raft_iters)
        if self.n % o.photometric_every == 0:
            self.pm.fit(self.rig, pds, streams, ema=0.7 if self.pm.fitted else None)
        rng, _, *extra = depth.fuse_range_pano(pds, width=o.depth_width, layered=o.layered_depth)
        layers = extra[0] if extra else None
        del pds
        guide = self.centre.render(streams, rng, "L", photometric=self.pm)
        rng = depth.refine_range(rng, guide)
        history = None
        if self.depth_ema is not None:
            mguide = self.motion_view.render(streams, self.motion_range, "L", photometric=self.pm)
            if o.motion_stitch:
                history = stability.geometry(self.geometry_history, mguide, 1000 / rng, layers, o.depth_temporal)
                inv = history.values[0]
                if layers is not None:
                    layers = history.values[1:]
            else:
                inv = self.depth_ema((1000.0 / rng)[None], mguide)[0]
            rng = 1000.0 / inv.clamp(min=1e-3)
        self.last_range = rng
        detail = None
        if self.sr_source is not None:
            detail = src_detail
            if self.mcf is not None and o.sr_temporal > 0:
                detail = [self.mcf.detail(i, d) for i, d in enumerate(detail)]
        elif self.up is not None:
            detail = []
            # after the first frame, only upscale the lenses that actually feed this view (re-checked
            # with a full pass whenever colour is refitted, in case depth changes bring others in)
            full = self.n % o.photometric_every == 0 or not self.ods.used
            for i, s in enumerate(streams):
                tiles = None if full else {self.rig.cams[c].tile for c in self.ods.used if self.rig.cams[c].stream == i}
                d = upscale_stream_detail(self.up, s, tiles)
                if self.mcf is not None and o.sr_temporal > 0:
                    d = self.mcf.detail(i, d)
                elif self.detail_ema is not None:
                    d = self.detail_ema[i](d, s)
                detail.append(d)
        if self.n % o.photometric_every == 0:
            self.ods.used = set()
        self.n += 1
        # the colour model is refitted by reassigning its tensors, so a shallow copy is a stable snapshot
        # for renders that may still be running when the next frame refits it
        self.geometry_history = history
        return Prepared(streams, rng, detail, copy.copy(self.pm), layers)

    def _finish(self, f: "Prepared") -> tuple[torch.Tensor, torch.Tensor]:
        o = self.opts
        # Low-pass the raw lens comparisons, keeping the full-resolution source for colour.
        test_views = [F.avg_pool2d(s, 4, 2, 1) for s in f.streams] if f.layers is not None else None
        # Publish both eyes together. A failed right eye must not advance the
        # left eye's history when finish() retries the frame after an OOM.
        history = self.seam_history.copy() if o.motion_stitch and o.flow_refine else None
        opts = dict(photometric=f.pm, detail=f.detail, detail_strength=o.sr_strength,
                    flow_refine=o.flow_refine, layers=f.layers, test_views=test_views,
                    seam_history=history)
        L = self.ods.render(f.streams, f.rng, "L", **opts)
        R = self.ods.render(f.streams, f.rng, "R", **opts)
        self.seam_history = history or {}
        return L, R


@dataclass
class Prepared:
    streams: list
    rng: torch.Tensor
    detail: list | None
    pm: Photometric
    layers: torch.Tensor | None = None
