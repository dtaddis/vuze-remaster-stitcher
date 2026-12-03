"""High-quality stitcher: per-frame depth (8 virtual stereo pairs, RAFT) -> edge-refined 360 range
panorama with temporal smoothing -> photometric matching -> optional SR detail layers with temporal
smoothing -> depth-based ODS rendering for both eyes."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import depth
from .color import Photometric
from .gpu import DEV, View
from .ods import OdsRenderer
from .rig import Rig
from .sr import TemporalEMA, get_upscaler, upscale_stream_detail


@dataclass
class HQOptions:
    ipd_mm: float = 64.0
    depth_width: int = 2048          # range panorama width
    depth_px_per_deg: float = 6.0    # rectified stereo resolution
    raft_iters: int = 12
    depth_temporal: float = 0.5      # 0 = off
    sr_model: str | None = None      # e.g. "realesrgan-x2"
    sr_strength: float = 0.8
    sr_temporal: float = 0.6
    photometric_every: int = 15      # refit colour every N frames (EMA)
    flow_refine: bool = True         # optical-flow alignment of blended cameras after the depth warp
    occlusion: bool = False          # experimental: drop cameras whose view of a point is blocked by a nearer surface


class HQStitcher:
    def __init__(self, rig: Rig, width: int, height: int, view: View, lon_range, opts: HQOptions = HQOptions()):
        self.rig, self.opts = rig, opts
        self.pairs = depth.build_pairs(rig, opts.depth_px_per_deg)
        self.ods = OdsRenderer(rig, width, height, view, lon_range=lon_range, ipd_mm=opts.ipd_mm, occlusion=opts.occlusion)
        self.centre = OdsRenderer(rig, opts.depth_width, opts.depth_width // 2, ipd_mm=0.0)
        self.pm = Photometric(len(rig.cams))
        self.depth_ema = TemporalEMA(alpha=opts.depth_temporal) if opts.depth_temporal > 0 else None
        self.up = get_upscaler(opts.sr_model) if opts.sr_model else None
        self.detail_ema = [TemporalEMA(alpha=opts.sr_temporal, down=8) for _ in range(2)] if opts.sr_temporal > 0 else None
        self.n = 0
        self.last_range = None

    @torch.no_grad()
    def __call__(self, streams: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        o = self.opts
        pds = depth.pair_disparities(self.pairs, streams, iters=o.raft_iters)
        if self.n % o.photometric_every == 0:
            self.pm.fit(self.rig, pds, streams, ema=0.7 if self.pm.fitted else None)
        rng, _ = depth.fuse_range_pano(pds, width=o.depth_width)
        guide = self.centre.render(streams, rng, "L", photometric=self.pm)
        rng = depth.refine_range(rng, guide)
        if self.depth_ema is not None:
            inv = self.depth_ema((1000.0 / rng)[None], guide)[0]
            rng = 1000.0 / inv.clamp(min=1e-3)
        self.last_range = rng
        detail = None
        if self.up is not None:
            detail = []
            for i, s in enumerate(streams):
                d = upscale_stream_detail(self.up, s)
                if self.detail_ema is not None:
                    d = self.detail_ema[i](d, s)
                detail.append(d)
        L = self.ods.render(streams, rng, "L", photometric=self.pm, detail=detail, detail_strength=o.sr_strength, flow_refine=o.flow_refine)
        R = self.ods.render(streams, rng, "R", photometric=self.pm, detail=detail, detail_strength=o.sr_strength, flow_refine=o.flow_refine)
        self.n += 1
        return L, R
