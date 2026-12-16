"""Motion-compensated geometry and lens selection. Never accumulate rendered RGB."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import depth
from .temporal import _warp


@dataclass
class History:
    guide: torch.Tensor    # reduced RGB, used only to estimate and check motion
    values: torch.Tensor   # inverse ranges or per-lens fractions, in the guide's view


def _guide(img):
    # RAFT needs multiples of eight. Bound its all-pairs correlation volume.
    h, w = img.shape[-2:]
    scale = min(1., 768 / w, 512 / h)
    size = tuple(max(128, round(x * scale / 8) * 8) for x in (h, w))
    return F.interpolate(img[None], size=size, mode="area")[0]


def _motion(current, previous, wrap):
    """Return current -> previous offsets as fractions of the view, and match confidence."""
    pair = torch.stack((current, previous))
    h, w = current.shape[-2:]
    pad = 48 if wrap else 0
    if pad:
        pair = F.pad(pair, (pad, pad, 0, 0), mode="circular")
    f, b = depth.flow(pair, pair.flip(0), iters=10)
    warped, inside = _warp(torch.cat((pair[1], b))[None], f[None])
    diff = (pair[0] - warped[0, :3]).abs().amax(0)
    error = (f + warped[0, 3:]).norm(dim=0)
    # A disocclusion can have similar colour or consistent motion by chance.
    # Require both, and keep low confidence around the edge of a failed match.
    conf = inside[0, 0] * torch.exp(-((diff / 0.07).square() + (error / 0.9).square()))
    conf = torch.nan_to_num(conf)
    conf = conf * F.avg_pool2d(conf[None, None], 3, 1, 1)[0, 0]
    conf = conf[:, pad:pad + w]
    conf = conf * (conf.mean() > 0.12)  # no isolated patches of history after a cut
    return torch.stack((f[0] / w, f[1] / h))[:, :, pad:pad + w].nan_to_num(), conf


def _reproject(state, guide, wrap):
    """Sample previous values in the current frame, including across the 360° join."""
    flow, gate = _motion(guide, state.guide, wrap)
    v = state.values
    h, w = v.shape[-2:]
    dx, dy, confidence = F.interpolate(torch.cat((flow, gate[None]))[None], size=(h, w),
                                       mode="bilinear", align_corners=False)[0]
    x = torch.arange(w, device=v.device) + dx * w
    y = torch.arange(h, device=v.device)[:, None] + dy * h
    if wrap:
        v = F.pad(v[None], (1, 1, 0, 0), mode="circular")[0]
        x = (x + 0.5).remainder(w) + 0.5
    else:
        confidence = confidence * (x >= 0) * (x <= w - 1)
    confidence = confidence * (y >= 0) * (y <= h - 1)
    grid = torch.stack(((x + 0.5) * (2 / v.shape[-1]) - 1, (y + 0.5) * (2 / h) - 1), -1)
    prev = F.grid_sample(v[None], grid[None], padding_mode="border", align_corners=False)[0]
    return prev, confidence


def geometry(previous, img, inv, layers, alpha):
    """Stabilise like surfaces only. Never revive a missing depth layer."""
    guide = _guide(img)
    values = inv[None] if layers is None else torch.cat((inv[None], layers))
    if previous is None or previous.values.shape != values.shape or previous.guide.shape != guide.shape:
        return History(guide, values)
    prev, conf = _reproject(previous, guide, True)
    # Inverse depth error scales with parallax. Allow stereo noise in the
    # distance, but reject jumps between a person and their background.
    delta = (values - prev).abs()
    agree = torch.exp(-(delta / (0.06 + 0.12 * values)).square())
    weight = alpha * conf * agree[0]
    stable = torch.lerp(inv, prev[0], weight)
    if layers is None:
        return History(guide, stable[None])
    supported = torch.minimum(values[3], prev[3])
    layer_weight = weight * supported * torch.minimum(agree[1], agree[2])
    filtered = torch.lerp(layers, prev[1:], layer_weight[None])
    return History(guide, torch.cat((stable[None], filtered)))


def visibility(previous, img, keys, weights, wrap):
    """Track the relative contribution of each physical lens, separately for each eye.

    Keep a small map of lens fractions. Pass just its change to the full-size
    seam so fine edges and the current visibility mask retain their resolution.
    """
    guide = _guide(img)
    h, w = weights.shape[-2:]
    step = max(2, (max(h, w) + 1023) // 1024)
    reduced = F.avg_pool2d(weights[None], step, step, ceil_mode=True)[0]
    reduced /= reduced.sum(0).clamp_min(1e-6)
    current = reduced.new_zeros((8, *reduced.shape[-2:]))
    current[keys] = reduced
    if previous is None or previous.values.shape != current.shape or previous.guide.shape != guide.shape:
        return History(guide, current), None
    prev, conf = _reproject(previous, guide, wrap)
    # Total variation between the two camera distributions. A lens entering
    # or leaving the overlap, or a new occluder, must win over old ownership.
    change = (current - prev).abs().sum(0) * 0.5
    weight = 0.75 * conf * torch.exp(-(change / 0.12).square())
    bias = weight * (prev - current) * (current > 0) * (prev > 0)
    return History(guide, current + bias), bias


def seam_weight(tb, bias, a, b, x0, y0, width, height):
    """Correct this pair's balance without changing the set of contributing lenses."""
    h, w = tb.shape
    y = (torch.arange(y0, y0 + h, device=tb.device) + 0.5) * (2 / height) - 1
    x = (torch.arange(x0, x0 + w, device=tb.device) + 0.5) * (2 / width) - 1
    grid = torch.stack(torch.meshgrid(y, x, indexing="ij")[::-1], -1)
    da, db = F.grid_sample(bias[[a, b]][None], grid[None], padding_mode="border", align_corners=False)[0]
    delta = torch.lerp(db, -da, tb)
    return tb + delta * (4 * tb * (1 - tb))
