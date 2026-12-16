"""Two supported depth hypotheses at close silhouettes. Distances in mm, inverse ranges in 1/m."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .gpu import project_dirs, to_grid


def _ramp(x, lo, hi):
    u = ((x - lo) / (hi - lo)).clamp(0, 1)
    return u.square() * (3 - 2 * u)


def _window(x, r, pool, wrap=True):
    """Separable square window, circular in longitude."""
    k = 2 * r + 1
    x = pool(F.pad(x[None], (r, r, 0, 0), mode="circular" if wrap else "replicate"), (1, k), 1)
    return pool(F.pad(x, (0, 0, r, r), mode="replicate"), (k, 1), 1)[0]


def surfaces(near, far):
    """Extend nearby foreground and background samples independently across short gaps.

    near is the cleaned nearest reliable splat (zero in holes). far is the
    furthest reliable splat (+inf in holes). Only measured ranges seed a layer.
    Require two compact clusters so a slope or a third surface has little influence.
    """
    r = max(2, round(near.shape[1] * 4 / 360))
    # A seed on either side must see the peak on the opposite side of
    # the gathering window, or distant samples pollute the foreground.
    peak = _window(near[None], 2 * r, F.max_pool2d)[0].clamp(0.01, 8)
    x = torch.stack((near, far))
    keep = torch.stack(((near > 0.72 * peak) & (near < 8), far < 0.52 * peak))
    values = torch.where(keep, x, 0.)
    mass, first, second = _window(torch.cat((keep.float(), values, values.square())), r,
                                  F.avg_pool2d).chunk(3)
    mean = first / mass.clamp_min(1e-6)
    std = (second / mass.clamp_min(1e-6) - mean.square()).clamp_min(0).sqrt()
    front, back = mean
    gap = front - back
    support = _ramp(mass.amin(0), 0.012, 0.09) * _ramp(gap, 0.5, 1.1)
    support *= _ramp(gap / front.clamp_min(0.01), 0.45, 0.67)
    support *= 1 - _ramp(std.sum(0) / gap.clamp_min(0.01), 0.15, 0.35)
    return torch.stack((front, back, support))


def _sample(fields, points):
    dirs = F.normalize(points, dim=-1)
    lon = torch.atan2(dirs[..., 0], dirs[..., 2]) / math.pi
    lat = torch.asin(dirs[..., 1].clamp(-1, 1)) * (2 / math.pi)
    w = fields.shape[-1]
    grid = torch.stack((lon * (w / (w + 2)), lat), -1)
    padded = F.pad(fields[None], (1, 1, 0, 0), mode="circular")
    return F.grid_sample(padded, grid[None], padding_mode="border", align_corners=False)[0]


def _agreement(rgb, quality):
    """Find a corroborating pair among the three most central valid lenses.

    A third lens seeing something very different at the same 3D point is
    probably occluded. With just two views we cannot identify an outlier.
    """
    q, idx = quality.topk(3, dim=0)
    a = rgb.gather(0, idx[:, None].expand(-1, 3, *idx.shape[1:]))
    b = a.roll(-1, 0)
    both = torch.minimum(q, q.roll(-1, 0))
    error = (a - b).abs().amax(1) + 0.04 * (1 - both)
    error = torch.where(both > 0.1, error, torch.inf)
    best, i = error.min(0)
    mid = ((a + b) * 0.5).gather(0, i[None, None].expand(1, 3, *i.shape))[0]
    blocked = _ramp((rgb - mid).abs().amax(1), 0.10, 0.24)
    return best, blocked * (1 - _ramp(best, 0.035, 0.09))


def _observe(rig, centres, streams, points, pm):
    colours, quality = [], []
    for cam, c in zip(rig.cams, centres):
        gx, gy, theta, valid, edge = project_dirs(rig, cam, F.normalize(points - c, dim=-1), with_edge=True)
        img = F.grid_sample(streams[cam.stream][None], to_grid(gx, gy)[None],
                            padding_mode="border", align_corners=False)[0]
        if pm is not None:
            img, _ = pm.apply(cam.idx, img, theta.clamp(max=math.radians(100)))
        q = valid * _ramp(edge, 4, 36) * (1 - _ramp(theta, math.radians(48), math.radians(80)))
        quality.append(q * (1 - _ramp(img.amax(0), 0.90, 0.99)))
        colours.append(img)
    return _agreement(torch.stack(colours), torch.stack(quality))


def _verify(rgb, weights):
    """Check the two lenses the eye actually uses, at full source resolution.

    Both views agreeing on the wrong side of a silhouette can be *worse*.
    Keep the dominant view anchored and require the secondary to move closer.
    Inputs have shape (lens, [colour,] before/after, point).
    """
    top, idx = weights.topk(2, dim=0)
    a, b = rgb.gather(0, idx[:, None].expand(-1, 3, -1, -1))
    before, after = (a - b).abs().amax(0)
    same = (idx[:, 0] == idx[:, 1]).all(0)
    overlap = (top[1] > 0.03 * top[0]).all(0)
    anchored = (a[:, 0] - a[:, 1]).abs().amax(0) < 0.025
    accept = same & overlap & anchored & (after < 0.10) & (after + 0.01 < before)
    mid = 0.5 * (a[:, 1] + b[:, 1])
    blocked = _ramp((rgb[:, :, 1] - mid).abs().amax(1), 0.10, 0.24)
    return accept, blocked


def resolve(fields, streams, rig, centres, pm, o, d, t, radius, inner, wrap, eye_views):
    """Test both surfaces on the *eye* ray, only where the usual hit is on a depth ramp.

    Returns the corrected intersection and sparse per-lens visibility. A missing
    comparison, equally plausible colours, or insufficient geometry leaves the
    ordinary guided hit intact. No rendered colour is copied into the depth map.
    """
    p = o + d * t[..., None]
    front, back, strength = _sample(fields, p)
    fraction = (1000 / p.norm(dim=-1).clamp_min(1) - back) / (front - back).clamp_min(0.01)
    strength *= _ramp(torch.minimum(fraction, 1 - fraction), 0.035, 0.21)
    y, x = torch.where(strength > 0.01)
    if not y.numel():
        return t, None
    # Intersect two local shells about the rig centre, not the displaced eye.
    origin, direction = o[y, x], d[y, x]
    along = (origin * direction).sum(-1)
    perp2 = origin.square().sum(-1) - along.square()
    inv = torch.stack((front[y, x], back[y, x])).clamp(1 / 60, 8)
    dist = ((1000 / inv).square() - perp2).clamp_min(0).sqrt() - along
    # Test the original hit as a control. A new layer must also beat this one.
    dist = torch.cat((dist, t[y, x][None]))
    points = origin + direction * dist[..., None]
    error, blocked = _observe(rig, centres, streams, points, pm)
    good = 1 - _ramp(error, 0.04, 0.105)
    # A colour match at one depth is informative only if we could test the other.
    vote = (good[0] - good[1]) * (1 - good[2]) * error.isfinite().all(0)
    # Accumulate local evidence to avoid making independent decisions on hair
    # or high-frequency texture. Missing votes near the boundary vote to abstain.
    votes = torch.zeros_like(t)
    votes[y, x] = vote
    for _ in range(2):
        votes = _window(votes[None], radius, F.avg_pool2d, wrap)[0]
    votes = votes[y, x] * error.isfinite().all(0)
    amount = strength[y, x] * _ramp(votes.abs(), 0.08, 0.5)
    layer = (votes < 0).long()
    ids = torch.arange(len(y), device=y.device)
    chosen = dist[layer, ids].clamp(120, 60000)
    u = t[y, x].reciprocal()
    delta = chosen.reciprocal() - u
    # Large depth changes can skip right across a thin structure. Limit the
    # parallax correction to ~0.4 degrees at a 32 mm offset from the eye.
    shift = 0.00022 * torch.tanh(delta / 0.00022)
    proposal = (u + shift * amount).reciprocal()
    # A neighbourhood vote can override an individual pixel, and bounding
    # parallax can land between the two surfaces. Validate the final move.
    active = torch.where((amount > 0) & (proposal != t[y, x]))[0]
    if not active.numel():
        return t, None
    actual = origin[active] + direction[active] * proposal[active, None]
    final, outlier = _observe(rig, centres, streams, actual[None], pm)
    check = torch.stack((p[y[active], x[active]], actual))
    raw, weights = eye_views(check, y[active], x[active])
    accept, raw_blocked = _verify(raw, weights)
    accept &= final[0] + 0.005 < error[2, active]
    # Reject isolated flecks and opposite decisions inside a 3x3 patch.
    sign = votes[active].sign()
    yy, xx = y[active], x[active]
    support = torch.zeros_like(t)
    support[yy, xx] = accept.float() * sign
    agree = _window(support[None], 1, F.avg_pool2d, wrap)[0, yy, xx] * sign
    keep = accept & (agree > 0.5) & (yy >= inner.start) & (yy < inner.stop)
    chosen = active[keep]
    if not chosen.numel():
        return t, None
    result = t.clone()
    yy, xx = yy[keep], xx[keep]
    result[yy, xx] = proposal[chosen]
    occ = torch.minimum(blocked[:, layer[chosen], chosen], outlier[:, 0, keep])
    visibility = 1 - 0.95 * amount[chosen] * torch.minimum(occ, raw_blocked[:, keep])
    return result, (yy - inner.start, xx, visibility)
