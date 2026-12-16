"""Deterministic stitching checks. No video files, network, or RAFT weights required."""
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from vuze import depth
from vuze.gpu import DEV, View, project_dirs, to_grid
from vuze.ods import OdsRenderer, _seam_switch
from vuze.pipeline import RenderSettings
from vuze.rig import LAYOUT, load_rig


CALIB = Path(__file__).resolve().parents[1] / "vuze" / "calib"
VR180 = (-math.pi / 2, math.pi / 2)


class StitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = load_rig(CALIB / "vuze_nominal.yml", LAYOUT)

    def test_pair_selection(self):
        for yaw, left, right in [(0, 1, 0), (90, 7, 6), (-90, 3, 2), (180, 5, 4), (-180, 5, 4)]:
            s = OdsRenderer(self.rig, 64, 64, View(yaw), VR180, native_pair=True)
            self.assertEqual(s.pair, {"L": left, "R": right})
        for view in [View(89.5), View(90, 1), View(0, 0, -1)]:
            self.assertIsNone(OdsRenderer(self.rig, 64, 64, view, VR180, native_pair=True).pair)
        self.assertIsNone(OdsRenderer(self.rig, 128, 64, native_pair=True).pair)
        self.assertIsNone(OdsRenderer(self.rig, 64, 64, View(), VR180, native_pair=True, ipd_mm=0).pair)
        self.assertIsNone(OdsRenderer(self.rig, 64, 64, View(), VR180).pair)

    def test_legacy_job_and_explicit_opt_in(self):
        self.assertFalse(RenderSettings(stitch="hq").hq_options().native_pair)
        self.assertTrue(RenderSettings(stitch="hq", native_pair=True).hq_options().native_pair)

    def test_outer_view_returns_to_ods(self):
        s = OdsRenderer(self.rig, 140, 140, View(-180), VR180, native_pair=True, occlusion=False)
        ref = OdsRenderer(self.rig, 140, 140, View(-180), VR180, occlusion=False)
        # Isolate the projection from colour and flow corrections across seams.
        ref.lowfreq_blend = s.lowfreq_blend = False
        streams = [torch.full((3, 100, 160), 0.25, device=DEV) for _ in range(2)]
        for cam in self.rig.cams:
            row, col = cam.tile
            streams[cam.stream][:, row * 50:(row + 1) * 50, col * 80:(col + 1) * 80] = (cam.idx + 1) / 10
        rng = torch.full((64, 128), 650., device=DEV)
        mask = (s.lat.abs()[:, None] >= s.PAIR_OUTER) | (s.lon.abs()[None] >= s.PAIR_OUTER)
        for eye in ("L", "R"):
            out = s.render(streams, rng, eye)
            normal = ref.render(streams, rng, eye)
            torch.testing.assert_close(out[:, mask], normal[:, mask], atol=2e-4, rtol=0)

    def test_direct_projection_including_detail(self):
        # The direct region must use exactly one physical eye. A striped test
        # texture exposes even small shifts from accidentally using scene depth.
        rig = load_rig(CALIB / "vuze_plus_nominal.yml", LAYOUT)
        s = OdsRenderer(rig, 121, 121, View(90), VR180, native_pair=True, chunk_rows=28, occlusion=False)
        s.footprint = {}
        s.keep_debug = True
        y, x = torch.meshgrid(torch.arange(100, device=DEV), torch.arange(160, device=DEV), indexing="ij")
        streams = [torch.stack([x % 7, y % 5, (x + y) % 3]).float() / 12 + 0.2] * 2
        detail = [streams[0].flip(-1) * 0.1] * 2
        mask = (s.lat.abs()[:, None] < math.radians(27)) & (s.lon.abs()[None] < math.radians(27))
        for eye in ("L", "R"):
            cam = rig.cams[s.pair[eye]]
            d, _, _ = s._rays(slice(None), eye)
            gx, gy, _, _ = project_dirs(rig, cam, d)
            ref = F.grid_sample((streams[0] + detail[0])[None], to_grid(gx, gy)[None],
                                mode="bicubic", align_corners=False)[0]
            for mm in (350., 10000.):
                result = s.render(streams, torch.full((64, 128), mm, device=DEV), eye, detail=detail)
                self.assertTrue(torch.isfinite(result).all())
                torch.testing.assert_close(result[:, mask], ref[:, mask], atol=3e-5, rtol=0)
                self.assertTrue(s.footprint[cam.idx].any())
                self.assertGreater(s.used_frac[cam.idx], 0.1)
                for ci, w in s.debug[eye]["ws"].items():
                    if ci != cam.idx:
                        self.assertFalse(w[mask].any())

    def test_regions_cover_subsampled_axes_once(self):
        s = OdsRenderer(self.rig, 307, 307, View(), VR180, chunk_rows=23, native_pair=True)
        # FlashVSR's geometric footprint pass subsamples both axes.
        s.lon, s.lat = s.lon[::3], s.lat[::3]
        s.width, s.height = len(s.lon), len(s.lat)
        count = torch.zeros((s.height, s.width), device=DEV)
        direct = torch.zeros_like(count, dtype=torch.bool)
        for rows, cols, is_direct in s._regions():
            count[rows, cols] += 1
            direct[rows, cols] = is_direct
        self.assertTrue((count == 1).all())
        self.assertTrue(torch.equal(direct, (s.lon.abs() <= s.PAIR_CORE) & (s.lat[:, None].abs() <= s.PAIR_CORE)))

    def test_ray_precision_at_last_interval(self):
        s = OdsRenderer(self.rig, 64, 64, View(), VR180)
        d, o, r = s._rays(slice(32, 33), "L")
        for mm in (350., 4348., 4350., 5218., 5220., 50000.):
            inv = torch.full((1, 1, 32, 64), 1000.0 / mm, device=DEV)
            t = s._intersect(inv, o, d, steps=40)
            truth = torch.sqrt(mm ** 2 - r ** 2)
            angular_error = (torch.atan2(r, t) - torch.atan2(r, truth)).abs()
            self.assertLess(float(angular_error.max()) * 4096 / math.pi, 0.075)

    def test_depth_wraps_behind_rig(self):
        s = OdsRenderer(self.rig, 64, 64)
        inv = torch.ones((1, 1, 4, 8), device=DEV)
        inv[..., -1] = 3.
        rays = torch.tensor([[[1e-7, 0., -1.], [-1e-7, 0., -1.]]], device=DEV)
        torch.testing.assert_close(s._lookup(inv, rays), torch.full((1, 2), 500., device=DEV))

    def test_clipping_distance_keeps_latitude(self):
        pts = torch.tensor([[[0., -40000., 40000. * math.sqrt(3)]]], device=DEV)
        pd = SimpleNamespace(pair=SimpleNamespace(facing_deg=0))
        with patch.object(depth, "triangulate", return_value=(pts, torch.ones((1, 1), device=DEV))):
            rng, weights = depth.fuse_range_pano([pd], width=360)
        y, x = torch.where(weights > 0)
        self.assertAlmostEqual(y.item(), 60, delta=1)
        self.assertAlmostEqual(rng[y, x].item(), 50000., delta=0.1)

    def test_disagreement_feather_in_pixels(self):
        x = torch.arange(-100, 101, device=DEV, dtype=torch.float32)[None]
        for slope in (0.0027, 0.04):
            mix = _seam_switch((0.5 + x * slope).clamp(0, 1), radius=2)
            self.assertLessEqual(int(((mix > 0.01) & (mix < 0.99)).sum()), 5)
            self.assertAlmostEqual(float(mix[0, 100]), 0.5, places=4)
            self.assertTrue((mix.diff() >= 0).all())

    def test_flow_moves_detail_with_image(self):
        s = OdsRenderer(self.rig, 128, 128)
        a = torch.zeros((3, 128, 128), device=DEV)
        a[:, :, 50] = 1
        b = a.roll(8, -1)
        imgs = {0: a, 1: b}
        weights = torch.ones((2, 128, 128), device=DEV)
        flows = torch.zeros((2, 2, 128, 128), device=DEV)
        flows[0, 0], flows[1, 0] = 8, -8
        out = (a + b) / 2
        detail = out.clone()
        with patch.object(depth, "flow", return_value=flows):
            s._flow_blend(out, [0, 1], imgs, weights, torch.ones((128, 1), device=DEV),
                          detail, {0: a.half(), 1: b.half()})
        torch.testing.assert_close(out[:, 64], a.roll(4, -1)[:, 64])
        torch.testing.assert_close(detail[:, 64], out[:, 64])


if __name__ == "__main__":
    unittest.main()
