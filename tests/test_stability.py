import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vuze import depth, stability
from vuze.hq import HQOptions, HQStitcher, Prepared
from vuze.pipeline import RenderSettings


def translation(dx, backward=None):
    def flow(a, b, iters):
        result = a.new_zeros(2, 2, *a.shape[-2:])
        result[0, 0] = dx
        result[1, 0] = -dx if backward is None else backward
        return result
    return patch.object(depth, "flow", flow)


class Stability(unittest.TestCase):
    def setUp(self):
        self.img = torch.rand(3, 128, 256, generator=torch.Generator().manual_seed(0)) * 0.5
        self.inv = torch.ones(128, 256)

    def test_pano_follows_motion_including_wrap(self):
        self.inv[:, -6:] = 2.
        history = stability.geometry(None, self.img, self.inv, None, 0.8)
        target = self.inv.roll(10, -1)
        with translation(-10):
            now = stability.geometry(history, self.img.roll(10, -1), target + 0.05, None, 0.8)
        self.assertTrue((now.values[0, 60] - target[60] < 0.02).all())
        self.assertGreater(now.values[0, 60, 6], 2.)

    def test_reject_cut_bad_flow_and_changed_depth(self):
        history = stability.geometry(None, self.img, self.inv, None, 0.8)
        current = self.inv + 0.03
        with translation(0):
            cut = stability.geometry(history, self.img + 0.5, current, None, 0.8)
            close = stability.geometry(history, self.img, self.inv * 3, None, 0.8)
        with translation(0, 8):
            bad = stability.geometry(history, self.img, current, None, 0.8)
        torch.testing.assert_close(cut.values[0], current)
        torch.testing.assert_close(bad.values[0], current)
        torch.testing.assert_close(close.values[0], self.inv * 3)

    def test_never_restore_occluded_layer(self):
        layers = torch.stack((2 * self.inv, 0.2 * self.inv, self.inv))
        history = stability.geometry(None, self.img, self.inv, layers, 0.85)
        now = layers.clone()
        now[0] += 0.05
        now[2, :, :50] = 0
        with translation(0):
            result = stability.geometry(history, self.img, self.inv, now, 0.85)
        self.assertTrue(torch.equal(result.values[1:, :, :50], now[:, :, :50]))
        self.assertLess(result.values[1, 64, 100], 2.05)

    def test_seam_tracks_physical_ids_and_respects_current_coverage(self):
        weights = torch.stack((self.inv * 0.48, self.inv * 0.52))
        history, bias = stability.visibility(None, self.img, [2, 5], weights, False)
        self.assertIsNone(bias)
        with translation(0):
            _, bias = stability.visibility(history, self.img, [5, 2], weights, False)
            _, changed = stability.visibility(history, self.img, [1, 3], weights, False)
        current = torch.full((16, 32), 0.48)
        current[:, :2] = torch.tensor([0., 1.])
        result = stability.seam_weight(current, bias, 2, 5, 35, 61, 256, 128)
        self.assertTrue((result[:, 2:] > 0.50).all())
        self.assertTrue((result[:, 2:] < 0.52).all())
        self.assertTrue(torch.equal(current[:, :2], result[:, :2]))
        self.assertFalse(changed.any())

    def test_no_wrap_for_180(self):
        history = stability.History(self.img, self.inv[None])
        with translation(-8):
            _, conf = stability._reproject(history, self.img.roll(8, -1), False)
        self.assertFalse(conf[:, :8].any())
        self.assertGreater(conf[64, 90], 0.9)

    def test_old_jobs_keep_original_temporal_filter(self):
        self.assertFalse(RenderSettings().hq_options().motion_stitch)
        self.assertTrue(RenderSettings(motion_stitch=True).hq_options().motion_stitch)

    def test_retry_and_seek_do_not_reuse_partial_history(self):
        st = HQStitcher.__new__(HQStitcher)
        st.opts = HQOptions(motion_stitch=True)
        st.rig = SimpleNamespace(cams=list(range(8)))
        st.seam_history = {"L": 3, "R": 3}
        st.geometry_history = object()
        st.depth_ema = st.detail_ema = st.mcf = None
        st.oom = 0

        def render(streams, rng, eye, seam_history, **opts):
            seam_history[eye] += 1
            if eye == "R" and st.oom == 0:
                raise torch.OutOfMemoryError()
            return seam_history[eye]

        st.ods = SimpleNamespace(render=render)
        with patch.object(torch.cuda, "empty_cache"):
            self.assertEqual(st.finish(Prepared([], self.inv, None, None)), (4, 4))
        st.reset()
        self.assertFalse(st.seam_history)
        self.assertIsNone(st.geometry_history)
