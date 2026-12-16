import unittest
from unittest.mock import patch

import torch

from vuze import layers
from vuze.pipeline import RenderSettings


class Layers(unittest.TestCase):
    def test_two_surfaces_even_with_coincident_samples(self):
        near = torch.full((48, 96), 2.)
        far = torch.full_like(near, 0.25)
        front, back, strength = layers.surfaces(near, far)
        torch.testing.assert_close(front, near)
        torch.testing.assert_close(back, far)
        self.assertTrue((strength == 1).all())
        self.assertTrue((layers.surfaces(near, near)[2] == 0).all())
        self.assertTrue((layers.surfaces(near, far.fill_(torch.inf))[2] == 0).all())

    def test_separated_samples_across_longitude_wrap(self):
        near = torch.full((48, 96), 2.)
        near[:, :48] = 0.25
        front, back, strength = layers.surfaces(near, near)
        self.assertGreater(strength[24, 0], 0)
        self.assertEqual(front[24, 0], 2.)
        self.assertEqual(back[24, 0], 0.25)
        self.assertEqual(strength[24, 20], 0.)

    def test_visibility_needs_corroboration(self):
        rgb = torch.tensor([0.2, 0.22, 0.97])[:, None, None, None].expand(3, 3, 1, 1)
        q = torch.ones(3, 1, 1)
        err, blocked = layers._agreement(rgb, q)
        self.assertLess(err.item(), 0.03)
        self.assertEqual(blocked.flatten().tolist(), [0, 0, 1])
        q[1:] = 0
        err, blocked = layers._agreement(rgb, q)
        self.assertTrue(err.isinf().all())
        self.assertFalse(blocked.any())

    def test_layer_choice_and_ambiguous_fallback(self):
        t = torch.full((12, 16), 1000.)
        d = torch.zeros(12, 16, 3)
        d[..., 2] = 1
        fields = torch.stack((1.5 * torch.ones_like(t), 0.5 * torch.ones_like(t), torch.ones_like(t)))

        def run(errors, final=0.):
            def observe(_rig, centres, streams, points, pm):
                n, count = points.shape[:2]
                err = torch.tensor(errors if n == 3 else [final])[:, None].expand(n, count)
                occ = torch.zeros(8, n, count)
                occ[3] = 1
                return err, occ

            def eye_views(points, y, x):
                rgb = torch.zeros(8, 3, 2, len(y))
                rgb[1, :, 0] = 0.35
                rgb[3] = 0.6
                w = torch.zeros(8, 2, len(y))
                w[0], w[1] = 1, 0.3
                return rgb, w

            with patch.object(layers, "_observe", observe):
                return layers.resolve(fields, None, None, None, None, d * 0, d, t, 2,
                                      slice(2, 10), False, eye_views)

        for errors in [(0., 0., 0.4), (0., 0.4, 0.), (float("inf"), 0., 0.4)]:
            same, _ = run(errors)
            self.assertTrue(torch.equal(same, t))
        closer, (y, x, vis) = run((0., 0.4, 0.4))
        further, _ = run((0.4, 0., 0.4))
        self.assertTrue((closer[2:10] < t[2:10]).all() and (further[2:10] > t[2:10]).all())
        self.assertEqual((y.min(), y.max()), (0, 7))
        self.assertTrue((vis[3] < 0.1).all() and (vis[0] == 1).all())
        # The full shell is convincing but the actual bounded step is worse.
        same, visibility = run((0., 0.4, 0.4), final=0.45)
        self.assertTrue(torch.equal(same, t))
        self.assertIsNone(visibility)

    def test_anchor_and_same_lens_pair_required(self):
        rgb = torch.zeros(3, 3, 2, 6)
        rgb[1, :, 0] = 0.2
        rgb[1, :, 1] = 0.02
        weights = torch.zeros(3, 2, 6)
        weights[0], weights[1] = 1., 0.4
        weights[2, 1, 1] = 0.8           # a different pair wins
        rgb[:2, :, 1, 2] = 0.4           # perfect match on wrong side of edge
        weights[1, :, 3] = 0.001         # no real overlap
        rgb[1, :, 1, 4] = 0.3            # worse than original
        rgb[0, :, 0, 5] = float("nan")
        accepted, _ = layers._verify(rgb, weights)
        self.assertEqual(accepted.tolist(), [True, False, False, False, False, False])

    def test_hq_checks_layers_automatically(self):
        self.assertTrue(RenderSettings(stitch="hq").hq_options().layered_depth)
        self.assertNotIn("layered_depth", vars(RenderSettings()))
