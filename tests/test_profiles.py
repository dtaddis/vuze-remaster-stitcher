from dataclasses import replace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from vuze import profiles, selfcal
from vuze.pipeline import Clip, NOMINAL, resolve_calib
from vuze.rig import load_rig


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        mock = patch.object(profiles, "PROFILE_DIR", self.root / "profiles")
        mock.start()
        self.addCleanup(mock.stop)
        self.yml = self.root / "VUZ123.yml"
        shutil.copyfile(NOMINAL["Vuze"], self.yml)
        self.clips = []
        for name in ("a", "b", "c"):
            path = self.root / (name + ".MP4")
            path.touch()
            self.clips.append(Clip(name, name, name, str(path), str(self.yml), None))
        self.rig = load_rig(self.yml)
        self.model = selfcal._Model(self.rig)

    def train(self, accepted):
        def matches(video, *args):
            return {"ci": torch.full((10,), ord(Path(video).stem))}

        with patch.object(selfcal, "collect_matches", matches), \
             patch.object(selfcal, "solve", return_value=(self.model, {"matches_used": 20})) as fit, \
             patch.object(profiles, "validate", return_value={"accepted": accepted}) as check:
            profiles.build(self.clips[0], self.clips)
            self.assertEqual(set(fit.call_args.args[1]["ci"].tolist()), {ord("b"), ord("c")})
            self.assertEqual(check.call_args.args[2]["ci"][0], ord("a"))

    def test_auto_is_scoped_and_rejected_fit_preserves_previous_profile(self):
        a = self.clips[0]
        self.assertEqual(resolve_calib(a), a.calib)
        self.train(True)
        path = resolve_calib(a)
        self.assertNotEqual(path, a.calib)
        self.assertEqual(resolve_calib(a, "off"), a.calib)
        self.assertEqual(profiles.adjacent(Path(a.video)), path)
        self.assertIsNone(profiles.lookup(replace(a, calib_source="model")))
        csv = self.root / "a.CSV"
        csv.write_text("serial_number=VUZ456")
        self.assertIsNone(profiles.lookup(replace(a, csv=str(csv))))
        with torch.no_grad():
            self.model.dc[0, 0] += 1
        self.train(False)
        self.assertEqual(resolve_calib(a), path)
        self.train(True)
        self.assertNotEqual(resolve_calib(a), path)
        self.assertTrue(Path(path).exists())

    def test_mask_is_local_and_optics_must_match(self):
        self.train(True)
        original = profiles.geometry(self.rig)
        self.rig.cams[1].circle_r -= 8
        self.assertEqual(profiles.geometry(self.rig), original)
        other = self.root / "shoot" / self.yml.name
        other.parent.mkdir()
        shutil.copyfile(self.yml, other)
        b = replace(self.clips[1], calib=str(other))
        self.assertEqual(json.loads(Path(resolve_calib(b)).read_text())["base"], str(other.resolve()))
        self.rig.cams[1].K[0, 0] += 1
        with patch.object(profiles, "load_rig", return_value=self.rig):
            self.assertIsNone(profiles.lookup(b))

    def test_validate_checks_individual_lenses(self):
        ci = torch.arange(8).repeat_interleave(50)
        matches = {"ci": ci, "cj": (ci + 1) % 8}
        f = self.rig.cams[0].f
        before = torch.ones_like(ci) / f
        after = before * 0.4
        with patch.object(selfcal._Model, "residual", side_effect=[before, after]):
            self.assertTrue(profiles.validate(self.rig, self.model, matches)["accepted"])
        after[(ci == 0) | (ci == 7)] = 1.3 / f
        with patch.object(selfcal._Model, "residual", side_effect=[before, after]):
            self.assertFalse(profiles.validate(self.rig, self.model, matches)["accepted"])
