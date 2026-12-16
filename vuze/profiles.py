"""Reusable camera calibration. Fit several clips, validate on a separate recording."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import cv2
import torch

from . import selfcal
from .pipeline import Clip, REFINED_DIR, _is_calib, _serial_from_csv
from .rig import LAYOUT, load_rig


PROFILE_DIR = REFINED_DIR / "profiles"


def adjacent(video: Path) -> str | None:
    """Command-line Auto mode, with no dependency on the editor library."""
    files = sorted(p for p in video.parent.glob("*.yml") if _is_calib(p.name))
    if not files:
        return None
    csv = next((p for p in (video.with_suffix(".CSV"), video.with_suffix(".csv")) if p.is_file()), None)
    logged = (_serial_from_csv(csv) or "").upper() if csv else ""
    yml = next((p for p in files if p.stem.upper() == logged), files[0])
    c = Clip(Clip.make_id(str(video)), video.stem, "", str(video), str(yml), str(csv) if csv else None)
    return applied(c) or c.calib


def serial(clip: Clip) -> str | None:
    if not clip.calib or clip.calib_source != "own":
        return None
    name = Path(clip.calib).stem.upper()
    if not re.fullmatch(r"(VUZ|VZP)[0-9]+", name):
        return None
    logged = _serial_from_csv(Path(clip.csv)) if clip.csv else None
    if logged:
        logged = logged.upper()
        if logged.isdigit():
            logged = "VUZ" + logged
        if logged != name:
            return None
    return name


def geometry(rig) -> str:
    # Studio versions sometimes have different image circle masks for the
    # same rig. Corrections transfer across masks, but not different optics.
    h = hashlib.sha256()
    for c in rig.cams:
        for v in (c.C, c.R, c.K, c.poly):
            h.update(v.astype("<f8").tobytes())
    return h.hexdigest()[:16]


def _write(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, allow_nan=False, indent=2)
        except Exception:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def lookup(clip: Clip) -> dict | None:
    sn = serial(clip)
    if not sn or not PROFILE_DIR.is_dir():
        return None
    try:
        key = geometry(load_rig(clip.calib, LAYOUT))
        data = json.loads((PROFILE_DIR / f"{sn}-{key}.json").read_text())
        if data["serial"] == sn and data["geometry"] == key and data["version"] == 1:
            if data["stats"]["accepted"] and _sane(data["cams"]):
                return data
    except (OSError, ValueError, KeyError, TypeError, AttributeError, cv2.error):
        pass
    return None


def applied(clip: Clip) -> str | None:
    """Bind corrections to this clip's factory file. Immutable keys also separate still caches."""
    profile = lookup(clip)
    if not profile:
        return None
    data = {"base": str(Path(clip.calib).resolve()), "cams": profile["cams"]}
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]
    path = PROFILE_DIR / "applied" / f"{key}.json"
    if not path.exists():
        _write(path, data)
    return str(path)


def _sane(cams: dict) -> bool:
    for i in range(8):
        c = cams[str(i)]
        if len(c["rot"]) != 3 or len(c["dc"]) != 2:
            return False
        if not (math.hypot(*c["rot"]) < math.radians(5) and math.hypot(*c["dc"]) < 60
                and 0.96 < c["fs"] < 1.04):
            return False
    return True


def _balanced(samples: list[dict]) -> dict:
    # Prevent one richly textured scene from swamping the other recordings.
    limit = min(6000, min(len(m["ci"]) for m in samples))
    gen = torch.Generator().manual_seed(0)
    indices = [torch.randperm(len(m["ci"]), generator=gen)[:limit] for m in samples]
    return {k: torch.cat([m[k][ix] for m, ix in zip(samples, indices)]) for k in samples[0]}


@torch.no_grad()
def validate(rig, model, matches) -> dict:
    """Evaluate exactly the same independent correspondences for both models."""
    f = rig.cams[0].f
    before = selfcal._Model(rig).residual(matches).abs() * f
    after = model.residual(matches).abs() * f
    b, a = float(before.median()), float(after.median())
    # Check for regressions hidden by the pooled median, especially a bad eye.
    regressions = []
    for i in range(8):
        m = (matches["ci"] == i) | (matches["cj"] == i)
        if int(m.sum()) < 40 or after[m].median() > before[m].median() + 0.1:
            regressions.append(i)
    accepted = bool(not regressions and a < b * 0.95 and a < 1.0 and
                    (after < 1).sum() >= (before < 1).sum() and _sane(selfcal.corrections(model)))
    return dict(accepted=accepted, validation_matches=len(before), before_px=b, after_px=a,
                weak_lenses=regressions)


def build(target: Clip, candidates, progress=None, *, max_train=4) -> dict:
    """Use the open clip only for validation. Prefer different shoots for training."""
    sn = serial(target)
    if not sn:
        raise ValueError("A camera profile needs the recording camera's own serial and calibration.")
    rig = load_rig(target.calib, LAYOUT)
    key = geometry(rig)

    def report(frac, message):
        if progress:
            progress(frac, message)

    def recording(c):
        # Vuze clips are frequently duplicated under other library roots.
        return c.name.upper(), Path(c.video).stat().st_size

    report(0, "Checking the validation clip")
    held_out = selfcal.collect_matches(target.video, rig, 3)
    seen = {recording(target)}
    pool = [c for c in candidates if c.id != target.id and c.calib and Path(c.calib).stem.upper() == sn]
    pool.sort(key=lambda c: (c.shoot.casefold(), c.name))
    samples, used = [], []
    shoots = {target.shoot}
    while pool and len(used) < max_train:
        i = next((i for i, c in enumerate(pool) if c.shoot not in shoots), 0)
        c = pool.pop(i)
        report(0.15 + 0.55 * len(used) / max_train, f"Matching {c.shoot} / {c.name}")
        if serial(c) != sn or not Path(c.video).is_file() or not Path(c.calib).is_file():
            continue
        try:
            token = recording(c)
            if token in seen:
                continue
            source = load_rig(c.calib, LAYOUT)
            if geometry(source) != key:
                continue
            matches = selfcal.collect_matches(c.video, source, 3)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, cv2.error):
            continue
        seen.add(token)
        shoots.add(c.shoot)
        used.append(c.id)
        samples.append(matches)
    if len(samples) < 2:
        raise ValueError("Need two other usable clips from the same camera, plus this validation clip.")
    report(0.7, "Fitting shared lens parameters")
    model, fit = selfcal.solve(rig, _balanced(samples), lambda f, msg: report(0.7 + (f - 0.8), msg))
    report(0.93, "Checking alignment on the held-out clip")
    stats = validate(rig, model, held_out)
    data = dict(version=1, serial=sn, geometry=key, training=used, validation=target.id,
                cams=selfcal.corrections(model), stats={**stats, "fit_matches": fit["matches_used"]})
    if stats["accepted"]:
        report(0.98, "Saving validated profile")
        _write(PROFILE_DIR / f"{sn}-{key}.json", data)
    return data
