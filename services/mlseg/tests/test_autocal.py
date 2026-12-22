"""The eye turned and shifted under the microscope: found again from made-up detections."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
from mlseg import autocal
from mlseg.autocal import HALF, Collector, Setup, solve

CAL = dict(light_rot_up=0.64, light_rot_clock=-0.451, light_depth_mm=1.73, light_aim_tilt=0.339, light_aim_clock=1.149,
           forceps_rot_up=0.688, forceps_rot_clock=-2.615, eye_radius_mm=12.05, camera_focal_r=3.06,
           camera_pp_r=[-0.047, 0.011], camera_center_mm=[-0.754, 0.304, -21.92])


def day(name, turned=False):
    """A calibration measured from a log, as the stream takes it for an eye circle of 440 px in the middle."""
    c = json.loads((Path(__file__).parents[3] / "config" / name).read_text())
    s = -1 if turned else 1                             # the recordings of December stand on their head
    x, y, z = c["camera_center_mm"]
    c["camera_center_mm"] = [s * x, s * y, z]
    c["camera_focal_r"], c["camera_pp_r"] = c["camera_focal_px"] / 440, [s * (p - 540) / 440 for p in c["camera_pp_px"]]
    for k in ("light_rot_clock", "forceps_rot_clock"):
        c[k] += np.pi if turned else 0
    return c


def frames(setup, n=200, noise=1.0, seed=0):
    """Tools where they were in the recordings, some 5 mm off the middle towards the light, 0.3-8 mm up."""
    rng, z = np.random.default_rng(seed), []
    side = np.sign(setup.light[0])
    while len(z) < n:
        x, y, r = side * rng.normal(4, 1.7), -np.sign(setup.light[1]) * rng.normal(2, 1.7), 12.05 - rng.uniform(0.3, 8)
        if x * x + y * y < 0.8 * r * r:
            z.append([x, y, np.sqrt(r * r - x * x - y * y), *rng.uniform(-0.3, 0.3, 2)])
    z = np.array(z)
    o = setup.points(z)
    ok = (np.linalg.norm(o[:, 2:4] - HALF, axis=-1).max(1) < 0.95 * HALF)
    return (o + noise * rng.normal(size=o.shape))[ok], (12.05 - np.linalg.norm(z[:, :3], axis=1))[ok]


def test_unmoved_is_the_same_calibration():
    out = Setup(CAL).inputs(CAL)
    assert all(np.allclose(out[k], CAL[k], atol=1e-9) for k in CAL)


def test_from_one_day_to_another():
    """Start with November's calibration, detections as December's set-up gives them: light and trocar differ a little, too."""
    old, new = day("default_calibration.json"), day("calibration_2026_12_17.json", turned=True)
    o, height = frames(Setup(new))
    off = lambda c: np.abs(Setup(c).heights(o) - height)
    got, info = solve(old, list(o))
    assert got is not None and np.percentile(off(got), 90) < 0.65 * np.percentile(off(old), 90)
    assert np.median(off(got)) < 0.15 and info["halves_differ_mm"] < autocal.AGREE


def test_leaves_a_right_calibration_alone():
    o, height = frames(Setup(CAL))
    got, _ = solve(CAL, list(o))
    assert np.median(np.abs(Setup(got).heights(o) - height)) < 0.12


def test_some_wrong_shadows_do_not_matter():
    o, height = frames(Setup(CAL))
    odd = o.copy()
    odd[::4, [2, 3, 5]] += np.random.default_rng(1).normal(size=(len(o[::4]), 1, 2)) * 150
    got, _ = solve(CAL, list(odd))
    assert got is not None and np.median(np.abs(Setup(got).heights(o) - height)) < 0.12


def test_refuses_what_does_not_fit_together():
    o, _ = frames(Setup(CAL))
    odd, junk = o.copy(), o.copy()
    odd[100:, [2, 3, 5]] += [0, 120]                        # from some moment on another shadow is taken for the tool's
    got, info = solve(CAL, list(odd))
    assert got is None and info["halves_differ_mm"] > autocal.AGREE
    junk[:, 2:] = np.random.default_rng(1).uniform(100, 980, junk[:, 2:].shape)
    assert solve(CAL, list(junk))[0] is None
    assert solve(CAL, list(o[:20]))[0] is None              # too few


def test_collects_different_clear_frames_and_forgets_them():
    o, _ = frames(Setup(CAL), 300)
    c, sure = Collector(), np.full(6, 0.9)
    assert not c.add(o[0], np.r_[0.4, sure[1:]], 0.0)       # a tip not clear
    assert [c.add(o[0], sure, t / 30) for t in range(6)] == [True] * 3 + [False] * 3       # always the same view
    for i, p in enumerate(o):
        c.add(p, sure, 1 + i / 30)
    got = c.due(12.0)
    assert len(got) >= autocal.FEWEST and c.due(12.1) is None    # not again at once
    c.add(o[1], sure, 200.0)
    assert c.frames(400.0) and len(c.frames(400.0)) < 5          # the old ones are gone
