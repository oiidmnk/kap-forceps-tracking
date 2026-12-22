"""Height tracker on made-up heatmaps: a known tool, its exact shadow, and the ways it may be hidden."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import mlseg.detector as md
from detector.pipeline import Detection
from mlseg.detector import MLDetector, MLToolPose
from mlseg.tracker import HALF, HeightTracker

CAL = dict(light_rot_up=0.64, light_rot_clock=-0.451, light_depth_mm=1.73, light_aim_tilt=0.339, light_aim_clock=1.149,
           forceps_rot_up=0.688, forceps_rot_clock=-2.615, eye_radius_mm=12.05, camera_focal_r=2.69,
           camera_pp_r=[-0.047, 0.011], camera_center_mm=[-0.754, 0.304, -21.92])
STEPS = [-2.5] * 5 + [1, 3, 5, 6, 7, 7, 7]
PARAMS = dict(edges=[0, .002, .005, .01, .02, .04, .08, .15, .25, .4, .6, .8, 1.01],
              tables=dict(tips=STEPS, jaws=STEPS, shaft=STEPS), cut=5.0)
TIPS = np.array([[500.0, 560.0], [500.0, 590.0]])


def scene(t: HeightTracker, depth: float, tips=True, jaws=True, shaft=True):
    """Heatmaps (logits) with the shadow of a tool `depth` mm back from the retina along the camera rays."""
    g, i = t.geo, int(round(depth * 20))
    P = g.along_ray(TIPS)[:, i]
    mid = P.mean(0)
    u = (mid - g.entry) / np.linalg.norm(mid - g.entry)
    p = np.full((10, 384, 384), 1e-4)
    yy, xx = np.mgrid[0:384, 0:384]

    def dot(ch, x, s=2.0):
        c = g.project(g.cast(x)) * 384 / 1080 - 0.5
        p[ch] = np.maximum(p[ch], 0.95 * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * s * s)))
    for k in (0, 1):
        if tips:
            dot(2 + k, P[k])
        if jaws:
            for s in np.linspace(0, 1, 40):
                dot(8 + k, P[k] + s * (mid - 1.9 * u - P[k]))
    if shaft:
        dot(5, mid - 2.15 * u)
    return torch.logit(torch.tensor(p, dtype=torch.float32).clamp(1e-5, 1 - 1e-5)), g.re - np.linalg.norm(mid)


def tracker():
    t = HeightTracker(PARAMS)
    t.calibrate(CAL)
    return t


def run(t, logits, n=20, t0=0.0):
    for f in range(n):
        out = t(logits, TIPS, t0 + f / 30)
    return out


@pytest.mark.parametrize("depth", [0.5, 3.0, 8.0])
def test_finds_the_height(depth):
    t = tracker()
    logits, height = scene(t, depth)
    got = run(t, logits)
    assert got is not None and abs(got.height - height) < 0.15


def test_hidden_tips_do_not_matter():
    t = tracker()
    logits, height = scene(t, 4.0, tips=False)
    got = run(t, logits)
    assert got is not None and abs(got.height - height) < 0.2


def test_no_shadow_no_height():
    t = tracker()
    logits, _ = scene(t, 4.0, tips=False, jaws=False, shaft=False)
    assert run(t, logits, 60) is None


def test_a_lost_shadow_ends_the_height_soon():
    t = tracker()
    assert run(t, scene(t, 4.0)[0]) is not None
    empty, _ = scene(t, 4.0, tips=False, jaws=False, shaft=False)
    assert run(t, empty, 30, 20 / 30) is None


def test_the_shadow_it_reports_gives_the_same_height_in_the_stream():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[2] / "stream"))
    import tool_positions as tp
    t = tracker()
    logits, height = scene(t, 5.0)
    got = run(t, logits)
    p = tp.compute_tool_positions(**{k: CAL[k] for k in CAL}, jaw_length_mm=1.9, eye_center_px=(HALF, HALF), eye_radius_px=HALF,
                                  left_tip_px=tuple(TIPS[0]), right_tip_px=tuple(TIPS[1]),
                                  left_shadow_px=tuple(got.shadow[0]), right_shadow_px=tuple(got.shadow[1]))
    mid = (np.array(p["left_tip_forceps"]) + p["right_tip_forceps"]) / 2 * 12.05
    assert abs(12.05 - np.linalg.norm(mid) - got.height) < 0.02
    assert abs(got.height - height) < 0.15


class Net:
    logits = None


def detector(monkeypatch, logits=None):
    det = MLDetector.__new__(MLDetector)
    det.roi, det.picker = (540.0, 540.0, 540.0), object()
    det.tracker, det.tracker_seg, det.tracker_on = HeightTracker(PARAMS), Net(), False
    det._calibration = det._calibrated = None
    det._tracker_state = ""
    clock = [0.0]
    monkeypatch.setattr(md.time, "monotonic", lambda: clock[0])
    return det, clock


def test_off_by_default_and_only_with_the_calibration_of_this_circle(monkeypatch):
    det, _ = detector(monkeypatch)
    det.set_calibration(CAL, det.roi)
    assert not det._tracker_ready()                         # not switched on
    det.set_tracker(True)
    assert det._tracker_ready()
    det.roi = (500.0, 540.0, 540.0)                         # new circle: the old calibration does not fit it
    assert not det._tracker_ready() and "calibration" in det.tracker_status()["state"]
    det.set_calibration({**CAL, "camera_focal_r": None}, det.roi)
    assert not det._tracker_ready() and "perspective" in det.tracker_status()["state"]
    det.set_tracker(False)
    assert det.tracker_status() == {"available": True, "enabled": False, "state": "off"}


def test_no_height_rather_than_the_picked_shadow(monkeypatch):
    det, clock = detector(monkeypatch)
    det.set_calibration(CAL, det.roi)
    det.set_tracker(True)
    assert det._tracker_ready()
    forceps = MLToolPose(True, "", *map(tuple, TIPS))
    shadow = MLToolPose(True, "", (400.0, 640.0), (400.0, 670.0))    # away from the light, as it must be
    for logits, ok in ((scene(det.tracker, 4.0)[0], True), (scene(det.tracker, 4.0, False, False, False)[0], False)):
        det.tracker_seg.logits = logits[None]
        for _ in range(40):
            clock[0] += 1 / 30
            out = det._track(forceps, shadow, 1080)
        assert out.ok is ok
    pts = Detection(forceps, MLToolPose(True, "tracked", (1.0, 2.0), (3.0, 4.0))).orchestrator_points()
    assert pts["shadow_on_retina"] is True


def test_upside_down_image_is_left_to_the_orchestrators_check(monkeypatch):
    det, clock = detector(monkeypatch)
    det.set_calibration(CAL, det.roi)
    det.set_tracker(True)
    det._tracker_ready()
    light = det.tracker.geo.project(det.tracker.geo.light_entry)
    toward = (light - TIPS.mean(0)) / np.linalg.norm(light - TIPS.mean(0)) * 150
    shadow = MLToolPose(True, "", *map(tuple, TIPS + toward))
    det.tracker_seg.logits = scene(det.tracker, 4.0)[0][None]
    for _ in range(40):
        clock[0] += 1 / 30
        out = det._track(MLToolPose(True, "", *map(tuple, TIPS)), shadow, 1080)
    assert out is shadow and "upside down" in det.tracker_status()["state"]
