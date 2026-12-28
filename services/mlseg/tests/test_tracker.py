"""Height tracker on made-up heatmaps: a known tool, its exact shadow, and the ways it may be hidden."""
from types import SimpleNamespace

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


def test_fewer_frames_per_second_gather_the_same_evidence():
    """A slow computer sees every third frame; after the same time the tracker must be about as certain."""
    certain = []
    for every in (1, 3):
        t = tracker()
        logits, _ = scene(t, 4.0, tips=False, shaft=False)              # one clue only: certainty builds up slowly
        for f in range(0, 7, every):
            t(logits, TIPS, f / 30)
        z, k = t.q.sum(1), int(t.q.sum(1).argmax())
        certain.append(z[max(k - 10, 0):k + 11].sum())
    assert abs(certain[1] - certain[0]) < 0.01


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


NOTHING = np.zeros((8, 2)), np.zeros(8)


class Net:
    logits = None


def detector(monkeypatch, logits=None):
    det = MLDetector.__new__(MLDetector)
    det.roi, det.picker = (540.0, 540.0, 540.0), object()
    det.retina = det.rod_poser = None
    det.tracker, det.tracker_seg, det.tracker_on = HeightTracker(PARAMS), Net(), False
    det._calibration = det._calibrated = None
    det._turned = False
    det._collector, det._fitting, det._every_other, det.eye_fit, det._offset, det.shadow_hold_s = None, False, False, None, None, 0.5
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
    det.set_calibration(CAL, det.roi, CAL)                  # today's fit is there
    det.set_tracker(True)
    assert det._tracker_ready()
    forceps = MLToolPose(True, "", *map(tuple, TIPS))
    shadow = MLToolPose(True, "", (400.0, 640.0), (400.0, 670.0))    # away from the light, as it must be
    for logits, ok in ((scene(det.tracker, 4.0)[0], True), (scene(det.tracker, 4.0, False, False, False)[0], False)):
        det.tracker_seg.logits = logits[None]
        for _ in range(40):
            clock[0] += 1 / 30
            out = det._track(forceps, shadow, 1080, *NOTHING)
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
        out = det._track(MLToolPose(True, "", *map(tuple, TIPS)), shadow, 1080, *NOTHING)
    assert out is shadow and "upside down" in det.tracker_status()["state"]


def test_normal_rules_until_the_eye_is_found_then_the_tracker(monkeypatch):
    det, clock = detector(monkeypatch)
    used, ways = [], []

    class Seg(Net):
        min_score = 0.3

        def __init__(self, name):
            self.name = name

        def peaks(self, _frames, maps=None, turned=False):
            used.append(self.name)
            ways.append(turned)
            return tuple(np.zeros((1, *s)) for s in ((8, 2), (8,), (8, 3, 2), (8, 3)))

        def __call__(self, _frames):
            used.append(self.name + " collects")
            return np.zeros((1, 8, 2)), np.zeros((1, 8))
    det.seg, det.tracker_seg = Seg("normal"), Seg("tracker")
    det.set_calibration(CAL, det.roi)
    det.set_tracker(True)
    det._tracker_ready()
    det.tracker_seg.logits = scene(det.tracker, 4.0)[0][None]
    forceps, shadow = MLToolPose(True, "", *map(tuple, TIPS)), MLToolPose(True, "", (400.0, 640.0), (400.0, 670.0))
    det._picked_roi, det.shadow_min = det.roi, 0.1
    det._prepare = lambda f: (f, lambda p: p)
    det._picked = lambda *_a: [forceps, shadow]
    img = np.zeros((1080, 1080, 3), np.uint8)

    def go():
        for _ in range(40):
            clock[0] += 1 / 30
            out = det.detect(img, adapt=True)
        return out.shadow
    assert go() is shadow and "finding the eye" in det.tracker_status()["state"]
    assert used.count("normal") == 40 and used.count("tracker collects") == 20 and "tracker" not in used
    assert not any(ways)                                     # the normal rules see every image as it is
    ways.clear()
    det.set_calibration(CAL, det.roi, {**CAL})
    used.clear()
    assert go().reason == "tracked" and set(used) == {"tracker"}
    assert ways == [True, False] * 20                        # the tracker every other one turned by 180 deg


@pytest.mark.parametrize("upside_down", [False, True])
def test_the_rod_rule_does_not_wait_for_the_eye(monkeypatch, upside_down):
    det, clock = detector(monkeypatch)

    class Seg(Net):
        min_score = 0.3

        def peaks(self, _frames, maps=None, turned=False):
            return tuple(np.zeros((1, *s)) for s in ((10, 2), (10,), (10, 3, 2), (10, 3)))

        def __call__(self, _frames):
            return np.zeros((1, 10, 2)), np.zeros((1, 10))
    det.seg, det.tracker_seg, det.rod_poser = Seg(), Seg(), SimpleNamespace(reset=lambda: None)
    det._upside_down, det._picked_roi, det.shadow_min = False, det.roi, 0.1
    det.set_calibration(CAL, det.roi)                       # stored, of another day; no fit yet
    det.set_tracker(True)
    det._prepare = lambda f: (f, lambda p: p)
    det._picked = lambda *_a: [MLToolPose(True, "", *map(tuple, TIPS)), MLToolPose(True, "", (400.0, 640.0), (400.0, 670.0))]
    monkeypatch.setattr(det.tracker, "upside_down", lambda *_a: upside_down)
    given = []
    monkeypatch.setattr(det, "_rod", lambda pts, score, back, u, adapt, geo, work: given.append(geo))
    clock[0] += 1 / 30
    det.detect(np.zeros((1080, 1080, 3), np.uint8), adapt=True)
    assert given == [None if upside_down else det.tracker.geo] and det.tracker.geo is not None
    det.detect(np.zeros((1080, 1080, 3), np.uint8))          # a single image: no past, no rule
    assert given[1] is None


def test_the_fit_belongs_to_its_calibration(monkeypatch):
    det, clock = detector(monkeypatch)
    det.set_calibration(CAL, det.roi)
    det.set_tracker(True)
    det._tracker_ready()
    monkeypatch.setattr(md.autocal.Collector, "due", lambda self, now: [1])
    monkeypatch.setattr(md.autocal, "solve", lambda base, frames: ({**base, "light_rot_up": 0.7}, {}))
    det._learn_eye(*NOTHING, wait=True)
    assert det.eye_fit["base"] == CAL and det.eye_fit["circle"] == det.roi and det.eye_fit["inputs"]["light_rot_up"] == 0.7
    det.set_calibration({**CAL, "light_depth_mm": 2.0}, det.roi)
    det._tracker_ready()
    assert det.eye_fit is None                              # another calibration: found again from scratch
    det._learn_eye(*NOTHING, wait=True)
    det.set_tracker(False)
    assert det.eye_fit is None


def test_the_fit_goes_to_the_orchestrator_and_comes_back(monkeypatch):
    """The two real services' code against each other: what the stream gets is what the tracker uses."""
    pytest.importorskip("fastapi")
    import sys
    import time
    from pathlib import Path
    import httpx
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from orchestrator.app import create_app
    from mlseg import service
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    circle = {"cx": 540.0, "cy": 540.0, "r": 540.0}
    detector_api = httpx.MockTransport(lambda _r: httpx.Response(200, json={"circle": circle, "normalized_size": 1080}))
    app = create_app(calibration_path=tmp / "c.json", segmentation_url="http://d.test", stream_url="http://s.test",
                     default_calibration_source=Path(__file__).parents[3] / "config/default_calibration.json",
                     segmentation_transport=detector_api, detector_state_path=tmp / "state.json")
    monkeypatch.setattr(service.httpx, "Client", lambda timeout: TestClient(app))
    det, _ = detector(monkeypatch)
    det.set_tracker(True)
    service.follow_calibration(det, "http://testserver", every_s=0.02)

    def until(done):
        for _ in range(200):
            if done():
                return True
            time.sleep(0.02)
    assert until(lambda: det._calibration is not None) and det._tracker_ready()
    base, seen, fitted = det._calibration
    assert seen == tuple(det.roi) and fitted is None
    det.eye_fit = {"base": base, "circle": seen, "inputs": {**base, "light_rot_up": 0.7}}
    assert until(lambda: det._calibration[2] is not None) and det._calibration[2]["light_rot_up"] == 0.7
    assert det._tracker_ready() and det.eye_fit is not None         # its own answer does not start it over
    det.set_tracker(False)
    assert until(lambda: app.state.eye_fit is None)                 # off: the stream has the saved calibration again


# -- weights with 14 heatmaps: sides of the shaft's shadow, front corners of the shaft -------
MORE = dict(PARAMS, corner_edges=[0, 1, 3, 6, 10, 1e9], tables=dict(PARAMS["tables"], sides=STEPS, corners=[6, 4, 2, 0, -2.5]))


def scene14(t, depth, sides=True, corners=True, **shadow):
    logits, height = scene(t, depth, **shadow)
    g, mid = t.geo, t.geo.along_ray(TIPS)[:, int(round(depth * 20))].mean(0)
    unit = lambda v: v / np.linalg.norm(v)
    u = unit(mid - g.entry)
    yy, xx = np.mgrid[0:384, 0:384]
    p = np.full((4, 384, 384), 1e-4)
    for k, s in enumerate((-1, 1)):
        at = [g.cast(mid - b * u + s * 0.28 * unit(np.cross(u, mid - g.light))) for b in np.linspace(2, 8, 60)] if sides else []
        front = [mid - 2.0 * u + s * 0.27 * unit(np.cross(u, mid - g.cam))] if corners else []
        for ch, places in ((k, at), (2 + k, front)):
            for x in places:
                c = g.project(x) * 384 / 1080 - 0.5
                p[ch] = np.maximum(p[ch], 0.95 * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / 8))
    more = torch.logit(torch.tensor(p, dtype=torch.float32).clamp(1e-5, 1 - 1e-5))
    return torch.cat([logits, more]), height


def tracker14():
    t = HeightTracker(MORE)
    t.calibrate(CAL)
    return t


HIDDEN = dict(tips=False, jaws=False, shaft=False)


@pytest.mark.parametrize("depth", [2.0, 5.0, 8.0])
def test_the_sides_of_the_shafts_shadow_and_its_corners_point_to_the_height(depth):
    for only in ("sides", "corners"):
        t = tracker14()
        t.shaft = np.zeros(12)                              # this clue alone
        setattr(t, "corners" if only == "sides" else "sides", np.zeros(12))
        shaft = sum(t._scores(scene14(t, depth, **HIDDEN)[0], TIPS)[3:])
        best = np.flatnonzero(shaft > shaft.max() - 0.01) / 20
        assert best.min() - 0.1 <= depth <= best.max() + 0.1 and shaft.max() - np.median(shaft) > 3
        assert best.max() - best.min() < 2.2
    t = tracker14()
    logits, height = scene14(t, depth, **HIDDEN)
    assert run(t, logits, 40) is None                       # these two against three hidden ones: not enough to show it
    t.cut = -20.0
    got = run(t, logits, 40)
    assert got is not None and abs(got.height - height) < 1.0


def test_weights_without_the_new_heatmaps_work_as_before():
    old, new = tracker(), tracker14()
    logits, _ = scene(old, 4.0)
    a = old._scores(logits, TIPS)
    b = new._scores(torch.cat([logits, torch.full((4, 384, 384), -12.0)]), TIPS)
    np.testing.assert_allclose(a[2], b[2], atol=1e-6)
    assert b[3].max() <= a[3].max()                          # nothing seen: no support from the new clues


def test_the_retina_map_goes_to_the_trackers_network_only():
    from mlseg.infer import Segmenter
    from mlseg.model import KeypointNet
    from mlseg.retina import SAME
    pytest.importorskip("timm")
    seg = Segmenter.__new__(Segmenter)
    seg.device, seg.size, seg.min_score, seg.amp, seg.wants_map = "cpu", 768, 0.3, False, True
    seen = []
    seg.model = lambda x: seen.append(x) or torch.zeros(len(x), 14, 384, 384)
    img = np.zeros((1080, 1080, 3), np.uint8)
    seg.peaks([img])
    seg.peaks([img], maps=[None])
    seg.peaks([img], maps=[np.full((768, 768), SAME - 40, np.uint8)])
    assert [x.shape[1] for x in seen] == [4] * 3
    assert [float(x[:, 3].mean()) for x in seen] == [0, 0, -1]
    assert KeypointNet(pretrained=False, n_in=4)(torch.zeros(1, 4, 64, 64)).shape == (1, 8, 32, 32)


def test_a_turned_image_gives_the_heatmaps_of_the_image_as_it_was():
    """Seen by a made-up network that marks heatmap px h at image px 2h, as the labels do: not half a px beside it."""
    from mlseg.infer import Segmenter
    seg = Segmenter.__new__(Segmenter)
    seg.device, seg.size, seg.amp, seg.wants_map = "cpu", 768, False, True
    seg.model = lambda x: x[:, :, ::2, ::2]
    rng = np.random.default_rng(0)
    img, m = rng.integers(0, 255, (768, 768, 3), np.uint8), rng.integers(0, 255, (768, 768), np.uint8)
    a, b = (seg._logits([img], [m], turned=t) for t in (False, True))
    assert torch.equal(a[..., :-1, :-1], b[..., :-1, :-1])


def test_the_guiding_clues_alone_never_show_a_height():
    """Corners and sides say something about the depth, but too little to be trusted on their own."""
    for guides, shown in (((), True), (("sides", "corners"), False)):
        t = HeightTracker(dict(MORE, guides=guides, cut=3.0, tables={**{k: [0] * 5 + STEPS[5:] for k in ("tips", "jaws", "shaft", "sides")},
                                                                             "corners": [6, 4, 2, 0, -2.5]}))
        t.calibrate(CAL)
        logits, _ = scene14(t, 5.0, **HIDDEN)
        assert (run(t, logits, 60) is not None) is shown
