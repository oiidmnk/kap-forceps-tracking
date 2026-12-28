"""The rod's shadow from the rod's length and the image (rodpose.py), on a drawn rod whose exact shadow is known."""
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("torch")
from mlseg.detector import MLDetector
from mlseg.rodpose import DENY, FEWEST, ROD as USUAL_ROD, UNKNOWN, RodPoser, _fits_beside, beside_rod, brightness
from mlseg.tracker import Geometry
from test_tracker import CAL

LONG = 2.9
ROD, BOTH, FIRST, NOTHING = np.full(2, 0.9), np.full(2, 0.9), np.array([0.9, 0.0]), np.zeros(2)
AWAY = np.array([[520.0, 60.0], [560.0, 60.0]])


def rod(g, x=0.0, tilt=0.4, up=3.0, turn=0.3):
    """-> its ends in space, `up` mm above the retina, tilted by `tilt` rad out of the image plane."""
    u = np.array([np.cos(tilt) * np.cos(turn), np.cos(tilt) * np.sin(turn), np.sin(tilt)])
    mid = np.array([x, 0.5, g.re - up])
    return np.array([mid - LONG / 2 * u, mid + LONG / 2 * u])


def see(g, pose):
    return g.project(pose), g.project(g.cast(pose))


def picture(ends, sh, cover=None):
    im = np.zeros((1080, 1080, 3), np.uint8)
    cv2.circle(im, (540, 540), 530, (40, 70, 200), -1)

    def line(p, col, w):                                # its round caps end at p
        u = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0]) * w / 2
        cv2.line(im, *(tuple(int(v) for v in np.round(q)) for q in (p[0] + u, p[1] - u)), col, w)
    line(sh, (24, 42, 120), 40)
    line(ends, (10, 5, 220), 34)
    if cover is not None:
        cv2.circle(im, tuple(int(v) for v in cover), 45, (120, 120, 120), -1)       # metal
    return im


@pytest.fixture
def known():
    """A poser that has learnt the length, and the time."""
    g, p = Geometry(CAL), RodPoser()
    p.calibrate(g)
    for i in range(FEWEST + 5):
        ends, sh = see(g, rod(g, x=-1.0 + 0.03 * i))
        got = p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), i / 15)[1]
        assert worst(got, sh) < 5
    assert p.length == pytest.approx(LONG, abs=0.05)
    return g, p, (FEWEST + 5) / 15


def worst(got, sh):
    return np.linalg.norm(got - sh, axis=1).max()


def test_the_map_knows_shadow_metal_and_rod():
    g = Geometry(CAL)
    ends, sh = see(g, rod(g))
    at = lambda m, p: int(m[int(p[1] / 4), int(p[0] / 4)])
    m = brightness(picture(ends, sh, cover=(300, 700)))
    assert m.shape == (270, 270)
    assert at(m, sh.mean(0)) < 146 and at(m, (540, 900)) > 180
    assert at(m, ends.mean(0)) == at(m, (300, 700)) == at(m, (3, 3)) == UNKNOWN


@pytest.mark.parametrize("score", [FIRST, NOTHING])
def test_the_image_shows_what_the_network_misses(known, score):
    g, p, t = known
    for i in range(15):
        ends, sh = see(g, rod(g, x=0.05 + 0.04 * i, turn=0.3 + 0.02 * i))
        seen = np.array([sh[0], AWAY[0]]) if score is FIRST else AWAY
        e, got = p(ends, ROD, seen, score, False, lambda: picture(ends, sh), t + i / 15)
        assert got is not None and worst(got, sh) < 25 and worst(e, ends) < 5


def test_a_shadow_that_would_change_the_rods_length_is_not_its_own(known):
    g, p, t = known
    ends, sh = see(g, rod(g, x=0.1))
    ray = g.along_ray(ends)[1]
    other = g.project(g.cast(ray[np.argmin(np.abs(np.linalg.norm(ray, axis=1) - 5.0))][None]))[0]   # on the light's ray, much higher
    assert np.linalg.norm(other - sh[1]) > 60
    got = p(ends, ROD, np.array([sh[0], other]), np.array([0.9, 0.6]), True, lambda: picture(ends, sh), t)[1]
    assert got is None or worst(got, sh) < 25


def test_never_on_bright_retina():
    """The fault of the first version: other end not seen -> placed where there is no shadow at all."""
    g, p = Geometry(CAL), RodPoser()
    p.calibrate(g)
    p._lengths.extend([LONG] * FEWEST)
    ends, sh = see(g, rod(g, tilt=0.6))
    for i in range(20):
        got = p(ends, ROD, np.array([sh[0], AWAY[0]]), FIRST, False, lambda: picture(ends, sh), i / 15)[1]
        assert got is None or worst(got, sh) < 30


def test_a_covered_end_stays_where_it_was_only_while_the_other_does(known):
    g, p, t = known
    ends, sh = see(g, rod(g, x=0.05))
    p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t)
    half = np.array([ends[0] + 1, [100.0, 100.0]])
    e, got = p(half, FIRST, sh, BOTH, False, lambda: picture(ends, sh, cover=ends[1]), t + 0.1)
    assert worst(e, ends) < 3 and worst(got, sh) < 25
    e, got = p(half + 30, FIRST, sh, BOTH, False, lambda: picture(ends, sh), t + 0.2)
    assert e is None and np.allclose(got, sh)               # no pose any more, only what the network clearly sees
    assert p(half + 30, FIRST, sh, FIRST, False, lambda: picture(ends, sh), t + 0.3) == (None, None)


def test_a_covered_rod_end_does_not_move_a_shadow_that_lies_still(known):
    """Forceps over one rod end: the network puts it where the cover starts, 40 px short; the shadow is in full sight."""
    g, p, t = known
    ends, sh = see(g, rod(g, x=0.05))
    for i in range(5):
        p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t + i / 15)
    short = np.array([ends[0], ends[1] - 40 * (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])])
    for i in range(5, 60):
        e, got = p(short, np.array([0.99, 0.6]), sh, BOTH, False, lambda: picture(ends, sh, cover=ends[1]), t + i / 15)
        assert worst(e, ends) < 3 and worst(got, sh) < 3


def test_a_still_rod_does_not_tremble_and_a_moving_one_is_followed(known):
    g, p, t = known
    rng, out = np.random.default_rng(0), []
    ends, sh = see(g, rod(g, x=0.05))
    for i in range(60):
        out.append(p(ends + rng.normal(0, 1, (2, 2)), ROD, sh + rng.normal(0, 1, (2, 2)), BOTH, True, lambda: picture(ends, sh), t + i / 15)[1])
    assert np.std(out[20:], axis=0).max() < 0.5
    for speed in (0.01, 0.03, 0.1):
        for i in range(8):
            ends, sh = see(g, rod(g, x=0.05 + speed * i))
            e, got = p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t + 4 + speed * 100 + i / 15)
        assert worst(got, sh) < 5 and worst(e, ends) < 5


def test_the_shadow_moves_alone_when_the_rod_sinks_along_the_view(known):
    g, p, t = known
    for i in range(5):
        ends, sh = see(g, rod(g, x=0.05))
        p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t + i / 15)
    away = sh + 30                                      # the rod's image stays, the network sees the shadow elsewhere
    p._rest.shadow = away.copy()
    for i in range(5, 14):
        got = p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t + i / 15)[1]
    assert worst(got, sh) < 5


def test_a_shadow_end_that_was_only_computed_gives_way_when_it_is_seen(known):
    g, p, t = known
    ends, sh = see(g, rod(g, x=0.05))
    p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t)
    p._rest.shadow[1] += [15, -10]
    p._rest.known[1] = False
    p(ends, ROD, sh, FIRST, False, lambda: picture(ends, sh), t + 0.1)
    assert worst(p._rest.shadow, sh) > 9
    assert worst(p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t + 0.2)[1], sh) < 3


def test_what_is_seen_clearly_goes_before_what_is_remembered(known):
    g, p, t = known
    ends, sh = see(g, rod(g, x=0.05))
    p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t)
    p._rest.shadow[1] += [15, -13]
    assert p._rest.known == [True, True]
    assert worst(p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t + 0.1)[1], sh) < 3


def test_minutes_of_stillness_do_not_spoil_the_next_place(known, monkeypatch):
    """The correction learnt from two places only must stay harmless elsewhere (it grew to 77 px in 80 s)."""
    g, p, t = known
    rng = np.random.default_rng(0)
    ends, sh = see(g, rod(g, x=0.05))
    im = picture(ends, sh)
    light, strip = brightness(im), beside_rod(im, ends)     # the picture stays the same: looked at once, to save time
    monkeypatch.setattr("mlseg.rodpose.brightness", lambda _: light)
    monkeypatch.setattr("mlseg.rodpose.beside_rod", lambda *_: strip)
    for i in range(1200):
        p(ends + rng.normal(0, 0.5, (2, 2)), ROD, sh + rng.normal(0, 0.5, (2, 2)), BOTH, True, lambda: im, t + i / 15)
    monkeypatch.undo()
    corners = np.array([[-0.8, -0.8, 1], [0.8, -0.8, 1], [0.8, 0.8, 1], [-0.8, 0.8, 1]])
    assert np.abs(corners @ np.linalg.solve(p._A, p._B)).max() < 10
    for to in (dict(x=-1.5, turn=1.2), dict(x=-1.0, up=4.0, tilt=0.1), dict(x=0.0, up=6.0, tilt=0.6)):
        q = deepcopy(p)
        ends, sh = see(g, rod(g, **to))
        for i in range(15):
            got = q(ends, ROD, np.array([sh[0], AWAY[0]]), FIRST, False, lambda: picture(ends, sh), t + 80.1 + i / 15)[1]
        assert got is not None and worst(got, sh) < 15


def test_another_size_of_eye_forgets_the_length(known):
    g, p, _ = known
    p.calibrate(Geometry({**CAL, "eye_radius_mm": CAL.get("eye_radius_mm", 12.05) + 2}))
    assert not p._lengths and p.length == USUAL_ROD


def test_the_resting_place_is_forgotten_when_no_frames_come(known):
    g, p, t = known
    ends, sh = see(g, rod(g, x=0.05))
    p(ends, ROD, sh, BOTH, True, lambda: picture(ends, sh), t)
    p._rest.shadow += 25
    got = p(ends, ROD, sh, FIRST, False, lambda: picture(ends, sh), t + 600)[1]
    assert got is None or worst(got, sh) < 20


def test_it_works_from_the_first_frame_on():
    """The simulator's rod has a known length: no waiting for 30 clear views."""
    g, p = Geometry(CAL), RodPoser()
    p.calibrate(g)
    ends, sh = see(g, rod(g))
    for i in range(15):
        got = p(ends, ROD, np.array([sh[0], AWAY[0]]), FIRST, True, lambda: picture(ends, sh), i / 15)[1]
    assert not p._lengths and got is not None and worst(got, sh) < 15


@pytest.mark.parametrize("score, shown", [(BOTH, True), (FIRST, False)])
def test_a_covered_rod_end_does_not_hide_a_shadow_in_full_sight(known, score, shown):
    g, p, t = known
    ends, sh = see(g, rod(g, x=1.5, turn=1.2))              # moved meanwhile, one end now under the forceps
    got = p(np.array([ends[0], AWAY[0]]), FIRST, sh, score, False, lambda: picture(ends, sh, cover=ends[1]), t)
    assert got[0] is None and (np.allclose(got[1], sh) if shown else got[1] is None)


def test_without_a_known_length_everything_is_as_before():
    g, p, rng = Geometry(CAL), RodPoser(), np.random.default_rng(0)
    p.calibrate(g)
    p._lengths.extend([4.5] * DENY)                      # clear views of another rod than the simulator's
    ends, sh = see(g, rod(g))
    never = lambda: pytest.fail("no need to look at the image")
    assert p(ends, ROD, sh, BOTH, True, never, 0.0)[1] is sh
    assert p(ends, ROD, sh, BOTH, False, never, 0.1)[1] is None and p(ends, ROD, sh, FIRST, True, never, 0.2)[1] is None
    assert p(ends, FIRST, sh, BOTH, True, never, 0.2)[0] is None
    p._lengths.extend(rng.uniform(1, 6, 200))                                   # the geometry does not fit: lengths disagree
    assert p.length is None and p(ends, ROD, sh, BOTH, True, never, 0.3)[1] is sh


def test_a_new_view_forgets_all_and_a_new_eye_position_only_the_place(known):
    g, p, _ = known
    p.calibrate(g)
    assert p._belief is not None
    p.calibrate(Geometry(CAL))
    assert p._belief is None and p.length is not None
    p.reset()
    assert not p._lengths and p.length == USUAL_ROD


def test_the_detector_asks_it_only_with_the_trackers_geometry(known, monkeypatch):
    g, p, t = known
    det = MLDetector.__new__(MLDetector)
    det.rod_min, det.rod_shadow_min, det.rod_poser = 0.3, 0.2, p
    det.picker = SimpleNamespace(light=SimpleNamespace(off=lambda a, b: np.zeros(2)))
    ends, sh = see(g, rod(g, x=0.1))
    pts, score = np.concatenate([np.zeros((6, 2)), ends, [sh[1] + 4, sh[0]]]) / 1.5, np.full(10, 0.9)    # shadow ends the other way round
    score[8] = 0.1                                                              # and one of them weak
    work = cv2.resize(picture(ends, sh), (720, 720))
    assert det._rod(pts, score, lambda q: q, 1.5, True).shadow is None
    for i in range(10):
        monkeypatch.setattr("mlseg.detector.time.monotonic", lambda: t + i / 15)
        got = det._rod(pts, score, lambda q: q, 1.5, True, g, work)
    assert got.ok and worst(np.array(got.shadow) * 1.5, sh) < 25


def test_a_shadow_end_under_the_rod_is_where_the_strip_beside_it_stops():
    """Its axis lies almost on the rod's: only 6 px of the shadow show beside the rod, on one side."""
    ends = np.array([[436.0, 295.0], [318.0, 415.0]])
    u = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    side = np.array([-u[1], u[0]])
    sh = np.array([ends[0] - 100 * u, ends[0] + 80 * u]) + 9 * side
    places, dark = beside_rod(picture(ends, sh), ends)
    along, across = (places - ends[0]) @ u, (places - ends[0]) @ side
    assert not dark[across < 0].any()
    assert dark[(across > 0) & (along < 60)].all() and not dark[along > 85].any()
    short = np.array([sh[0], sh[1] - 35 * u])
    good, less = _fits_beside(np.array([sh, short]), places, dark)
    assert good > less + 0.9
