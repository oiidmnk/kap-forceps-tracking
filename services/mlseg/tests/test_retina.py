"""The shadow-free retina map on a made-up retina: vessels, a moving tool, a faint shadow, and a view that shifts."""
import cv2
import numpy as np
import pytest

from mlseg.retina import FEWEST, MISSES, SAME, SAMPLE_S, SIDE, RetinaMap


@pytest.fixture(scope="module")
def retina():
    rng = np.random.default_rng(0)
    img = np.full((SIDE, SIDE, 3), (25, 45, 140), np.uint8)
    for _ in range(90):
        p = rng.uniform(0, SIDE, 2) + np.cumsum(rng.normal(0, 28, (12, 2)), 0)
        cv2.polylines(img, [p.astype(np.int32)], False, (15, 20, int(rng.uniform(60, 100))), int(rng.integers(1, 5)))
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def frame(retina, shift=(0, 0), tool=None, shadow=None):
    x = cv2.warpAffine(retina, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (SIDE, SIDE), borderMode=cv2.BORDER_REFLECT)
    if shadow is not None:
        m = np.zeros((SIDE, SIDE), np.float32)
        cv2.circle(m, shadow, 25, 1, -1)
        x = (x * (1 - 0.12 * m[..., None])).astype(np.uint8)            # 12 % darker: hardly to be seen
    if tool is not None:
        cv2.rectangle(x, tool, (tool[0] + 90, tool[1] + 40), (60, 60, 60), -1)
    return x


def learnt(retina, n=FEWEST + 4):
    m, t = RetinaMap(), 0.0
    for i in range(n):
        out = m(frame(retina, (i % 3, 0), tool=(60 * (i % 10), 40 * (i % 12))), t, wait=True)
        t += SAMPLE_S
    return m, t, out


def test_nothing_before_there_is_a_map(retina):
    m = RetinaMap()
    assert all(m(frame(retina), i * SAMPLE_S, wait=True) is None for i in range(FEWEST))
    assert m(frame(retina), FEWEST * SAMPLE_S, wait=True) is not None


def test_a_faint_shadow_stands_out_and_the_vessels_go(retina):
    m, t, _ = learnt(retina)
    out = m(frame(retina, (5, 3), shadow=(400, 300)), t).astype(float)
    ring = out[200:260, 500:700]
    assert abs(np.median(ring) - SAME) < 6 and ring.std() < 8           # vessels alone vary by far more
    assert 20 < SAME - out[290:310, 390:410].mean() < 45                # 12 % of 254


def test_another_scene_ends_the_map(retina):
    m, t, _ = learnt(retina)
    other = np.zeros_like(retina)
    for i in range(MISSES + 1):
        assert m(other, t + i / 30) is None
    assert not m.ready


def test_a_clock_that_goes_back_and_a_reset(retina):
    m, t, out = learnt(retina)
    assert out is not None and m(frame(retina), 0.0) is None and not m.ready
    m, t, _ = learnt(retina)
    m.reset()
    assert m(frame(retina), t) is None
