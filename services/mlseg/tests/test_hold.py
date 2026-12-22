"""Holding a lost shadow, and augmentations that differ from epoch to epoch (no checkpoint needed)."""
import numpy as np
import pytest

pytest.importorskip("torch")
import mlseg.detector as md
from mlseg.data import PointDataset
from mlseg.detector import MLDetector, MLToolPose

LOST = MLToolPose(False, "tool not visible", None, None, None, {})


def pose(x, y, score=0.9):
    return MLToolPose(True, "", (x, y), (x, y + 30.0), None, {"left_tip": score, "right_tip": score})


@pytest.fixture
def det(monkeypatch):
    d = MLDetector.__new__(MLDetector)              # only the hold, no network
    d.shadow_hold_s, d._offset, d.roi, d.now = 0.5, None, (540, 540, 540), 0.0
    monkeypatch.setattr(md, "time", type("T", (), {"monotonic": staticmethod(lambda: d.now)}))
    return d


def test_a_lost_shadow_is_held_while_the_tool_stays(det):
    det._hold_shadow(pose(400, 500), pose(500, 450))
    det.now = 0.3
    held = det._hold_shadow(pose(405, 500), LOST)
    assert held.reason == "held" and held.left_tip == (505.0, 450.0)
    det.now = 0.6
    assert not det._hold_shadow(pose(405, 500), LOST).ok            # too long ago


def test_an_old_offset_does_not_follow_a_moving_tool(det):
    det._hold_shadow(pose(400, 500), pose(500, 450))
    det.now = 0.1
    assert not det._hold_shadow(pose(430, 500), LOST).ok            # it may have gone down: the offset is its height
    assert not det._hold_shadow(pose(400, 500), LOST).ok            # and is forgotten


def test_an_uncertain_shadow_is_not_held(det):
    det._hold_shadow(pose(400, 500), pose(500, 450))
    det._hold_shadow(pose(400, 500), pose(700, 450, score=0.12))
    assert not det._hold_shadow(pose(400, 500), LOST).ok


def test_nothing_is_held_outside_the_view(det):
    det._hold_shadow(pose(900, 500), pose(1055, 500))
    assert not det._hold_shadow(pose(910, 500), LOST).ok


def test_every_epoch_draws_other_augmentations():
    from torch.utils.data import DataLoader

    dl = DataLoader(PointDataset([("a", None, None, None)] * 4, Draw()), batch_size=2, num_workers=2, persistent_workers=True)
    seen = [float(v) for _ in range(6) for _, hm, _, _ in dl for v in hm.ravel()]
    assert len(set(seen)) == len(seen) == 24


class Draw:
    """Stands in for Aug: the first number the augmentation of this frame would draw."""

    def __call__(self, img, pts, rng, state, name):
        return np.zeros((2, 2, 3), np.uint8), np.array([rng.random()]), np.zeros(1), np.ones(1)
