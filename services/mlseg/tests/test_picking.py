"""Choosing the tips among the heatmap peaks (no checkpoint needed)."""
import numpy as np
import pytest

from mlseg.picking import Picker, pick

# A tool pointing to -x: junction right of the tips, the left jaw below (image y down) the right one, jaws open
# across the tool. The light throws the shadows 150 px right / 100 px up, 1.15 x enlarged.
JUNCTION = (600.0, 600.0)
LEFT, RIGHT = (500.0, 620.0), (500.0, 580.0)
SH_LEFT, SH_RIGHT = (650.0, 523.0), (650.0, 477.0)


def ch(*peaks):
    """peaks (xy, score) of one channel -> (xy [K,2], score [K])"""
    return np.array([p for p, _ in peaks], float).reshape(-1, 2), np.array([s for _, s in peaks], float)


def near(p, q, tol=3.0):
    return p is not None and np.hypot(p[0] - q[0], p[1] - q[1]) <= tol


TIPS = (*ch((LEFT, 0.95)), *ch((RIGHT, 0.95)))


def test_clear_peaks_stay():
    got = Picker()(TIPS, (*ch((SH_LEFT, 0.9)), *ch((SH_RIGHT, 0.9))), JUNCTION)
    assert [near(p, q) for p, q in zip(got.xy, (LEFT, RIGHT, SH_LEFT, SH_RIGHT))] == [True] * 4
    assert got.inferred == () and got.residual < 2 and abs(got.kappa - 1.15) < 0.05


def test_both_channels_on_one_shadow_the_second_peak_is_the_other():
    # the left channel prefers the right jaw's shadow; the left jaw's shadow is only its second peak
    shadows = (*ch((SH_RIGHT, 0.6), (SH_LEFT, 0.4)), *ch((SH_RIGHT, 0.5)))
    got = Picker()(TIPS, shadows, JUNCTION)
    assert near(got.xy[2], SH_LEFT) and near(got.xy[3], SH_RIGHT) and got.inferred == ()


def test_weak_shadow_peak_counts_where_the_jaws_say_it_is():
    shadows = (*ch((SH_RIGHT, 0.6), (SH_LEFT, 0.05)), *ch((SH_RIGHT, 0.5)))
    got = Picker()(TIPS, shadows, JUNCTION)
    assert near(got.xy[2], SH_LEFT) and got.inferred == ()
    elsewhere = (SH_LEFT[0] + 40, SH_LEFT[1] + 40)                  # ... but not anywhere else
    got = Picker()(TIPS, (*ch((SH_RIGHT, 0.6), (elsewhere, 0.05)), *ch((SH_RIGHT, 0.5))), JUNCTION)
    assert not near(got.xy[2], elsewhere)


def test_hidden_shadow_tip_is_placed_from_the_jaws():
    shadows = (*ch((SH_RIGHT, 0.8)), *ch((SH_RIGHT, 0.9)))          # one spot although the jaws are open
    got = Picker()(TIPS, shadows, JUNCTION)
    assert got.inferred == (2,) and near(got.xy[2], SH_LEFT) and near(got.xy[3], SH_RIGHT)
    got = Picker()(TIPS, (*ch(), *ch((SH_RIGHT, 0.9))), JUNCTION)   # the left channel saw nothing at all
    assert got.inferred == (2,) and near(got.xy[2], SH_LEFT)


def test_no_guess_for_jaws_that_open_along_the_tool():
    # one jaw above the other: their shadows may well fall on one spot
    tips = (*ch(((520.0, 600.0), 0.95)), *ch(((480.0, 600.0), 0.95)))
    got = Picker()(tips, (*ch((SH_RIGHT, 0.8)), *ch((SH_RIGHT, 0.9))), JUNCTION)
    assert got.inferred == () and near(got.xy[2], SH_RIGHT) and near(got.xy[3], SH_RIGHT)


def test_no_guess_from_an_uncertain_shadow():
    got = Picker()(TIPS, (*ch(), *ch((SH_RIGHT, 0.15))), JUNCTION)
    assert got.inferred == () and got.xy[2] is None and near(got.xy[3], SH_RIGHT)


def test_one_jaw_behind_the_other_is_placed_from_its_shadow():
    seen = (500.0, 600.0)
    tips = (*ch((seen, 0.95)), *ch((seen, 0.9)))
    sl, sr = (650.0, 500.0), (696.0, 500.0)                         # the right shadow is further back along the tool
    got = Picker()(tips, (*ch((sl, 0.9)), *ch((sr, 0.9))), JUNCTION)
    assert got.inferred == (1,) and near(got.xy[0], seen) and near(got.xy[1], (540.0, 600.0))
    assert near(got.xy[2], sl) and near(got.xy[3], sr)              # two shadows of one spot are kept apart
    got = Picker()(tips, (*ch((sl, 0.9)), *ch((sr, 0.9))))          # no junction: no idea which side is the tool
    assert got.inferred == () and near(got.xy[1], seen)


def test_closed_jaws_stay_closed():
    seen = (500.0, 600.0)
    got = Picker()((*ch((seen, 0.95)), *ch((seen, 0.9))), (*ch((SH_RIGHT, 0.9)), *ch((SH_RIGHT, 0.8))), JUNCTION)
    assert got.inferred == () and near(got.xy[0], seen) and near(got.xy[1], seen)
    assert near(got.xy[2], SH_RIGHT) and near(got.xy[3], SH_RIGHT)


def test_a_fading_tip_that_stays_is_kept():
    picker = Picker()
    shadows = (*ch((SH_LEFT, 0.9)), *ch((SH_RIGHT, 0.9)))
    faded = ((*ch((LEFT, 0.95)), *ch((RIGHT, 0.15))), (*ch((SH_LEFT, 0.07)), *ch((SH_RIGHT, 0.9))))
    fresh = Picker()(*faded, JUNCTION)
    assert fresh.xy[1] is None                                      # too weak without a history
    picker(TIPS, shadows, JUNCTION)
    got = picker(*faded, JUNCTION)
    assert near(got.xy[1], RIGHT) and near(got.xy[2], SH_LEFT) and got.inferred == ()


def test_memory_goes_stale():
    picker = Picker(patience=2)
    picker(TIPS, (*ch((SH_LEFT, 0.9)), *ch((SH_RIGHT, 0.9))), JUNCTION)
    for _ in range(3):
        picker((*ch(), *ch()), (*ch(), *ch()))
    got = picker((*ch((LEFT, 0.95)), *ch((RIGHT, 0.15))), (*ch(), *ch()), JUNCTION)
    assert got.xy[1] is None


def test_never_less_than_the_strongest_peaks():
    # the right channel's own peak on the left jaw passes the threshold, its peak on the right jaw does not
    a, b = (813.0, 474.0), (785.0, 476.0)
    tips = (*ch((a, 0.65), (b, 0.04)), *ch((a, 0.32), (b, 0.13)))
    got = Picker()(tips, (*ch(), *ch()), (784.0, 469.0), 0.8)
    assert got.xy[0] is not None and got.xy[1] is not None


def test_something_far_away_is_not_the_other_jaw():
    far = (LEFT[0] - 300, LEFT[1])
    got = Picker()((*ch((LEFT, 0.9)), *ch((LEFT, 0.6), (far, 0.5))), (*ch(), *ch()), JUNCTION)
    assert near(got.xy[0], LEFT) and near(got.xy[1], LEFT)


def test_left_is_left_of_the_heading():
    # the channels disagree with the junction: the junction wins when it is certain
    swapped = (*ch((RIGHT, 0.6), (LEFT, 0.5)), *ch((LEFT, 0.6), (RIGHT, 0.5)))
    got = pick(swapped, (*ch(), *ch()), JUNCTION, sure=True)
    assert near(got.xy[0], LEFT) and near(got.xy[1], RIGHT)
    got = pick(swapped, (*ch(), *ch()), JUNCTION, sure=False)
    assert near(got.xy[0], RIGHT) and near(got.xy[1], LEFT)


def test_peaks_of_a_heatmap():
    torch = pytest.importorskip("torch")
    from mlseg.model import peaks
    lg = torch.full((1, 2, 64, 64), -8.0)
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    for (x, y), top in (((20.0, 30.0), 4.0), ((45.0, 12.0), 0.0)):
        lg[0, 0] = torch.maximum(lg[0, 0], top - ((xx - x) ** 2 + (yy - y) ** 2) / 2)
    xy, sc = peaks(lg, k=3)
    assert xy.shape == (1, 2, 3, 2) and sc.shape == (1, 2, 3)
    assert torch.allclose(xy[0, 0, 0], torch.tensor([20.0, 30.0]), atol=0.2) and sc[0, 0, 0] > 0.95
    assert torch.allclose(xy[0, 0, 1], torch.tensor([45.0, 12.0]), atol=0.2) and abs(sc[0, 0, 1] - 0.5) < 0.01
    assert sc[0, 0, 2] < 0.01 and sc[0, 1].max() < 0.01
