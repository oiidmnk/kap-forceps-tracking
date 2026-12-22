import numpy as np

from mlseg.data import drop_merged


def frame(jaws, shadows, state=(1, 1, 1, 1, 1, 1)):
    pts = np.zeros((6, 2), np.float32)
    pts[1, 0], pts[2:4], pts[3, 0] = jaws, (300, 300), 300 + shadows
    return pts, np.array(state, np.int8)


def test_both_shadow_tips_on_one_spot_of_an_open_forceps_are_not_taught():
    pts, state = frame(jaws=30, shadows=2)
    out = drop_merged(pts, state)[1]
    assert out.tolist() == [1, 1, -1, -1, 1, 1]
    assert state.tolist() == [1] * 6                        # the caller's array is left alone


def test_both_jaws_on_one_spot_with_their_shadows_apart_are_not_taught():
    assert drop_merged(*frame(jaws=3, shadows=30))[1].tolist() == [-1, -1, 1, 1, 1, 1]


def test_possible_shadow_pairs_stay():
    for jaws, shadows in ((30, 24), (30, 60), (5, 1)):      # a bit narrower, enlarged, closed jaws
        assert drop_merged(*frame(jaws, shadows))[1].tolist() == [1] * 6
    absent = (1, 1, 0, 0, 1, 0)
    assert drop_merged(*frame(30, 0, absent))[1].tolist() == list(absent)
