import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tool_positions import (  # noqa: E402
    reconstruct_tip_from_shadow,
    reconstruct_tip_perspective,
    tip_plausibility,
)

LIGHT, CENTER, RADIUS = (0, 0, -.5), (50, 50), 50


def ortho(tip_px, shadow_px):
    tip = reconstruct_tip_from_shadow(LIGHT, tip_px, shadow_px, CENTER, RADIUS)
    return tip, tip_plausibility(LIGHT, tip, tip_px, shadow_px, CENTER, RADIUS)


def test_tip_between_light_and_retina():
    tip, (residual, reason) = ortho((62.5, 50), (75, 50))
    assert tip[0] == pytest.approx(.25)
    assert tip[2] == pytest.approx((math.sqrt(.75) - .5) / 2)
    assert residual == pytest.approx(0, abs=1e-6) and reason is None


def test_flags_tip_outside_the_eye_or_behind_the_light():
    _, (_, reason) = ortho((90, 50), (75, 50))            # beyond its shadow: behind the retina
    assert "outside the eye" in reason
    _, (_, reason) = ortho((47.5, 50), (75, 50))          # on the far side of the light
    assert "between" in reason


def test_flags_rays_that_miss_each_other():
    _, (residual, reason) = ortho((62.5, 65), (75, 50))
    assert residual == pytest.approx(15) and "miss" in reason


CAMERA = dict(camera_center=(-.06, .03, -1.82), focal_r=3.0, pp_r=(-.15, -.03))


def to_px(p):
    rel = [a - b for a, b in zip(p, CAMERA["camera_center"])]
    return tuple(CENTER[i] + RADIUS * (CAMERA["focal_r"] * rel[i] / rel[2] + CAMERA["pp_r"][i]) for i in (0, 1))


def on_retina(tip, light):
    d = [a - b for a, b in zip(tip, light)]
    n = math.sqrt(sum(c * c for c in d))
    d = [c / n for c in d]
    b = sum(a * c for a, c in zip(d, light))
    t = -b + math.sqrt(b * b - (sum(c * c for c in light) - 1))
    return tuple(a + t * c for a, c in zip(light, d))


def perspective(light, tip_px, shadow_px):
    tip = reconstruct_tip_perspective(light, tip_px, shadow_px, CENTER, RADIUS, **CAMERA)
    return tip_plausibility(light, tip, tip_px, shadow_px, CENTER, RADIUS, 1.0, CAMERA["focal_r"], CAMERA["pp_r"],
                            CAMERA["camera_center"])


def test_perspective_measurement_is_plausible_and_the_other_pairing_is_not():
    light = (.5, -.3, -.6)
    left, right = (.1, -.2, .5), (.2, .25, .45)
    residual, reason = perspective(light, to_px(left), to_px(on_retina(left, light)))
    assert residual == pytest.approx(0, abs=1e-6) and reason is None
    residual, reason = perspective(light, to_px(left), to_px(on_retina(right, light)))
    assert residual > 2 and reason is not None
