import json

import httpx
import pytest
from fastapi.testclient import TestClient

from orchestrator.app import create_app

CALIBRATION = {"light_rot_up": .4, "light_rot_clock": 4.3, "light_depth_mm": 12,
               "forceps_rot_up": .8, "forceps_rot_clock": 1.5,
               "eye_center_px": [95, 95], "eye_radius_px": 210,
               "eye_radius_mm": 24, "jaw_length_mm": 3}
POINTS = {"left_tip_px": [100, 100], "right_tip_px": [110, 100],
          "left_shadow_px": [120, 100], "right_shadow_px": [130, 100]}
SWAPPED = {**POINTS, "left_shadow_px": POINTS["right_shadow_px"], "right_shadow_px": POINTS["left_shadow_px"]}


def push(tmp_path, validate, payload):
    default = tmp_path / "default.json"
    default.write_text(json.dumps(CALIBRATION))
    published = []

    async def handler(request):
        if request.url.path == "/validate":
            return validate(json.loads(request.content))
        published.append(json.loads(request.content))
        return httpx.Response(200, json={"error": None, "positions": {}})

    client = TestClient(create_app(calibration_path=tmp_path / "cal.json", default_calibration_source=default,
                                  stream_url="http://stream.test", stream_transport=httpx.MockTransport(handler)))
    return client.post("/api/manual-points", json=payload), published


@pytest.mark.parametrize("results,expected", [
    ([{"valid": True, "implausible": None}, {"valid": True, "implausible": None}], 0),   # both fine: the preferred one
    ([{"valid": True, "implausible": "rays miss"}, {"valid": True, "implausible": None}], 1),
    ([{"valid": False}, {"valid": True, "implausible": "rays miss"}], 1),
    ([{"valid": False}, {"valid": False}], 0),
])
def test_first_plausible_candidate_is_published(tmp_path, results, expected):
    def validate(data):
        assert [c["left_shadow_px"] for c in data["candidates"]] == [POINTS["left_shadow_px"], SWAPPED["left_shadow_px"]]
        assert data["candidates"][0]["eye_radius_px"] == 210           # calibration merged in
        return httpx.Response(200, json={"results": results})

    response, published = push(tmp_path, validate, {"candidates": [POINTS, SWAPPED]})
    assert response.status_code == 200
    chosen = [POINTS, SWAPPED][expected]
    assert response.json()["selected"] == expected and response.json()["predicted_points"] == chosen
    assert len(published) == 1 and published[0]["left_shadow_px"] == chosen["left_shadow_px"]


def test_stream_without_validation_keeps_the_first_candidate(tmp_path):
    response, published = push(tmp_path, lambda data: httpx.Response(404), {"candidates": [POINTS, SWAPPED]})
    assert response.status_code == 200 and response.json()["selected"] == 0
    assert published[0]["left_shadow_px"] == POINTS["left_shadow_px"]


def test_plain_points_are_not_validated(tmp_path):
    def validate(data):
        raise AssertionError("single hypothesis needs no validation")

    response, published = push(tmp_path, validate, POINTS)
    assert response.status_code == 200 and response.json()["selected"] == 0 and len(published) == 1


def test_bad_candidate_list_is_rejected(tmp_path):
    response, published = push(tmp_path, None, {"candidates": []})
    assert response.status_code == 400 and not published
