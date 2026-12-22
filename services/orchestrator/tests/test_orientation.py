"""An image that is upside down for the calibration must not give a 3D."""
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from orchestrator.app import OrientationCheck, create_app

CALIBRATION = json.loads((Path(__file__).resolve().parents[3] / "config/default_calibration.json").read_text())
CIRCLE = {"circle": {"cx": 540, "cy": 540, "r": 500}, "normalized_size": 1080}
# instruments from the upper left, light upper right: the shadow falls down and to the left
RIGHT_WAY = {"left_tip_px": [500, 480], "right_tip_px": [500, 510], "left_shadow_px": [400, 560], "right_shadow_px": [400, 590]}
TURNED = {k: [1080 - x, 1080 - y] for k, (x, y) in RIGHT_WAY.items()}
ROD = {"rod_a_px": [500, 500], "rod_a_shadow_px": [450, 550], "rod_b_px": [560, 500], "rod_b_shadow_px": [510, 550]}


def make(tmp_path):
    (tmp_path / "default.json").write_text(json.dumps(CALIBRATION))
    published = []

    async def stream(request):
        if request.method == "GET":
            return httpx.Response(200, json={"inputs": published[-1]})
        published.append(json.loads(request.content))
        return httpx.Response(200, json={"error": None})

    async def detector(_request):
        return httpx.Response(200, json=CIRCLE)

    app = create_app(calibration_path=tmp_path / "cal.json", default_calibration_source=tmp_path / "default.json",
                     segmentation_url="http://detector.test", stream_url="http://stream.test",
                     segmentation_transport=httpx.MockTransport(detector), stream_transport=httpx.MockTransport(stream))
    client = TestClient(app)
    return (lambda points: client.post("/api/manual-points", json=points)), published


def test_the_right_way_round_passes(tmp_path):
    push, published = make(tmp_path)
    assert all(push(RIGHT_WAY).status_code == 200 for _ in range(60)) and len(published) == 60


def test_upside_down_stops_the_3d_and_says_why(tmp_path):
    push, published = make(tmp_path)
    codes = [push(TURNED).status_code for _ in range(OrientationCheck.LEAST + 10)]
    assert codes[-1] == 409 and len(published) == OrientationCheck.LEAST - 1
    reply = push(TURNED)
    assert "upside down" in reply.json()["detail"] and len(reply.json()["detail"]) <= 200    # the viewer shows 200
    assert push(ROD).status_code == 409                             # nor the rod
    for _ in range(OrientationCheck.KEEP):                          # turned the right way round: it goes on
        last = push(RIGHT_WAY)
    assert last.status_code == 200


def test_a_shadow_at_the_tip_says_nothing(tmp_path):
    push, _ = make(tmp_path)
    close = {**TURNED, "left_shadow_px": [585, 595], "right_shadow_px": [585, 565]}
    assert all(push(close).status_code == 200 for _ in range(60))


def test_calibration_for_the_height_tracker(tmp_path):
    """The same numbers the stream gets, with the eye circle they belong to."""
    push, published = make(tmp_path)
    push(RIGHT_WAY)
    got = push.__closure__[0].cell_contents.get("/api/stream-calibration").json()
    assert got["circle"] == CIRCLE["circle"]
    assert all(published[-1][k] == v for k, v in got["inputs"].items()) and got["inputs"]["camera_focal_r"] > 0


def test_computed_shadows_are_marked_for_the_stream(tmp_path):
    push, published = make(tmp_path)
    push({**RIGHT_WAY, "shadow_on_retina": True})
    assert published[-1]["shadow_on_retina"] is True
    push(ROD)                                                       # rod only: repeats the last forceps as it was
    assert published[-1]["shadow_on_retina"] is True
    push(RIGHT_WAY)
    assert "shadow_on_retina" not in published[-1]


def test_the_eye_found_by_the_tracker_reaches_the_stream_and_ends_with_its_calibration(tmp_path):
    push, published = make(tmp_path)
    client = push.__closure__[0].cell_contents
    now = client.get("/api/stream-calibration").json()
    assert now["fitted"] is None
    fit = {"base": now["inputs"], "circle": now["circle"], "inputs": {**now["inputs"], "camera_center_mm": [0.5, 0.2, -21.9], "eye_radius_mm": 99}}
    url = "/api/stream-calibration/eye"
    assert client.put(url, json=fit).status_code == 200
    push(RIGHT_WAY)
    assert published[-1]["camera_center_mm"] == [0.5, 0.2, -21.9] and published[-1]["eye_radius_mm"] == CALIBRATION["eye_radius_mm"]
    got = client.get("/api/stream-calibration").json()
    assert got["inputs"] == now["inputs"] and got["fitted"]["camera_center_mm"] == [0.5, 0.2, -21.9]
    assert client.put(url, json={**fit, "circle": {"cx": 1, "cy": 2, "r": 3}}).status_code == 409
    assert client.put(url, json={**fit, "inputs": {**fit["inputs"], "camera_pp_r": [0.1]}}).status_code == 400
    client.put("/api/calibration", json={**client.get("/api/calibration").json(), "light_depth_mm": 2.0})
    push(RIGHT_WAY)                                                 # another calibration: the fit no longer counts
    assert published[-1]["camera_center_mm"] == CALIBRATION["camera_center_mm"]
    client.put("/api/calibration", json=CALIBRATION)
    client.put(url, json=None)                                      # tracker off
    assert client.get("/api/stream-calibration").json()["fitted"] is None
