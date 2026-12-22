"""Operator-facing orchestration API and Web UI."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .source import DEFAULT_PATH as DETECTOR_STATE_PATH
from .source import DetectorStore, add_source_routes


class RevalidatingStaticFiles(StaticFiles):
    """Static assets change with every deploy: make browsers revalidate (ETag) instead of reusing stale CSS/JS."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


CALIBRATION_KEYS = [
    "light_rot_up",
    "light_rot_clock",
    "light_depth_mm",
    "forceps_rot_up",
    "forceps_rot_clock",
    "eye_center_px",
    "eye_radius_px",
    "eye_radius_mm",
    "jaw_length_mm",
]

CAMERA_KEYS = ("camera_focal_r", "camera_pp_r", "camera_center_mm", "camera_distance")  # as the stream takes them

REQUIRED_CLASS_TO_INPUT = {
    "tip_left": "left_tip_px",
    "tip_right": "right_tip_px",
    "shadow_left": "left_shadow_px",
    "shadow_right": "right_shadow_px",
}

REQUIRED_CLASS_ID_TO_INPUT = {
    0: "left_tip_px",
    1: "right_tip_px",
    2: "left_shadow_px",
    3: "right_shadow_px",
}

# Optional free-floating rod: both end points and the shadow each one casts.
ROD_INPUT_KEYS = ["rod_a_px", "rod_a_shadow_px", "rod_b_px", "rod_b_shadow_px"]

DEFAULT_SEGMENTATION_URL = "http://segmentation:8000"
DEFAULT_STREAM_URL = "http://stream:8765"
DEFAULT_CALIBRATION_PATH = Path(os.getenv("ORCHESTRATOR_CALIBRATION_PATH", "/data/calibration.json"))
DEFAULT_CALIBRATION_SOURCE = Path(
    os.getenv("ORCHESTRATOR_DEFAULT_CALIBRATION", "/app/default_calibration.json")
)
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES = Jinja2Templates(directory=BASE_DIR / "templates")


class OrchestratorError(ValueError):
    """Raised for validation errors that should be shown to the operator."""


class CalibrationStore:
    def __init__(self, path: Path, default_source: Path | None = None) -> None:
        self.path = path
        self.default_source = default_source

    def load(self) -> dict[str, Any]:
        if self.path.is_file():
            return validate_calibration(read_json_object(self.path))
        if self.default_source is not None and self.default_source.is_file():
            calibration = validate_calibration(read_json_object(self.default_source))
            self.save(calibration)
            return calibration
        raise OrchestratorError(
            f"calibration file not found: {self.path}; default source not found: {self.default_source}"
        )

    def save(self, calibration: dict[str, Any]) -> dict[str, Any]:
        normalized = validate_calibration(calibration)
        atomic_write_json(self.path, normalized)
        return normalized


def read_json_object(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise OrchestratorError(f"{path} must contain a JSON object")
    return payload


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_name = temp_file.name
            json.dump(payload, temp_file, indent=2)
            temp_file.write("\n")
        os.replace(temp_name, path)
    except Exception:
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
        raise


def _as_vec2(value: Any, key: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise OrchestratorError(f"{key} must be [x, y]")
    return [float(value[0]), float(value[1])]


def validate_calibration(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise OrchestratorError("calibration must be a JSON object")
    missing = [key for key in CALIBRATION_KEYS if key not in payload]
    if missing:
        raise OrchestratorError("calibration missing keys: " + ", ".join(missing))

    calibration = {
        "light_rot_up": float(payload["light_rot_up"]),
        "light_rot_clock": float(payload["light_rot_clock"]),
        "light_depth_mm": float(payload["light_depth_mm"]),
        "forceps_rot_up": float(payload["forceps_rot_up"]),
        "forceps_rot_clock": float(payload["forceps_rot_clock"]),
        "eye_center_px": _as_vec2(payload["eye_center_px"], "eye_center_px"),
        "eye_radius_px": float(payload["eye_radius_px"]),
        "eye_radius_mm": float(payload["eye_radius_mm"]),
        "jaw_length_mm": float(payload["jaw_length_mm"]),
    }
    if calibration["eye_radius_px"] <= 0:
        raise OrchestratorError("eye_radius_px must be greater than 0")
    if calibration["eye_radius_mm"] <= 0:
        raise OrchestratorError("eye_radius_mm must be greater than 0")
    if calibration["jaw_length_mm"] <= 0:
        raise OrchestratorError("jaw_length_mm must be greater than 0")
    # Optional light aim (radians; 0 = straight at the eye centre).
    for key in ("light_aim_tilt", "light_aim_clock"):
        if payload.get(key) is not None:
            calibration[key] = float(payload[key])
    # Optional perspective camera (focal length / principal point in video px, centre in mm).
    if payload.get("camera_focal_px") is not None:
        calibration["camera_focal_px"] = float(payload["camera_focal_px"])
        if calibration["camera_focal_px"] <= 0:
            raise OrchestratorError("camera_focal_px must be greater than 0")
        calibration["camera_pp_px"] = _as_vec2(payload.get("camera_pp_px"), "camera_pp_px")
        center = payload.get("camera_center_mm")
        if not isinstance(center, (list, tuple)) or len(center) != 3:
            raise OrchestratorError("camera_center_mm must be [x, y, z]")
        calibration["camera_center_mm"] = [float(v) for v in center]
    # Optional eye roll: reference trocar line (lens-off view) and this session's roll against it, degrees.
    for key in ("trocar_line_deg", "eye_roll_deg"):
        if payload.get(key) is not None:
            calibration[key] = float(payload[key])
    # Optional on-axis pinhole this many eye radii from the eye centre (older rod calibrations); the stream turns it
    # into the perspective camera above, which wins when both are given.
    if payload.get("camera_distance") is not None:
        calibration["camera_distance"] = float(payload["camera_distance"])
        if calibration["camera_distance"] < 0:
            raise OrchestratorError("camera_distance must not be negative")
    return calibration


MAX_EYE_ROLL_DEG = 15.0


def trocar_line_deg(points: Any) -> float:
    """Angle of the line through the two trocar entry points in the lens-off view, degrees, y down.

    Measured from the left point to the right one, so it does not matter which trocar was clicked first. Scale and
    shift of the frame cancel out; only a rotation of the image would change it.
    """
    if not isinstance(points, (list, tuple)) or len(points) != 2:
        raise OrchestratorError("points must be two [x, y] trocar entry points")
    (x0, y0), (x1, y1) = sorted(_as_vec2(point, "points[]") for point in points)
    if math.hypot(x1 - x0, y1 - y0) < 20:
        raise OrchestratorError("the two trocar points are too close together")
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def stream_calibration(calibration: dict[str, Any], detector_config: dict[str, Any] | None) -> dict[str, Any]:
    """Saved calibration -> stream inputs.

    The session's eye roll turns both trocar clocks. The camera is saved in video px. The stream wants it relative to its eye circle, in the coordinates the tip and
    shadow points arrive in: the detector's normalised square when it crops to an eye circle, else video px. The
    circle cancels out, so a circle that is a few px off moves the crop but not the 3D.
    """
    out = {key: value for key, value in calibration.items()
           if key not in ("camera_focal_px", "camera_pp_px", "trocar_line_deg", "eye_roll_deg")}
    roll = math.radians(calibration.get("eye_roll_deg", 0.0))  # the light aim is relative to its trocar: turns along
    out["light_rot_clock"] = calibration["light_rot_clock"] + roll
    out["forceps_rot_clock"] = calibration["forceps_rot_clock"] + roll
    if "camera_focal_px" not in calibration:
        return out
    focal, (px, py) = calibration["camera_focal_px"], calibration["camera_pp_px"]
    circle = (detector_config or {}).get("circle")
    if circle:                                  # video px -> normalised square, as detector.pipeline.Detector.normalize
        side = max(2, int(round(2 * circle["r"])))
        x0, y0 = int(round(circle["cx"] - circle["r"])), int(round(circle["cy"] - circle["r"]))
        scale = float(detector_config["normalized_size"]) / side
        focal, px, py = focal * scale, (px - x0) * scale, (py - y0) * scale
    (cx, cy), r = calibration["eye_center_px"], calibration["eye_radius_px"]
    out["camera_focal_r"] = focal / r
    out["camera_pp_r"] = [(px - cx) / r, (py - cy) / r]
    return out


EYE_FIT_KEYS = ("light_rot_up", "light_rot_clock", "light_aim_tilt", "light_aim_clock", "forceps_rot_up", "forceps_rot_clock",
                "camera_center_mm", "camera_pp_r")       # what a turned / shifted eye changes


def same_circle(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    return bool(a and b) and all(a.get(k) == b.get(k) for k in ("cx", "cy", "r"))


class OrientationCheck:
    """Is the image the way round the calibration assumes? A shadow always falls away from the light. If the shadows of
    the last pushes point towards the calibrated light instead, the image is upside down (the microscope's inverter or a
    capture card on its head) and the 3D is wrong by many mm although every 2D point is right."""

    LEAST, KEEP = 30, 90        # pushes needed to judge / remembered
    MESSAGE = ("image upside down for this calibration (shadows fall towards the light): 3D stopped. Turn the image "
               "inverter or restart with the other ROT (0/180), then set the eye circle again")
    FLIPPED = -0.5              # median cosine between tip -> shadow and light -> tip below which the image is turned

    def __init__(self) -> None:
        self.cosines: deque[float] = deque(maxlen=self.KEEP)
        self.light: tuple[float, float] | None = None

    @staticmethod
    def light_px(inputs: dict[str, Any]) -> tuple[float, float]:
        """Image of the light's trocar, in the coordinates of the points (stream inputs, see stream_calibration)."""
        up, clock, mm = inputs["light_rot_up"], inputs["light_rot_clock"], inputs["eye_radius_mm"]
        x, y, z = (math.sin(up) * math.cos(clock), math.sin(up) * math.sin(clock), -math.cos(up))
        if inputs.get("camera_focal_r") is not None:
            (cx, cy, cz), (px, py) = inputs["camera_center_mm"], inputs["camera_pp_r"]
            depth = max(z * mm - cz, 1e-3)
            x = px + inputs["camera_focal_r"] * (x * mm - cx) / depth
            y = py + inputs["camera_focal_r"] * (y * mm - cy) / depth
        (ex, ey), r = inputs["eye_center_px"], inputs["eye_radius_px"]
        return ex + r * x, ey + r * y

    def __call__(self, inputs: dict[str, Any], new_forceps: bool = True) -> str | None:
        """Look at one push (calibration and points merged; new_forceps False: a rod-only push that repeats the last
        forceps, nothing new to learn from); -> what is wrong, or None."""
        light = self.light_px(inputs)
        if self.light is None or math.dist(light, self.light) > 0.1 * inputs["eye_radius_px"]:
            self.cosines.clear()                                    # another calibration: judge anew
            self.light = light
        tip, shadow = (np.mean([inputs[f"left_{k}_px"], inputs[f"right_{k}_px"]], axis=0) for k in ("tip", "shadow"))
        away, cast = tip - light, shadow - tip
        n = float(np.linalg.norm(away) * np.linalg.norm(cast))
        if new_forceps and np.linalg.norm(cast) >= 0.08 * inputs["eye_radius_px"] and n > 0:    # near the retina: no direction
            self.cosines.append(float(away @ cast) / n)
        if len(self.cosines) < self.LEAST or float(np.median(self.cosines)) >= self.FLIPPED:
            return None
        return self.MESSAGE


def polygon_centroid(points: list[list[float]]) -> list[float]:
    if not points:
        raise OrchestratorError("polygon has no points")
    if len(points) < 3:
        array = np.asarray(points, dtype=float)
        return [float(array[:, 0].mean()), float(array[:, 1].mean())]

    area_twice = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    for current, nxt in zip(points, points[1:] + points[:1], strict=True):
        x0, y0 = float(current[0]), float(current[1])
        x1, y1 = float(nxt[0]), float(nxt[1])
        cross = x0 * y1 - x1 * y0
        area_twice += cross
        cx_acc += (x0 + x1) * cross
        cy_acc += (y0 + y1) * cross

    if abs(area_twice) < 1e-9:
        array = np.asarray(points, dtype=float)
        return [float(array[:, 0].mean()), float(array[:, 1].mean())]
    return [cx_acc / (3.0 * area_twice), cy_acc / (3.0 * area_twice)]


def point_from_instance(instance: dict[str, Any]) -> list[float]:
    segments = instance.get("segments") or []
    for segment in segments:
        points = segment.get("points") or []
        if points:
            return polygon_centroid([[float(x), float(y)] for x, y in points])

    box = instance.get("box") or {}
    xyxy = box.get("xyxy")
    if isinstance(xyxy, (list, tuple)) and len(xyxy) == 4:
        x1, y1, x2, y2 = [float(value) for value in xyxy]
        return [(x1 + x2) / 2.0, (y1 + y2) / 2.0]
    raise OrchestratorError(
        f"instance {instance.get('class_name', '<unknown>')} has neither segment points nor box"
    )


def validate_manual_points(payload: Any) -> dict[str, Any]:
    """Validate hand-clicked / detector points meant to stand in for segmentation output.

    The four forceps keys ``select_preprocessor_points`` would have produced
    from a trained model, and/or the four rod keys (rod ends + their shadows).
    Each group is all-or-nothing; at least one group must be complete. With the
    rod, ``rod_contact`` (the forceps touches it, decided in the image) is kept.
    """
    if not isinstance(payload, dict):
        raise OrchestratorError("manual points payload must be a JSON object")
    required = list(REQUIRED_CLASS_TO_INPUT.values())
    has_rod = any(payload.get(key) is not None for key in ROD_INPUT_KEYS)
    groups = [required] if not has_rod or any(key in payload for key in required) else []
    if has_rod:
        groups.append(ROD_INPUT_KEYS)
    points = {}
    for keys in groups:
        missing = [key for key in keys if payload.get(key) is None]
        if missing:
            raise OrchestratorError("manual points missing keys: " + ", ".join(missing))
        points.update({key: _as_vec2(payload[key], key) for key in keys})
    if has_rod:
        points["rod_contact"] = bool(payload.get("rod_contact", False))
    if payload.get("shadow_on_retina") and "left_shadow_px" in points:   # computed by the height tracker, not seen
        points["shadow_on_retina"] = True
    return points


def select_preprocessor_points(segmentation: dict[str, Any]) -> dict[str, list[float]]:
    instances = segmentation.get("instances")
    if not isinstance(instances, list):
        raise OrchestratorError("segmentation response missing instances list")

    selected: dict[str, dict[str, Any]] = {}
    for instance in instances:
        if not isinstance(instance, dict):
            continue
        input_key = preprocessor_input_key(instance)
        if input_key is None:
            continue
        current = selected.get(input_key)
        confidence = instance.get("confidence")
        current_confidence = current.get("confidence") if current else None
        if current is None or _confidence_value(confidence) > _confidence_value(current_confidence):
            selected[input_key] = instance

    missing = [input_key for input_key in REQUIRED_CLASS_TO_INPUT.values() if input_key not in selected]
    if missing:
        raise OrchestratorError(missing_classes_message(missing, instances))

    return {
        input_key: point_from_instance(selected[input_key])
        for input_key in REQUIRED_CLASS_TO_INPUT.values()
    }


def preprocessor_input_key(instance: dict[str, Any]) -> str | None:
    class_name = str(instance.get("class_name", ""))
    if class_name in REQUIRED_CLASS_TO_INPUT:
        return REQUIRED_CLASS_TO_INPUT[class_name]

    try:
        class_id = int(instance.get("class_id"))
    except (TypeError, ValueError):
        return None
    return REQUIRED_CLASS_ID_TO_INPUT.get(class_id)


def missing_classes_message(missing_input_keys: list[str], instances: list[Any]) -> str:
    missing_names = [
        class_name
        for class_name, input_key in REQUIRED_CLASS_TO_INPUT.items()
        if input_key in missing_input_keys
    ]
    detected = detection_summary(instances)
    if not detected:
        return (
            "segmentation returned no detections for required classes: "
            + ", ".join(missing_names)
            + ". Check that the uploaded frame contains the forceps/shadows, "
            "or lower SEGMENTATION_CONF if the model is too strict."
        )

    return (
        "segmentation missing required classes: "
        + ", ".join(missing_names)
        + ". Detected classes were: "
        + "; ".join(detected)
        + ". Expected class names tip_left, tip_right, shadow_left, shadow_right "
        "or class IDs 0, 1, 2, 3."
    )


def detection_summary(instances: list[Any]) -> list[str]:
    summary = []
    for instance in instances:
        if not isinstance(instance, dict):
            continue
        class_id = instance.get("class_id")
        class_name = instance.get("class_name")
        confidence = instance.get("confidence")
        label = f"{class_name} (id={class_id}, conf={confidence})"
        if label not in summary:
            summary.append(label)
    return summary


def _confidence_value(value: Any) -> float:
    return float(value) if value is not None else -1.0


def decode_upload_frame(payload: bytes, filename: str | None, content_type: str | None, frame_time_s: float) -> bytes:
    if is_video_upload(filename, content_type):
        image = decode_video_frame(payload, frame_time_s)
    else:
        image = decode_image(payload)

    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OrchestratorError("failed to encode frame for segmentation")
    return encoded.tobytes()


def is_video_upload(filename: str | None, content_type: str | None) -> bool:
    if content_type and content_type.startswith("video/"):
        return True
    suffix = Path(filename or "").suffix.lower()
    return suffix in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def decode_image(payload: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OrchestratorError("uploaded file is not a readable image")
    return image


def decode_video_frame(payload: bytes, frame_time_s: float) -> np.ndarray:
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".upload-video", delete=False) as temp_file:
            temp_name = temp_file.name
            temp_file.write(payload)
        capture = cv2.VideoCapture(temp_name)
        if not capture.isOpened():
            raise OrchestratorError("uploaded file is not a readable video")
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, frame_time_s) * 1000.0)
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            raise OrchestratorError(f"could not read video frame at {frame_time_s:.3f}s")
        return frame
    finally:
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass


async def post_segmentation(
    segmentation_url: str,
    frame_png: bytes,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    async with httpx.AsyncClient(transport=transport, timeout=60.0) as client:
        response = await client.post(
            f"{segmentation_url.rstrip('/')}/segment",
            files={"image": ("frame.png", frame_png, "image/png")},
        )
    if response.status_code >= 400:
        detail = _response_detail(response)
        if "segmentation weights not found" in detail:
            detail = (
                f"{detail}. Put trained weights at "
                "segmentation/runs/segment/forceps/weights/best.pt, or set "
                "SEGMENTATION_WEIGHTS to another path that is mounted inside "
                "the segmentation container."
            )
        raise HTTPException(
            status_code=502,
            detail=f"segmentation service failed: {detail}",
        )
    return response.json()


async def put_stream_inputs(
    stream_url: str,
    payload: dict[str, Any],
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    async with httpx.AsyncClient(transport=transport, timeout=30.0) as client:
        response = await client.put(f"{stream_url.rstrip('/')}/inputs", json=payload)
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"stream service failed: {_response_detail(response)}")
    return response.json()


async def select_candidate(
    stream_url: str,
    payloads: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Index of the first candidate (they come in order of preference) whose forceps is plausible in 3D.

    The stream reconstructs each without publishing it. If none is plausible the first one that can be
    reconstructed at all is taken, else the first; a stream that cannot validate leaves the choice at the first.
    """
    try:
        async with httpx.AsyncClient(transport=transport, timeout=2.0) as client:
            response = await client.post(f"{stream_url.rstrip('/')}/validate", json={"candidates": payloads})
        results = response.json()["results"] if response.status_code < 400 else []
    except (httpx.HTTPError, ValueError, KeyError):
        results = []
    for accept in (lambda r: r.get("valid") and not r.get("implausible"), lambda r: r.get("valid")):
        for index, result in enumerate(results[:len(payloads)]):
            if accept(result):
                return index
    return 0


async def get_stream_inputs(
    stream_url: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    async with httpx.AsyncClient(transport=transport, timeout=30.0) as client:
        response = await client.get(f"{stream_url.rstrip('/')}/inputs")
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"stream service failed: {_response_detail(response)}")
    return response.json()


async def get_detector_config(
    detector_url: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
            response = await client.get(f"{detector_url.rstrip('/')}/config")
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise OrchestratorError(f"the perspective camera needs the detector's eye circle, but GET /config failed: {exc}") from exc


def _response_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text
    if isinstance(payload, dict) and payload.get("detail") is not None:
        return str(payload["detail"])
    return str(payload)


async def get_service_health(
    service_url: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(transport=transport, timeout=5.0) as client:
            response = await client.get(f"{service_url.rstrip('/')}/health")
        payload = response.json() if response.content else {}
        return {
            "available": response.status_code < 400,
            "status_code": response.status_code,
            "payload": payload,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - status endpoint should report dependency state
        return {
            "available": False,
            "status_code": None,
            "payload": None,
            "error": str(exc),
        }


def create_app(
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    default_calibration_source: Path | None = DEFAULT_CALIBRATION_SOURCE,
    segmentation_url: str = os.getenv("SEGMENTATION_URL", DEFAULT_SEGMENTATION_URL),
    stream_url: str = os.getenv("STREAM_URL", DEFAULT_STREAM_URL),
    segmentation_transport: httpx.AsyncBaseTransport | None = None,
    stream_transport: httpx.AsyncBaseTransport | None = None,
    detector_state_path: Path = DETECTOR_STATE_PATH,
) -> FastAPI:
    service = FastAPI(title="Forceps Orchestrator", version="0.1.0")
    service.mount("/static", RevalidatingStaticFiles(directory=STATIC_DIR), name="static")
    service.state.calibration_store = CalibrationStore(calibration_path, default_calibration_source)
    service.state.segmentation_url = segmentation_url
    service.state.stream_url = stream_url
    service.state.segmentation_transport = segmentation_transport
    service.state.stream_transport = stream_transport
    service.state.orientation = OrientationCheck()
    service.state.eye_fit = None                # where the eye sits today, found by the height tracker (see put_eye_fit)

    async def to_stream(calibration: dict[str, Any]) -> dict[str, Any]:
        config = None
        if "camera_focal_px" in calibration:
            config = await get_detector_config(service.state.segmentation_url, service.state.segmentation_transport)
        inputs = stream_calibration(calibration, config)
        return eye_fit(inputs, (config or {}).get("circle")) or inputs

    def eye_fit(inputs: dict[str, Any], circle: dict[str, Any] | None) -> dict[str, Any] | None:
        """The tracker's fit, as long as it was made from exactly this calibration and eye circle."""
        fit = service.state.eye_fit
        return fit["inputs"] if fit and fit["base"] == inputs and same_circle(fit["circle"], circle) else None

    @service.get("/")
    async def index(request: Request):
        return TEMPLATES.TemplateResponse(
            request,
            "index.html",
            {
                "title": "Forceps Orchestrator",
            },
        )

    @service.get("/api/status")
    async def get_status() -> dict[str, Any]:
        segmentation = await get_service_health(
            service.state.segmentation_url,
            service.state.segmentation_transport,
        )
        stream = await get_service_health(
            service.state.stream_url,
            service.state.stream_transport,
        )
        weights_available = bool(
            isinstance(segmentation.get("payload"), dict)
            and segmentation["payload"].get("weights_available")
        )
        return {
            "segmentation": segmentation,
            "stream": stream,
            "ready": segmentation["available"] and stream["available"] and weights_available,
            "message": None
            if weights_available
            else (
                "Segmentation weights are not available. Put trained weights at "
                "segmentation/runs/segment/forceps/weights/best.pt or set "
                "SEGMENTATION_WEIGHTS to another mounted container path."
            ),
        }

    @service.get("/api/calibration")
    async def get_calibration() -> dict[str, Any]:
        try:
            return service.state.calibration_store.load()
        except OrchestratorError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @service.put("/api/calibration")
    async def put_calibration(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return service.state.calibration_store.save(payload)
        except OrchestratorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @service.get("/api/stream-calibration")
    async def get_stream_calibration() -> dict[str, Any]:
        """The saved calibration as the stream gets it, and the eye circle it is valid for (for the height tracker)."""
        try:
            calibration = service.state.calibration_store.load()
            config = await get_detector_config(service.state.segmentation_url, service.state.segmentation_transport)
        except OrchestratorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        inputs = stream_calibration(calibration, config)
        return {"inputs": inputs, "circle": config.get("circle"), "fitted": eye_fit(inputs, config.get("circle"))}

    @service.put("/api/stream-calibration/eye")
    async def put_eye_fit(payload: dict[str, Any] | None = Body(None)) -> dict[str, Any]:
        """The height tracker found where the eye sits today: {base, circle, inputs}; null: back to the saved calibration.
        Only for this session and only as long as calibration and eye circle stay the same; nothing is saved."""
        if payload is None:
            service.state.eye_fit = None
            return {"fitted": False}
        now = await get_stream_calibration()
        try:
            base, inputs = payload["base"], payload["inputs"]
            if base != now["inputs"] or not same_circle(payload["circle"], now["circle"]):
                raise HTTPException(status_code=409, detail="made from another calibration or eye circle")
            new = {k: inputs[k] for k in EYE_FIT_KEYS}
            flat = [x for v in new.values() for x in (v if isinstance(v, list) else [v])]
            if [len(new["camera_center_mm"]), len(new["camera_pp_r"])] != [3, 2] or not all(math.isfinite(x) for x in flat):
                raise ValueError("not finite")
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"not a usable fit: {exc}") from exc
        service.state.eye_fit = {"base": base, "circle": payload["circle"], "inputs": {**base, **new}}
        return {"fitted": True}

    @service.post("/api/apply-calibration")
    async def apply_calibration() -> dict[str, Any]:
        """Push the saved calibration onto the live stream.

        The stream's ``PUT /inputs`` requires a full input set, so we fetch the
        current inputs (which hold the last tip/shadow detections) and overlay
        the calibration on top. This lets a calibration change (e.g. clicking a
        new trocar) take effect immediately without re-uploading a frame.
        """
        try:
            calibration = service.state.calibration_store.load()
            current = await get_stream_inputs(
                service.state.stream_url,
                service.state.stream_transport,
            )
            current_inputs = current.get("inputs") if isinstance(current, dict) else None
            if not isinstance(current_inputs, dict):
                raise OrchestratorError(
                    "stream has no current inputs to update; process a frame first "
                    "so the tip/shadow points are seeded"
                )
            # A calibration without a camera switches the stream back to orthographic.
            stale = {key: value for key, value in current_inputs.items() if key not in CAMERA_KEYS}
            stream_payload = {**stale, **await to_stream(calibration)}
            stream_result = await put_stream_inputs(
                service.state.stream_url,
                stream_payload,
                service.state.stream_transport,
            )
        except HTTPException:
            raise
        except OrchestratorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "calibration": calibration,
            "stream_payload": stream_payload,
            "stream_result": stream_result,
        }

    async def apply_if_seeded() -> str | None:
        """Push the calibration to the stream; None when applied, else why not (e.g. no tip points yet)."""
        try:
            await apply_calibration()
            return None
        except HTTPException as exc:
            return str(exc.detail)

    def eye_roll_state(calibration: dict[str, Any]) -> dict[str, Any]:
        return {"roll_deg": calibration.get("eye_roll_deg", 0.0), "reference_deg": calibration.get("trocar_line_deg")}

    @service.get("/api/eye-roll")
    async def get_eye_roll() -> dict[str, Any]:
        try:
            return eye_roll_state(service.state.calibration_store.load())
        except OrchestratorError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @service.post("/api/eye-roll")
    async def post_eye_roll(payload: dict[str, Any]) -> dict[str, Any]:
        """Eye roll from the two trocar entry points clicked in the lens-off view (raw frame px).

        The roll is the line's angle minus the calibration's reference line; the stream gets both trocar clocks
        turned by it. Within a session this is noise (the instruments roll the eye by 1-2 deg anyway); it matters
        when the eye was fixed differently, e.g. on another day.
        """
        try:
            calibration = service.state.calibration_store.load()
            if calibration.get("trocar_line_deg") is None:
                raise OrchestratorError("the calibration has no reference trocar line (trocar_line_deg)")
            line = trocar_line_deg(payload.get("points"))
            roll = line - calibration["trocar_line_deg"]
            if abs(roll) > MAX_EYE_ROLL_DEG:
                raise OrchestratorError(
                    f"trocar line at {line:.1f} deg is {roll:+.1f} deg off the reference: "
                    "click where the light and forceps trocars enter the eye, lens off"
                )
            calibration = service.state.calibration_store.save({**calibration, "eye_roll_deg": roll})
        except OrchestratorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**eye_roll_state(calibration), "line_deg": line, "not_applied": await apply_if_seeded()}

    @service.delete("/api/eye-roll")
    async def delete_eye_roll() -> dict[str, Any]:
        try:
            calibration = service.state.calibration_store.load()
            calibration.pop("eye_roll_deg", None)
            calibration = service.state.calibration_store.save(calibration)
        except OrchestratorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**eye_roll_state(calibration), "not_applied": await apply_if_seeded()}

    @service.post("/api/manual-points")
    async def post_manual_points(payload: dict[str, Any]) -> dict[str, Any]:
        """Push hand-clicked tip/shadow points onto the stream, bypassing segmentation.

        For testing the viz before the YOLO model is trained: takes the four
        points a trained model would have produced (in the same native camera
        pixel space as the live-calibration trocars), merges them with the saved
        calibration exactly like ``/api/process`` merges segmentation output, and
        pushes the result straight to the stream. The live detectors use it too,
        optionally with the rod points; a frame with only the rod keeps the last
        forceps points of the stream (as if the forceps had not moved), a frame
        without the rod removes it.
        """
        try:
            candidates = payload.get("candidates") if isinstance(payload, dict) else None
            if candidates is None:
                hypotheses = [validate_manual_points(payload)]
            elif not isinstance(candidates, list) or not 1 <= len(candidates) <= 8:
                raise OrchestratorError("expected between one and eight point candidates")
            else:
                hypotheses = [validate_manual_points(candidate) for candidate in candidates]
            points = hypotheses[0]
            calibration = service.state.calibration_store.load()
            forceps = {}
            if "left_tip_px" not in points:
                current = (await get_stream_inputs(service.state.stream_url, service.state.stream_transport)).get("inputs") or {}
                forceps = {key: current[key] for key in REQUIRED_CLASS_TO_INPUT.values() if current.get(key) is not None}
                if len(forceps) < len(REQUIRED_CLASS_TO_INPUT):
                    raise OrchestratorError("no forceps points yet: the stream needs one frame with the forceps first")
                if current.get("shadow_on_retina"):
                    forceps["shadow_on_retina"] = True
            base = {**await to_stream(calibration), **forceps}
            selected = 0
            if len(hypotheses) > 1:
                selected = await select_candidate(
                    service.state.stream_url, [{**base, **p} for p in hypotheses], service.state.stream_transport)
                points = hypotheses[selected]
            stream_payload = {**base, **points}
            upside_down = service.state.orientation(stream_payload, new_forceps="left_tip_px" in points)
            if upside_down:
                raise HTTPException(status_code=409, detail=upside_down)
            stream_result = await put_stream_inputs(
                service.state.stream_url,
                stream_payload,
                service.state.stream_transport,
            )
        except HTTPException:
            raise
        except OrchestratorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "calibration": calibration,
            "predicted_points": points,
            "selected": selected,
            "stream_payload": stream_payload,
            "stream_result": stream_result,
        }

    @service.post("/api/process")
    async def process_upload(
        file: UploadFile = File(...),
        frame_time_s: float = Form(0.0),
    ) -> dict[str, Any]:
        try:
            upload = await file.read()
            frame_png = decode_upload_frame(upload, file.filename, file.content_type, frame_time_s)
            segmentation = await post_segmentation(
                service.state.segmentation_url,
                frame_png,
                service.state.segmentation_transport,
            )
            predicted_points = select_preprocessor_points(segmentation)
            calibration = service.state.calibration_store.load()
            stream_payload = {**await to_stream(calibration), **predicted_points}
            stream_result = await put_stream_inputs(
                service.state.stream_url,
                stream_payload,
                service.state.stream_transport,
            )
        except HTTPException:
            raise
        except OrchestratorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "filename": file.filename,
            "frame_time_s": frame_time_s,
            "calibration": calibration,
            "predicted_points": predicted_points,
            "segmentation": segmentation,
            "stream_payload": stream_payload,
            "stream_result": stream_result,
        }

    add_source_routes(
        service,
        apply_calibration,
        DetectorStore(detector_state_path, os.getenv("DETECTOR_URL") or segmentation_url),
        segmentation_transport,
    )
    return service


app = create_app()
