"""Stream tool-position calculations over WebSocket, with a live inputs API.

A single aiohttp app on one port serves both halves of the pipeline:

- ``GET /ws``     WebSocket feed: re-reads the inputs file every frame and
                  streams the reconstructed tool positions (consumed by the
                  viz, proxied through nginx at ``/ws``).
- ``PUT /inputs`` replace the current inputs with a full JSON payload
                  (validated), write them to disk, and return the freshly
                  computed positions. This is how the orchestrator pushes new
                  detections / calibration into the live stream.
- ``GET /inputs`` read back the current inputs and their positions (used by
                  the orchestrator to merge calibration onto the last frame).

Inputs are re-read from a JSON file on every frame so an external process can
update the file live (either by writing the file directly or via ``PUT
/inputs``) while the WebSocket feed keeps streaming.

Usage:
    pip install aiohttp
    python ws_server.py
    python ws_server.py --input path/to/inputs.json --port 8765
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Tuple

from aiohttp import web

from tool_positions import (
    compute_rod_positions,
    compute_tool_positions,
    shadow_point_on_rod,
    light_tip_position,
    tip_plausibility,
    trocar_position,
)

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]

DEFAULT_INPUT = Path(__file__).with_name("input_example.json")

REQUIRED_KEYS = [
    "light_rot_up",
    "light_rot_clock",
    "light_depth_mm",
    "forceps_rot_up",
    "forceps_rot_clock",
    "left_tip_px",
    "left_shadow_px",
    "right_tip_px",
    "right_shadow_px",
    "eye_center_px",
    "eye_radius_px",
    "eye_radius_mm",
    "jaw_length_mm",
]


# Optional: a free-floating rod (both ends and the shadow each one casts).
# Absent or null -> no rod in the scene.
ROD_KEYS = ["rod_a_px", "rod_a_shadow_px", "rod_b_px", "rod_b_shadow_px"]
# ``rod_contact`` (optional bool): the forceps touches the rod, decided in the
# image by the detector. The 3D reconstruction of two separate objects is only
# as good as the calibration, so on contact the rod is moved onto the forceps.


def validate_inputs(data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a raw inputs dict and fill optional defaults.

    ``light_aim_tilt``/``light_aim_clock`` are optional and default to ``0.0``
    (aiming straight at the eye center) so existing input files and payloads
    keep working unchanged. The camera is optional too (``camera_kwargs``).
    """
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"input file missing keys: {', '.join(missing)}")

    data.setdefault("light_aim_tilt", 0.0)
    data.setdefault("light_aim_clock", 0.0)
    return data


def load_inputs(path: Path) -> Dict[str, Any]:
    """Load and validate the input JSON file."""
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return validate_inputs(data)


def write_inputs(path: Path, data: Dict[str, Any]) -> None:
    """Persist inputs to disk so the WebSocket loop picks them up next frame."""
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _as_vec2(value: Any) -> Vec2:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"expected [x, y], got {value!r}")
    return (float(value[0]), float(value[1]))


def compute_positions(data: Dict[str, Any], shadows_3d: Tuple[Any, Any] = (None, None)) -> Dict[str, Any]:
    """Run the reconstruction on a validated inputs dict. ``shadows_3d``: where the left / right shadow is in space
    when it is not on the retina (``shadows_on_rod``)."""
    positions = compute_tool_positions(
        left_shadow_3d=shadows_3d[0],
        right_shadow_3d=shadows_3d[1],
        light_rot_up=float(data["light_rot_up"]),
        light_rot_clock=float(data["light_rot_clock"]),
        light_depth_mm=float(data["light_depth_mm"]),
        light_aim_tilt=float(data.get("light_aim_tilt", 0.0)),
        light_aim_clock=float(data.get("light_aim_clock", 0.0)),
        forceps_rot_up=float(data["forceps_rot_up"]),
        forceps_rot_clock=float(data["forceps_rot_clock"]),
        left_tip_px=_as_vec2(data["left_tip_px"]),
        left_shadow_px=_as_vec2(data["left_shadow_px"]),
        right_tip_px=_as_vec2(data["right_tip_px"]),
        right_shadow_px=_as_vec2(data["right_shadow_px"]),
        eye_center_px=_as_vec2(data["eye_center_px"]),
        eye_radius_px=float(data["eye_radius_px"]),
        eye_radius_mm=float(data["eye_radius_mm"]),
        jaw_length_mm=float(data["jaw_length_mm"]),
        **camera_kwargs(data),
    )
    return {key: [value[0], value[1], value[2]] for key, value in positions.items()}


def rod_positions(data: Dict[str, Any]) -> Dict[str, Any]:
    """``rod_a``/``rod_b`` (normalized frame) when all rod inputs are given, else both ``None``."""
    if any(data.get(key) is None for key in ROD_KEYS):
        return {"rod_a": None, "rod_b": None}
    positions = compute_rod_positions(
        light_rot_up=float(data["light_rot_up"]),
        light_rot_clock=float(data["light_rot_clock"]),
        light_depth_mm=float(data["light_depth_mm"]),
        light_aim_tilt=float(data.get("light_aim_tilt", 0.0)),
        light_aim_clock=float(data.get("light_aim_clock", 0.0)),
        rod_a_px=_as_vec2(data["rod_a_px"]),
        rod_a_shadow_px=_as_vec2(data["rod_a_shadow_px"]),
        rod_b_px=_as_vec2(data["rod_b_px"]),
        rod_b_shadow_px=_as_vec2(data["rod_b_shadow_px"]),
        eye_center_px=_as_vec2(data["eye_center_px"]),
        eye_radius_px=float(data["eye_radius_px"]),
        eye_radius_mm=float(data["eye_radius_mm"]),
        **camera_kwargs(data),
    )
    return {key: [value[0], value[1], value[2]] for key, value in positions.items()}


def shadows_on_rod(data: Dict[str, Any], rod: Dict[str, Any]) -> Tuple[Any, Any]:
    """For the left and the right forceps shadow: the point of the rod it lies on, or None when it is on the retina
    (no rod, or the camera ray through the shadow pixel passes the rod). ``rod_aspect`` (length / thickness of the
    rod, default 7.5) is an optional input. ``shadow_on_retina`` (optional bool): the shadows were computed from a known
    height, on the retina, whatever is seen there."""
    if data.get("shadow_on_retina") or rod.get("rod_a") is None or rod.get("rod_b") is None:
        return None, None
    return tuple(
        shadow_point_on_rod(
            _as_vec2(data[key]), tuple(rod["rod_a"]), tuple(rod["rod_b"]),
            eye_center_px=_as_vec2(data["eye_center_px"]),
            eye_radius_px=float(data["eye_radius_px"]),
            eye_radius_mm=float(data["eye_radius_mm"]),
            rod_aspect=float(data.get("rod_aspect") or 7.5),
            **camera_kwargs(data),
        ) if data.get(key) is not None else None
        for key in ("left_shadow_px", "right_shadow_px")
    )


def snap_rod_to_forceps(positions: Dict[str, Any]) -> None:
    """Move the rod (both ends alike) so its axis passes through the midpoint
    of the forceps tips: the forceps holds or pushes it."""
    a, b = positions.get("rod_a"), positions.get("rod_b")
    left, right = positions.get("left_tip_forceps"), positions.get("right_tip_forceps")
    if a is None or b is None or left is None or right is None:
        return
    mid = [(l + r) / 2 for l, r in zip(left, right)]
    v = [q - p for p, q in zip(a, b)]
    vv = sum(c * c for c in v)
    t = 0.0 if vv < 1e-18 else min(1.0, max(0.0, sum((m - p) * c for m, p, c in zip(mid, a, v)) / vv))
    shift = [m - (p + t * c) for m, p, c in zip(mid, a, v)]
    positions["rod_a"] = [p + d for p, d in zip(a, shift)]
    positions["rod_b"] = [p + d for p, d in zip(b, shift)]


def camera_kwargs(data: Dict[str, Any]) -> Dict[str, Any]:
    """Optional perspective camera; without one the model stays orthographic.

    ``camera_focal_r`` (with ``camera_pp_r``/``camera_center_mm``) takes
    precedence. Otherwise ``camera_distance`` c > 0, an on-axis pinhole c eye
    radii from the eye centre (e.g. ``config/rod_calibration.json``), becomes
    the same model: focal length 1 + c, no offset, centre (0, 0, -c) radii.
    """
    if data.get("camera_focal_r") is not None:
        return {
            "camera_focal_r": float(data["camera_focal_r"]),
            "camera_pp_r": _as_vec2(data.get("camera_pp_r", [0.0, 0.0])),
            "camera_center_mm": tuple(float(v) for v in data["camera_center_mm"]),
        }
    c = float(data.get("camera_distance") or 0.0)
    if c <= 0.0:
        return {}
    return {
        "camera_focal_r": 1.0 + c,
        "camera_pp_r": (0.0, 0.0),
        "camera_center_mm": (0.0, 0.0, -c * float(data["eye_radius_mm"])),
    }


def anchor_positions(data: Dict[str, Any]) -> Dict[str, Any]:
    """Points that depend only on the calibration angles, not on the tips.

    The trocars and the light tip are fixed by the calibration alone, so they
    can always be placed even when the tip/shadow reconstruction is
    inconsistent (e.g. a freshly-clicked eye circle that doesn't match stale
    tip pixels). The forceps tip points are reported as ``None`` in that case.
    """
    r_mm = float(data["eye_radius_mm"])
    light_depth = float(data["light_depth_mm"]) / r_mm if r_mm else 0.0
    trocar_light = trocar_position(float(data["light_rot_up"]), float(data["light_rot_clock"]))
    tip_light = light_tip_position(
        float(data["light_rot_up"]),
        float(data["light_rot_clock"]),
        light_depth,
        float(data.get("light_aim_tilt", 0.0)),
        float(data.get("light_aim_clock", 0.0)),
    )
    trocar_forceps = trocar_position(
        float(data["forceps_rot_up"]), float(data["forceps_rot_clock"])
    )
    return {
        "trocar_light": list(trocar_light),
        "tip_light": list(tip_light),
        "trocar_forceps": list(trocar_forceps),
        "left_tip_forceps": None,
        "right_tip_forceps": None,
        "jaw_meet_forceps": None,
    }


def resilient_positions(data: Dict[str, Any]) -> Tuple[Dict[str, Any], Any]:
    """Compute positions without raising on inconsistent tip geometry.

    Returns ``(positions, error)``. On the happy path ``error`` is ``None`` and
    all six points are present. If the tip reconstruction is inconsistent, the
    trocars/light are still returned (tips ``None``) alongside the error text,
    so the stream degrades gracefully instead of returning a 500. The rod is
    reconstructed independently: a bad rod never removes the forceps.

    A forceps shadow that lies on the rod is a point of the rod, not of the
    retina behind it (``shadow_on_rod`` in the result says so): the tip that
    casts it is reconstructed through that point.
    """
    rod, rod_error = {"rod_a": None, "rod_b": None}, None
    try:
        rod = rod_positions(data)
    except Exception as exc:  # noqa: BLE001 - keep the forceps
        rod_error = f"rod: {exc}"
    on_rod = (None, None)
    try:
        on_rod = shadows_on_rod(data, rod)
    except Exception:  # noqa: BLE001 - then the shadows are taken to be on the retina
        pass
    try:
        positions, error = compute_positions(data, on_rod), None
    except Exception as exc:  # noqa: BLE001 - degrade to anchors, report the reason
        on_rod = (None, None)
        try:
            positions, error = anchor_positions(data), str(exc)
        except Exception as anchor_exc:  # noqa: BLE001
            return {}, f"{exc}; anchors failed: {anchor_exc}"
    positions.update(rod)
    positions["shadow_on_rod"] = any(p is not None for p in on_rod)
    if rod_error is not None:
        error = rod_error if error is None else f"{error}; {rod_error}"
    contact = bool(data.get("rod_contact")) and positions["rod_a"] is not None \
        and positions.get("left_tip_forceps") is not None
    if contact:
        snap_rod_to_forceps(positions)
    positions["rod_contact"] = contact
    return positions, error


def compute_from_file(path: Path) -> Tuple[Dict[str, Any], Any]:
    """Read inputs from disk and run the (resilient) reconstruction."""
    return resilient_positions(load_inputs(path))


# ---------------------------------------------------------------------------
# HTTP handlers
# ---------------------------------------------------------------------------

async def put_inputs(request: web.Request) -> web.Response:
    """Replace the current inputs with a full JSON payload and recompute."""
    input_path: Path = request.app["input_path"]
    payload = await request.json()
    try:
        validated = validate_inputs(dict(payload))
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc))

    write_inputs(input_path, validated)
    positions, error = resilient_positions(validated)
    return web.json_response(
        {"inputs": validated, "positions": positions, "error": error, "fit": forceps_fit(validated, positions)}
    )


def forceps_plausibility(data: Dict[str, Any], positions: Dict[str, Any]) -> Tuple[Any, Any]:
    """``(residual px, reason or None)`` of the reconstructed forceps tips (``tool_positions.tip_plausibility``),
    the worse of the two; ``(None, None)`` without tips."""
    worst: Tuple[Any, Any] = (None, None)
    for side in ("left", "right"):
        tip = positions.get(f"{side}_tip_forceps")
        if tip is None:
            return None, None
        residual, reason = tip_plausibility(
            positions["tip_light"], tip, _as_vec2(data[f"{side}_tip_px"]), _as_vec2(data[f"{side}_shadow_px"]),
            _as_vec2(data["eye_center_px"]), float(data["eye_radius_px"]), float(data["eye_radius_mm"]),
            **camera_kwargs(data),
        )
        if worst[0] is None or (reason is not None, residual) > (worst[1] is not None, worst[0]):
            worst = (residual, reason)
    return worst


def forceps_fit(data: Dict[str, Any], positions: Dict[str, Any]) -> Any:
    """``{"residual_px", "implausible"}`` for the reconstructed forceps (telemetry: a large residual or a reason
    means the calibration does not explain what the detector sees), ``None`` without tips."""
    try:
        residual, implausible = forceps_plausibility(data, positions)
    except Exception as exc:  # noqa: BLE001 - telemetry must never break the update
        residual, implausible = None, str(exc)
    if residual is None and implausible is None:
        return None
    if residual is not None and not math.isfinite(residual):
        residual = None
    return {"residual_px": residual, "implausible": implausible}


async def validate_candidates(request: web.Request) -> web.Response:
    """Reconstruct up to eight inputs payloads without publishing or saving any of them.

    For choosing between hypotheses (e.g. the two tip <-> shadow pairings): per candidate ``valid`` (the forceps
    could be reconstructed), ``error``, and for a valid one ``residual_px`` / ``implausible``
    (``forceps_plausibility``).
    """
    payload = await request.json()
    candidates = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 8:
        raise web.HTTPBadRequest(text="expected between one and eight candidates")
    results = []
    for candidate in candidates:
        try:
            data = validate_inputs(dict(candidate))
            positions, error = resilient_positions(data)
            fit = forceps_fit(data, positions)
        except Exception as exc:  # noqa: BLE001 - a broken candidate is just not valid
            fit, error = None, str(exc)
        results.append({"valid": fit is not None, "error": error, **(fit or {"residual_px": None, "implausible": None})})
    return web.json_response({"results": results})


async def get_inputs(request: web.Request) -> web.Response:
    """Return the current inputs and their computed positions."""
    input_path: Path = request.app["input_path"]
    try:
        data = load_inputs(input_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise web.HTTPServiceUnavailable(text=str(exc))
    positions, error = resilient_positions(data)
    return web.json_response({"inputs": data, "positions": positions, "error": error})


async def health(request: web.Request) -> web.Response:
    """Report service liveness and whether the current inputs file is valid."""
    input_path: Path = request.app["input_path"]
    try:
        load_inputs(input_path)
        inputs_valid, error = True, None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        inputs_valid, error = False, str(exc)
    return web.json_response(
        {
            "status": "ok",
            "input_file": str(input_path.resolve()),
            "inputs_valid": inputs_valid,
            "error": error,
        }
    )


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    """Stream one calculation result per frame until the client disconnects."""
    ws = web.WebSocketResponse(heartbeat=30.0)
    await ws.prepare(request)

    input_path: Path = request.app["input_path"]
    interval: float = request.app["interval"]
    print(f"client connected: {request.remote}")

    frame = 0
    try:
        while not ws.closed:
            try:
                positions, error = compute_from_file(input_path)
            except Exception as exc:  # noqa: BLE001 - file read / validation error
                positions, error = None, str(exc)

            try:
                await ws.send_json(
                    {
                        "frame": frame,
                        "timestamp": time.time(),
                        "input_file": str(input_path.resolve()),
                        "positions": positions,
                        "error": error,
                    }
                )
            except (ConnectionResetError, RuntimeError):
                break

            frame += 1
            await asyncio.sleep(interval)
    finally:
        print(f"client disconnected: {request.remote}")
    return ws


async def viewer(request: web.Request) -> web.FileResponse:
    return web.FileResponse(Path(__file__).with_name("viewer.html"))


async def maps_logo(request: web.Request) -> web.FileResponse:
    return web.FileResponse(Path(__file__).with_name("maps-logo.png"))


def build_app(input_path: Path, interval: float) -> web.Application:
    app = web.Application()
    app["input_path"] = input_path
    app["interval"] = interval
    app.add_routes(
        [
            web.get("/health", health),
            web.get("/viewer", viewer),
            web.get("/maps-logo.png", maps_logo),
            # WebSocket feed served at both the root (the viz connects directly
            # to ws://host:8765 via the baked VITE_WS_URL) and /ws (the nginx
            # proxy path), matching how the old websockets server accepted any
            # path.
            web.get("/", ws_handler),
            web.get("/ws", ws_handler),
            web.get("/inputs", get_inputs),
            web.put("/inputs", put_inputs),
            web.post("/validate", validate_candidates),
        ]
    )
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream tool positions over WebSocket")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"JSON input file (default: {DEFAULT_INPUT.name})",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="bind port (default: 8765)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1 / 30,
        help="seconds between streamed frames (default: 1/30)",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"input file not found: {args.input}")

    app = build_app(args.input, args.interval)
    print(
        f"streaming from {args.input.resolve()} on "
        f"ws://{args.host}:{args.port}/ws (inputs API at /inputs) "
        f"every {args.interval:.3f}s"
    )
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
