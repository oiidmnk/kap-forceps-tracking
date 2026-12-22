"""HTTP API. `/segment` is contract-compatible with the YOLO segmentation service the orchestrator expects."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse

from pydantic import BaseModel

from .background import find_eye_disc
from .config import Settings
from .live import LiveWorker
from .pipeline import Detector, annotate
from .runtime import RuntimeConfig, list_video_files, scan_cameras
from .sources import is_file_source

CLASSES = {"tip_left": ("forceps", "left_tip"), "tip_right": ("forceps", "right_tip"),
           "shadow_left": ("shadow", "left_tip"), "shadow_right": ("shadow", "right_tip")}


class CircleIn(BaseModel):
    cx: float
    cy: float
    r: float


class ConfigIn(BaseModel):
    source: str | None = None
    circle: CircleIn | None = None
    clear_circle: bool = False
    tracker: bool | None = None          # height tracker on/off (learned backend with tracker weights)


def _decode(payload: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "uploaded file is not a readable image")
    return img


def create_app(cfg: Settings | None = None, detector: Detector | None = None) -> FastAPI:
    """`detector` lets another backend (e.g. the learned `mlseg` model) reuse the whole HTTP/live stack."""
    cfg = cfg or Settings()
    detector = detector or Detector(cfg)
    runtime = RuntimeConfig(cfg.source, cfg.state_path)
    detector.roi = runtime.circle
    can_track = getattr(detector, "tracker_available", False)
    if can_track and runtime.tracker is not None:
        detector.set_tracker(runtime.tracker)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.live = LiveWorker(detector, cfg, runtime)
        app.state.live.start()
        yield
        if app.state.live:
            app.state.live.stop()

    app = FastAPI(title="Forceps Detector", version="1.0.0", lifespan=lifespan)
    app.state.detector, app.state.runtime, app.state.live = detector, runtime, None

    @app.get("/health")
    def health() -> dict:
        live = app.state.live
        return {"status": "ok", "weights_available": True, "background": detector.bg.state,
                "live": bool(live and runtime.source), "live_frames": live.stats["frames"] if live else 0}

    @app.post("/detect")
    async def detect(image: UploadFile = File(...)) -> dict:
        return detector.detect(_decode(await image.read())).as_dict()

    @app.post("/detect/annotated")
    async def detect_annotated(image: UploadFile = File(...)) -> Response:
        img = _decode(await image.read())
        ok, buf = cv2.imencode(".jpg", annotate(img, detector.detect(img)))
        return Response(buf.tobytes(), media_type="image/jpeg")

    @app.post("/segment")
    async def segment(image: UploadFile = File(...)) -> dict:
        """Orchestrator-compatible: one point-instance per keypoint (tip_left/tip_right/shadow_left/shadow_right)."""
        d = detector.detect(_decode(await image.read()))
        inst = []
        for cid, (name, (tool, key)) in enumerate(CLASSES.items()):
            p = getattr(getattr(d, tool), key)
            if p is not None:
                x, y = p
                inst.append({"class_id": cid, "class_name": name, "confidence": 1.0,
                             "box": {"xyxy": [x - 1, y - 1, x + 1, y + 1]}, "segments": []})
        return {"instances": inst, "junctions": {"forceps": d.forceps.junction, "shadow": d.shadow.junction},
                "detection": d.as_dict()}

    @app.post("/background")
    async def set_background(image: UploadFile = File(...)) -> dict:
        detector.bg.set_image(detector._prepare(_decode(await image.read()))[0])
        return {"background": detector.bg.state}

    @app.post("/background/reset")
    def reset_background() -> dict:
        detector.bg.reset()
        return {"background": detector.bg.state}

    def _need_live() -> LiveWorker:
        if not app.state.live:
            raise HTTPException(503, "live worker not running")
        return app.state.live

    def _config() -> dict:
        live = app.state.live
        raw = live.raw if live else None
        return {**runtime.as_dict(), "normalized_size": cfg.work_size,
                "frame_size": None if raw is None else [raw.shape[1], raw.shape[0]],
                "background": detector.bg.state,
                "tracker": detector.tracker_status() if can_track else {"available": False, "enabled": False, "state": "off"}}

    upload_dir = Path(os.getenv("VIDEO_DIR", "/data/video"))

    @app.post("/source/upload")
    def upload_source(file: UploadFile = File(...)) -> dict:
        destination = None
        staged_path = None
        try:
            filename = Path((file.filename or "").replace("\\", "/")).name
            if Path(filename).suffix.lower() != ".mp4" or filename.startswith("."):
                raise HTTPException(400, "upload an MP4 video")
            upload_dir.mkdir(parents=True, exist_ok=True)
            size = 0
            with NamedTemporaryFile(dir=upload_dir, prefix=".", suffix=".mp4", delete=False) as output:
                staged_path = Path(output.name)
                while chunk := file.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > 512 * 1024 * 1024:
                        raise HTTPException(413, "video must be 512 MiB or smaller")
                    output.write(chunk)
            if size == 0:
                raise HTTPException(400, "uploaded video is empty")
            capture = cv2.VideoCapture(str(staged_path))
            try:
                readable, frame = capture.read()
                if not readable or frame is None:
                    raise HTTPException(400, "uploaded file is not a readable MP4 video")
            finally:
                capture.release()
            original = Path(filename)
            duplicate = 1
            while True:
                candidate = upload_dir / (filename if duplicate == 1 else f"{original.stem} ({duplicate}){original.suffix}")
                try:
                    os.link(staged_path, candidate)
                    destination = candidate
                    break
                except FileExistsError:
                    duplicate += 1
            runtime.update(source=str(destination.resolve()), circle=None)
            detector.roi = None
            runtime.restart()
            return _config()
        except OSError as exc:
            if destination is not None:
                destination.unlink(missing_ok=True)
            raise HTTPException(500, "could not store uploaded video") from exc
        except Exception:
            if destination is not None:
                destination.unlink(missing_ok=True)
            raise
        finally:
            if staged_path is not None:
                staged_path.unlink(missing_ok=True)
            file.file.close()

    @app.get("/config")
    def get_config() -> dict:
        return _config()

    @app.post("/config")
    def set_config(body: ConfigIn) -> dict:
        """Change source and/or eye circle (raw-frame px). The pipeline input becomes the circle content, 1:1."""
        if body.tracker is not None:
            if body.tracker and not can_track:
                raise HTTPException(400, "this detector has no height tracker (needs the learned segmenter with weights/tracker.pt)")
            if can_track:
                runtime.set_tracker(body.tracker)
                detector.set_tracker(body.tracker)
            if body.source is None and body.circle is None and not body.clear_circle:
                return _config()                 # nothing else asked: leave the running source alone
        kw = {}
        if body.source is not None:
            src = body.source.strip()
            if src and is_file_source(src) and not os.path.isfile(src):
                raise HTTPException(400, f"file not found in the detector: {src}. In Docker only ./data is visible "
                                         f"(as /data) - copy the video to data/video and pick it from the list.")
            kw["source"] = src
        if body.clear_circle:
            kw["circle"] = None
        elif body.circle is not None:
            kw["circle"] = body.circle.model_dump()
        try:
            runtime.update(**kw)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        detector.roi = runtime.circle
        return _config()

    @app.post("/reset")
    def reset() -> dict:
        """Clean restart: reopen the source from the beginning, forget the learned background, relearn it."""
        runtime.restart()
        return _config()

    @app.get("/sources")
    def sources(scan: bool = False) -> dict:
        cur = runtime.source
        out = {"current": cur, "files": list_video_files(str(upload_dir)),
               "cameras": [], "note": "cameras are only visible when the detector runs natively on the host"}
        if scan:
            skip = {int(cur)} if cur.isdigit() else set()
            out["cameras"] = scan_cameras(skip)
            if cur.isdigit():
                out["cameras"].append({"index": int(cur), "in_use": True})
        return out

    @app.get("/preview.jpg")
    def preview() -> Response:
        got = _need_live().raw_jpeg()
        if got is None:
            raise HTTPException(404, "no frame yet")
        jpg, (w, h) = got
        return Response(jpg, media_type="image/jpeg",
                        headers={"X-Frame-Width": str(w), "X-Frame-Height": str(h), "Cache-Control": "no-store",
                                 "Access-Control-Expose-Headers": "X-Frame-Width, X-Frame-Height"})

    @app.get("/background.jpg")
    def background_image(view: str = "reference") -> Response:
        if view not in ("reference", "aligned", "extended"):
            raise HTTPException(400, "unknown background view")
        bg = detector.bg
        image = {"reference": bg.bgr, "aligned": bg.aligned_v, "extended": bg.extended}[view]
        if image is None:
            raise HTTPException(404, "no background yet")
        ok, buf = cv2.imencode(".jpg", np.clip(image, 0, 255).astype(np.uint8))
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/autocircle")
    def autocircle() -> dict:
        raw = _need_live().raw
        if raw is None:
            raise HTTPException(404, "no frame yet")
        disc = find_eye_disc(raw)
        if disc is None:
            raise HTTPException(404, "no eye circle found")
        return {"cx": disc[0], "cy": disc[1], "r": disc[2]}

    @app.get("/state")
    def state() -> dict:
        live = _need_live()
        return {"detection": live.detection.as_dict() if live.detection else None, **live.stats,
                "background": detector.bg.state, "background_alignment": detector.bg.alignment,
                "background_offset": round(detector.bg.offset_px, 1) if detector.bg.alignment == "aligned" else None,
                **{k: v for k, v in _config().items() if k != "background"}}

    @app.get("/live.mjpg")
    def live_mjpg() -> StreamingResponse:
        return StreamingResponse(_need_live().mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/maps-logo.png", include_in_schema=False)
    def maps_logo() -> FileResponse:
        return FileResponse(Path(__file__).with_name("maps-logo.png"), media_type="image/png")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (Path(__file__).parent / "viewer.html").read_text()

    return app


app = create_app()
