"""Same HTTP API / live worker / viewer as the classical detector, backed by the learned keypoint model."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import httpx

from detector.config import Settings
from detector.service import create_app as create_detector_app

from .detector import MLDetector


def follow_calibration(det: MLDetector, orchestrator_url: str, every_s: float = 2.0) -> None:
    """Keep the height tracker's calibration equal to the one the orchestrator hands to the stream. Where the eye sits today
    (found by the tracker) goes to the orchestrator first and comes back from there, so that both use the same."""
    url = f"{orchestrator_url.rstrip('/')}/api/stream-calibration"

    def loop():
        with httpx.Client(timeout=5.0) as client:
            sent = ...                                  # so that a fit left over from before is cleared, too
            while True:
                fit = det.eye_fit if det.tracker_on else None
                if fit is not sent:
                    try:
                        body = fit and {"base": fit["base"], "circle": dict(zip(("cx", "cy", "r"), fit["circle"])), "inputs": fit["inputs"]}
                        r = client.put(f"{url}/eye", json=body)
                        if r.status_code != 409:        # 409: calibration or circle have changed, this fit is history
                            r.raise_for_status()
                        sent = fit
                    except (httpx.HTTPError, ValueError):
                        pass
                if det.tracker_on:
                    try:
                        r = client.get(url)
                        r.raise_for_status()
                        got = r.json()
                        c = got.get("circle")
                        det.set_calibration(got["inputs"], (c["cx"], c["cy"], c["r"]) if c else None, got.get("fitted"))
                    except (httpx.HTTPError, ValueError, KeyError):
                        pass                        # orchestrator away: the last one stays valid for its eye circle
                threading.Event().wait(every_s)
    threading.Thread(target=loop, daemon=True, name="calibration").start()


def create_app(ckpt: str | None = None, cfg: Settings | None = None):
    cfg = cfg or Settings(background_path="")         # no reference background needed
    ckpt = ckpt or os.environ.get("MLSEG_CKPT", "/weights/last.pt")
    tracker = Path(os.environ.get("MLSEG_TRACKER_CKPT") or Path(ckpt).with_name("tracker.pt"))
    det = MLDetector(ckpt, cfg,
                     device=os.environ.get("MLSEG_DEVICE") or None,
                     min_score=float(os.environ.get("MLSEG_MIN_SCORE") or 0.3),
                     shadow_min_score=float(os.environ.get("MLSEG_SHADOW_MIN_SCORE") or 0.1),
                     rod_min_score=float(os.environ.get("MLSEG_ROD_MIN_SCORE") or 0.3),
                     rod_shadow_min_score=float(os.environ.get("MLSEG_ROD_SHADOW_MIN_SCORE") or 0.2),
                     shadow_hold_s=float(os.environ.get("MLSEG_SHADOW_HOLD_S") or 0.5),
                     pick=os.environ.get("MLSEG_PICK", "1") != "0",
                     light=os.environ.get("MLSEG_LIGHT", "1") != "0",
                     tracker_ckpt=str(tracker) if tracker.is_file() else None,
                     rod_rule=os.environ.get("MLSEG_ROD_RULE", "0") not in ("", "0"))
    det.set_tracker(os.environ.get("MLSEG_TRACKER", "0") not in ("", "0"))     # start value; the UI switch wins
    if det.tracker_available and cfg.orchestrator_url:
        follow_calibration(det, cfg.orchestrator_url)
    app = create_detector_app(cfg, det)
    app.title = "Forceps Segmenter (learned)"
    return app


app = create_app() if os.environ.get("MLSEG_CKPT") else None
