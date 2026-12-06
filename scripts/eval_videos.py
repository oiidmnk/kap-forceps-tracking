"""Run a detector over a whole video the way the live worker does (background learned from the first seconds,
adapted while running) and write what it found per frame as JSON. Compare runs with scripts/compare_runs.py.

    eval_videos.py VIDEO OUT.json [--detector classic|ml] [--align] [--exposure] [--priors] [--background PNG]
                   [--ckpt PT] [--no-pick] [--no-light]
"""
import argparse
import json
import os
import time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video")
ap.add_argument("out")
ap.add_argument("--detector", default="classic", choices=("classic", "ml"))
ap.add_argument("--ckpt", default="services/mlseg/weights/last.pt")
ap.add_argument("--background", default="", help="background image; default: learned from the video like live")
ap.add_argument("--align", action="store_true")
ap.add_argument("--exposure", action="store_true")
ap.add_argument("--priors", action="store_true")
ap.add_argument("--no-pick", action="store_true", help="learned detector: each channel's strongest peak, no picking")
ap.add_argument("--no-light", action="store_true", help="learned detector: picking without the light's rays")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--frames", type=int, default=0, help="stop after this many frames (0 = all)")
a = ap.parse_args()
os.environ.update(BACKGROUND_PATH=a.background, BACKGROUND_ALIGN=str(int(a.align)),
                  EXPOSURE_COMP=str(int(a.exposure)), MOTION_PRIORS=str(int(a.priors)), ORCHESTRATOR_URL="")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from detector.config import Settings  # noqa: E402

cv2.setNumThreads(2)
cfg = Settings()
if a.detector == "ml":
    from mlseg.detector import MLDetector
    det = MLDetector(a.ckpt, cfg, pick=not a.no_pick, light=not a.no_light)
else:
    from detector.pipeline import Detector
    det = Detector(cfg)
tracker = None
if a.priors:
    from detector.tracking import MotionTracker
    tracker = MotionTracker()

cap = cv2.VideoCapture(a.video)
cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
every = max(1, round(cfg.bootstrap_seconds * fps / 30))      # the live worker's sampling of the background
rows, t0, i = [], time.time(), a.start
r = lambda p: None if p is None else [round(float(p[0]), 1), round(float(p[1]), 1)]
while not a.frames or i - a.start < a.frames:
    ok, frame = cap.read()
    if not ok:
        break
    prepared = det._prepare(frame)
    if det.bg.state != "static" and (i - a.start) % every == 0:
        det.bg.add_sample(prepared[0])
    if tracker is None:
        d = det.detect(frame, adapt=True, prepared=prepared)
    else:
        d = det.detect(frame, adapt=True, prepared=prepared, priors=tracker.predict(frame))
        tracker.update(frame, d)
    row = {"i": i, "ms": round(d.ms, 1), "bg": d.background}
    for name in ("forceps", "shadow"):
        p = getattr(d, name)
        row[name] = {"ok": p.ok, "reason": p.reason, "l": r(p.left_tip), "r": r(p.right_tip), "j": r(p.junction)}
        if hasattr(p, "scores"):
            row[name]["scores"] = {k: round(float(v), 3) for k, v in p.scores.items()}
    if d.rod is not None:
        row["rod"] = d.rod.as_dict()
    bg = det.bg
    if getattr(bg, "align", False):
        row.update(alignment=bg.alignment, offset=round(bg.offset_px, 1))
    if getattr(bg, "exposure", False):
        row["gain"] = round(bg.gain, 3)
    rows.append(row)
    i += 1
json.dump({"video": a.video, "args": vars(a), "fps": fps, "seconds": round(time.time() - t0, 1), "frames": rows},
          open(a.out, "w"))
print(a.out, len(rows), "frames", "%.1f s" % (time.time() - t0))
