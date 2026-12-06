"""Forceps-shadow labels for rod footage from the picker and the light's rays (output for gen_rod.py --extra).

The forceps rows of gen_rod.py come from a forceps-only model: where it is unsure the shadow is ignored, where it
sees nothing the shadow is labelled absent - also where a shadow is there (next to the rod, wide and blurred). Here
the detector as it runs live (picker, light) is the teacher, and a shadow only becomes a label when something
independent of its score agrees:

* sure: all four tips certain, each shadow on the ray of its jaw;
* gap:  between two sure frames at most --max-gap apart the offset tip -> shadow is interpolated (it only changes
        with the height of the tool, unlike the position). The model's own weak peak within --fit px of that is the
        label ("peak"), else the interpolation itself if the offset changed less than --still px over the gap
        ("interp"). Either must lie on the ray of its jaw, inside the view and not on the rod (what is seen there is
        the rod: a shadow on it is somewhere else in space, see the stream's shadow_point_on_rod).

python scripts/gen_rod_rays.py --ckpt runs/x/last.pt --video rod.mp4 --holdout 2400:3200 6000:6800 --out rays.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from detector.config import Settings  # noqa: E402
from mlseg.detector import MLDetector  # noqa: E402
from mlseg.model import ROWS  # noqa: E402
from mlseg.picking import Light  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--video", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--holdout", nargs="*", default=[])
ap.add_argument("--max-gap", type=int, default=90)
ap.add_argument("--hi", type=float, default=0.7)
ap.add_argument("--lo", type=float, default=0.03)
ap.add_argument("--fit", type=float, default=14.0, help="max px between the unsure peak and the interpolation")
ap.add_argument("--still", type=float, default=20.0, help="max change of the offset tip -> shadow over the gap to use the interpolation")
ap.add_argument("--every", type=int, default=3)
ap.add_argument("--rod-aspect", type=float, default=7.5)
a = ap.parse_args()

hold = [tuple(int(v) for v in r.split(":")) for r in a.holdout]
det = MLDetector(a.ckpt, Settings(background_path=""))
last = {}
peaks = det.seg.peaks
det.seg.peaks = lambda frames, k=3: last.setdefault("p", None) or last.update(p=peaks(frames, k)) or last["p"]
light = Light()
cap = cv2.VideoCapture(a.video)
T, S, C, V, ROD, sure = [], [], [], [], [], []     # tips, shadows, weak peaks, brightness, rod ends, all certain
OFF = {}                                           # frame -> light state to judge its labels with


def on_ray(tips, shadows) -> bool:
    return bool((light.off(np.asarray(tips), np.asarray(shadows)) <= 1).all())


while True:
    ok, frame = cap.read()
    if not ok:
        break
    last.clear()
    work, back = det._prepare(frame)
    d = det.detect(frame, adapt=True, prepared=(work, back))
    _, _, pxy, psc = (x[0] for x in last["p"])
    f, s = d.forceps, d.shadow
    tips = np.array([f.left_tip, f.right_tip]) if f.ok and f.reason == "" and \
        min(f.scores["left_tip"], f.scores["right_tip"]) > a.hi else None
    seen = np.array([s.left_tip, s.right_tip]) if tips is not None and s.ok and s.reason == "" and \
        min(s.scores["left_tip"], s.scores["right_tip"]) > a.hi else None
    T.append(tips), S.append(seen)
    C.append([np.array(back(p), np.float64) for c in (2, 3) for p, v in zip(pxy[c], psc[c]) if v >= a.lo])
    V.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
    ROD.append(np.array(d.rod.ends) if d.rod is not None and d.rod.ends is not None else None)
    ok_ = seen is not None and on_ray(tips, seen)
    sure.append(ok_)
    if seen is not None:                           # the light is learned from every certain line, on the ray or not
        for p, q in zip(tips, seen):
            light.add(p, q)
        light.step()
n = len(T)
print("frames", n, "tips certain", sum(t is not None for t in T), "sure", int(np.sum(sure)), "light", light.point)


def rod_near(k):
    for j in sorted(range(max(0, k - 15), min(n, k + 16)), key=lambda j: abs(j - k)):
        if ROD[j] is not None:
            return ROD[j]
    return None


def usable(k, tips, xy) -> bool:
    """On the ray of its jaw, inside the lit view, not on the rod."""
    if not on_ray(tips, xy):
        return False
    h, w = V[k].shape
    for p in xy:
        x, y = int(round(p[0] / 4)), int(round(p[1] / 4))
        if not (2 <= x < w - 2 and 2 <= y < h - 2) or V[k][y - 2:y + 3, x - 2:x + 3].min() < 25:
            return False
    rod = rod_near(k)
    if rod is not None:
        v = rod[1] - rod[0]
        half = np.linalg.norm(v) / a.rod_aspect / 2 + 4
        for p in xy:
            t = np.clip((p - rod[0]) @ v / max(v @ v, 1e-9), 0, 1)
            if np.linalg.norm(p - (rod[0] + t * v)) <= half:
                return False
    return True


def label(tips, xy, kind):
    rows = np.zeros((len(ROWS), 2))
    state = [-1] * len(ROWS)
    rows[0:2], rows[2:4] = tips, xy
    state[0:4] = [1, 1, 1, 1]
    return {"rows": rows.tolist(), "state": state, "kind": kind}


out, stats = {}, {"frames": n, "sure": 0, "peak": 0, "interp": 0, "off_ray_or_rod_or_dark": 0}
in_hold = lambda k: any(lo <= k < hi for lo, hi in hold)
i = 0
while i < n:
    if sure[i]:
        if i % a.every == 0 and not in_hold(i):
            out[str(i)] = label(T[i], S[i], "sure")
            stats["sure"] += 1
        i += 1
        continue
    j = i
    while j < n and not sure[j]:
        j += 1
    if 0 < i and j < n and j - i <= a.max_gap:
        before, after = S[i - 1] - T[i - 1], S[j] - T[j]
        changed = np.linalg.norm(after - before, axis=-1).max()
        for k in range(i, j):
            if k % a.every or T[k] is None or in_hold(k):
                continue
            w = (k - (i - 1)) / (j - (i - 1))
            guess = T[k] + (1 - w) * before + w * after
            near = [min(C[k], key=lambda p: np.linalg.norm(p - g)) for g in guess] if C[k] else None
            if near is not None and max(np.linalg.norm(p - g) for p, g in zip(near, guess)) < a.fit:
                xy, kind = np.array(near), "peak"
            elif changed < a.still:
                xy, kind = guess, "interp"
            else:
                continue
            if usable(k, T[k], xy):
                out[str(k)] = label(T[k], xy, kind)
                stats[kind] += 1
            else:
                stats["off_ray_or_rod_or_dark"] += 1
    i = j
json.dump(out, open(a.out, "w"))
print(stats)
