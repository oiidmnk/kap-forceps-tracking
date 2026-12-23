"""What does the retina look like without shadows? A map of it from the last 90 s, and each frame divided by it.

Vessels, pigment and the light's falloff cancel out, so that even a faint shadow stands out. The height tracker's network
gets this picture as a fourth input next to the colour image (README, "Retina map"). Only earlier frames are used.

Every `SAMPLE_S` a frame is kept. In the background they are laid onto a recent one (vessels as landmarks) and the bright
percentile is taken per pixel: tool and shadows move, the retina stays. What lies still from the start on (a rod that
nobody has touched yet) is part of the map until it is moved; there the picture shows no shadow, or a bright patch.
"""
from __future__ import annotations

import threading
from collections import deque

import cv2
import numpy as np
from detector.background import Registration, alignment_mask

SIDE = 768                      # px, as the network's input
SAMPLE_S, PAST_S = 2.0, 90.0
FEWEST = 8                      # aligned samples for a map
BRIGHT = 75                     # percentile
SAME = 178                      # grey value of "as bright as the map"; also where nothing is known
PER_GREY = 254.3                # grey values per 1.0 of brightness ratio
MISSES = 30                     # frames in a row that do not fit the map: another scene, start again


class _Aligned(Registration):
    """Registration, refined to a homography through the same landmarks (the retina is a ball, seen from ahead)."""

    _last = (None, None)

    def _gray(self, bgr: np.ndarray) -> np.ndarray:
        if self._last[0] is not bgr:                                # both steps look at the same picture
            self._last = (bgr, super()._gray(bgr))
        return self._last[1]

    def onto(self, bgr: np.ndarray, guess: np.ndarray | None):
        """-> (similarity for the next guess, 3x3 reference -> frame), or None."""
        w = self(bgr, guess)
        if w is None:
            return None
        gray = self._gray(bgr)
        m = w.astype(np.float64).copy()
        m[:, 2] *= self.k
        new, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.pts, cv2.transform(self.pts, m).astype(np.float32),
                                              winSize=(21, 21), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = ok[:, 0] > 0
        if ok.sum() < 40:
            return None
        h, inliers = cv2.findHomography(self.pts[ok], new[ok], cv2.RANSAC, 1.5)
        if h is None or inliers.sum() < 40:
            return None
        s = np.diag([self.k, self.k, 1.0])
        return w, np.linalg.inv(s) @ h @ s


def build(base: np.ndarray, samples: list[np.ndarray]):
    """The shadow-free map (green, red) as seen in `base`, from the samples (newest first) -> (registration, map) or None."""
    reg = _Aligned(base, alignment_mask(base))
    if not reg.usable:
        return None
    moved, w = [], None
    for x in samples:
        got = reg.onto(x, w)
        if got is None:
            continue
        w = got[0]
        moved.append(cv2.warpPerspective(x[..., 1:], np.linalg.inv(got[1]), (SIDE, SIDE), flags=cv2.INTER_LINEAR))
    if len(moved) < FEWEST:
        return None
    k = int(round(BRIGHT / 100 * (len(moved) - 1)))
    rows = np.array_split(np.stack(moved), 8, axis=1)               # in parts: other threads get their turn
    bright = np.concatenate([np.partition(r, k, axis=0)[k] for r in rows]).astype(np.uint8)
    return reg, cv2.GaussianBlur(bright, (0, 0), 1.0)


def divide(frame: np.ndarray, bright: np.ndarray, h: np.ndarray) -> np.ndarray:
    """The frame's brightness (green and red) relative to the map's, as grey values. Both slightly blurred."""
    m = cv2.split(cv2.warpPerspective(bright, h, (SIDE, SIDE)))
    lit = m[1] > 40
    x = cv2.split(cv2.GaussianBlur(frame, (0, 0), 1.0))[1:]
    q = sum(cv2.divide(cv2.add(a, 4, dtype=cv2.CV_32F), cv2.add(b, 4, dtype=cv2.CV_32F), scale=0.5) for a, b in zip(x, m))
    some = q[::4, ::4][lit[::4, ::4]]
    if len(some) < 600:
        return np.full((SIDE, SIDE), SAME, np.uint8)
    q = (q / np.median(some) - 0.3) * PER_GREY
    q[~lit] = SAME
    return np.clip(q, 0, 255).astype(np.uint8)


class RetinaMap:
    def __init__(self):
        self._samples: deque = deque()
        self.reset()

    def reset(self) -> None:
        self._samples = deque()                 # a new one: a running build keeps the old and finds that it is out of date
        self._map = self._warp = None
        self._building, self._misses = False, 0

    @property
    def ready(self) -> bool:
        return self._map is not None

    def __call__(self, frame: np.ndarray, now: float, wait: bool = False) -> np.ndarray | None:
        """Next live frame (SIDE x SIDE BGR) -> it divided by the map; None while there is no map, or it does not fit."""
        kept = self._samples
        if kept and now < kept[-1][0]:
            self.reset()                        # the clock went back: another video
            kept = self._samples
        if not kept or now - kept[-1][0] >= SAMPLE_S:
            old = [x for t, x in reversed(kept) if now - t <= PAST_S]
            while kept and now - kept[0][0] > PAST_S:
                kept.popleft()
            kept.append((now, frame.copy()))
            if len(old) >= FEWEST and not self._building:
                self._start(kept[-1][1], old, kept, wait)
        if self._map is None:
            return None
        reg, bright = self._map
        got = reg.onto(frame, self._warp)
        if got is None:
            self._misses += 1
            if self._misses > MISSES:
                self.reset()
            return None
        self._misses, self._warp = 0, got[0]
        return divide(frame, bright, got[1])

    def _start(self, base, old, kept, wait: bool) -> None:
        def work():
            try:
                made = build(base, old)
            except cv2.error:
                made = None
            if self._samples is kept:           # not reset meanwhile
                if made is not None:
                    self._map, self._warp = made, None
                self._building = False
        self._building = True
        thread = threading.Thread(target=work, daemon=True, name="retina-map")
        thread.start()
        if wait:
            thread.join()
