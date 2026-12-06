"""Short-lived optical-flow priors; only measured tips are ever reported."""
from __future__ import annotations

import cv2
import numpy as np


class MotionTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.gray = None
        self.points = {}

    def _image(self, frame):
        scale = min(1.0, 480 / max(frame.shape[:2]))
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale

    def predict(self, frame):
        gray, scale = self._image(frame)
        if self.gray is None or self.gray.shape != gray.shape or not self.points:
            return {}
        names = list(self.points)
        old = np.float32([p for name in names for p in self.points[name]]).reshape(-1, 1, 2)
        new, valid, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, old, None,
                                               winSize=(25, 25), maxLevel=3)
        if new is None:
            return {}
        back, back_valid, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, new, None,
                                                     winSize=(25, 25), maxLevel=3)
        if back is None:
            return {}
        reliable = (valid[:, 0] > 0) & (back_valid[:, 0] > 0)
        reliable &= np.linalg.norm(back[:, 0] - old[:, 0], axis=1) < 1.5
        reliable &= np.linalg.norm(new[:, 0] - old[:, 0], axis=1) < 80
        return {name: new[2*i:2*i+2, 0] / scale
                for i, name in enumerate(names) if reliable[2*i:2*i+2].all()}

    def update(self, frame, detection):
        self.gray, scale = self._image(frame)
        self.points = {name: np.float32([pose.left_tip, pose.right_tip]) * scale
                       for name in ("forceps", "shadow")
                       if (pose := getattr(detection, name)).ok}
