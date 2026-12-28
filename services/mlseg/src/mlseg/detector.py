"""Learned drop-in for `detector.pipeline.Detector`: same `.detect()` / `.roi` / `_prepare()` contract."""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from detector.config import Settings
from detector.pipeline import Detection, Detector, RodPose, ToolPose

from . import autocal
from .infer import Segmenter
from .picking import SURE, Picker
from .retina import SIDE, RetinaMap
from .rodpose import RodPoser
from .tracker import HeightTracker

# When a lost shadow may be held (see _hold_shadow), in px of a 1080 px frame. Measured against the simulator's log on
# three recordings (README, "Holding a lost shadow").
HOLD_MOVE = 15.0        # the tips moved less than this since the shadow was seen
HOLD_SCORE = 0.2        # both shadow tips were at least this certain then
HOLD_RIM = 0.97         # and are still inside this share of the eye circle

TOOLS = (("forceps", ("left_tip", "right_tip")), ("shadow", ("left_tip", "right_tip")))


@dataclass
class MLToolPose(ToolPose):
    scores: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {**super().as_dict(), "scores": {k: round(float(v), 3) for k, v in self.scores.items()}}


def pair_rod_shadow(ends: np.ndarray, shadow: np.ndarray) -> np.ndarray:
    """Order the two (unordered) shadow ends so that shadow[i] is cast by ends[i]. A shadow is the rod pushed away
    from the light, so both ends move by about the same offset; the wrong pairing differs by ~2x the rod."""
    keep = np.linalg.norm((shadow[0] - ends[0]) - (shadow[1] - ends[1]))
    swap = np.linalg.norm((shadow[1] - ends[0]) - (shadow[0] - ends[1]))
    return shadow if keep <= swap else shadow[::-1]


class _NoBackground:
    """The learned model needs no empty-retina reference; satisfies the live worker's background hooks."""
    state, v, bgr, disc, aligned_v, extended, alignment, offset_px = "static", None, None, None, None, None, "unused", 0.0

    def reset(self): pass
    def add_sample(self, *_a, **_k): return True
    def adapt(self, *_a, **_k): pass
    def set_image(self, *_a, **_k): pass
    def reference(self, bgr): return None, False


class MLDetector(Detector):
    def __init__(self, ckpt: str, cfg=None, device: str | None = None, min_score: float = 0.3,
                 shadow_min_score: float = 0.1, rod_min_score: float = 0.3, rod_shadow_min_score: float = 0.2,
                 shadow_hold_s: float = 0.5, pick: bool = True, light: bool = True, tracker_ckpt: str | None = None,
                 rod_rule: bool = False):
        super().__init__(cfg or Settings(background_path=""))
        self.bg = _NoBackground()
        self.seg = Segmenter(ckpt, device, min_score)
        # Choose the tips among the heatmap peaks (plausible geometry, no jumps, hidden tips placed) instead of
        # taking each channel's strongest peak: see picking.py.
        # light: it also learns where the light is and drops uncertain shadow tips that are off their jaw's ray.
        self.picker = Picker(min_score, shadow_min_score, light=light) if pick else None
        self.shadow_min = shadow_min_score         # low confidence != wrong position for shadow tips (measured), see README
        self.rod_min, self.rod_shadow_min = rod_min_score, rod_shadow_min_score
        # The forceps shadow vanishes for a moment when it runs into the rod's shadow (grasping): keep the last
        # tip -> shadow offset for up to this long instead of dropping the forceps (reported with reason "held").
        self.shadow_hold_s = shadow_hold_s
        self._offset: tuple[np.ndarray, np.ndarray, float] | None = None      # tip -> shadow, the tips, when
        self._picked_roi = None
        # Optional height tracker (tracker.py) with its own weights; the live worker switches it on and off.
        self.tracker_on = False
        self.tracker_seg = Segmenter(tracker_ckpt, device, min_score) if tracker_ckpt else None
        self.tracker = HeightTracker(self.tracker_seg.extra) if self.tracker_seg else None
        self.retina = RetinaMap() if self.tracker_seg and self.tracker_seg.wants_map else None     # shadow-free map, retina.py
        # rodpose.py, the rod's shadow where the network misses it: only with the tracker, it needs the geometry of the day
        self.rod_poser = RodPoser(rod_min_score, rod_shadow_min_score) if rod_rule else None
        self._beside = ThreadPoolExecutor(1, "retina")
        self.bg.reset = self._new_view              # the live worker calls it for a new source
        self._calibration = None                    # (stream inputs, eye circle they belong to, today's fit), see set_calibration
        self._calibrated = None                     # the one the tracker currently uses
        self._collector: autocal.Collector | None = None
        self._fitting = self._every_other = self._turned = self._upside_down = False
        self.eye_fit: dict | None = None            # newest answer to "where does the eye sit today?", for the orchestrator
        self._tracker_state = "waiting for the calibration"

    # -- height tracker ----------------------------------------------------------
    @property
    def tracker_available(self) -> bool:
        return self.tracker is not None and self.picker is not None

    def set_tracker(self, on: bool) -> None:
        self.tracker_on = bool(on) and self.tracker_available
        self._calibrated = self._collector = self.eye_fit = None      # start afresh with the next live frame

    def _new_view(self) -> None:
        if self.rod_poser is not None:
            self.rod_poser.reset()
        if self.retina is not None:
            self._beside.submit(self.retina.reset)          # after the frame it may be working on

    def _divided(self, work: np.ndarray) -> list[Future] | None:
        """This live frame divided by the retina map, for the tracker's network."""
        if self.retina is None:
            return None
        now = time.monotonic()
        return [self._beside.submit(lambda: self.retina(cv2.resize(work, (SIDE, SIDE), interpolation=cv2.INTER_AREA), now))]

    def set_calibration(self, inputs: dict | None, circle, fitted: dict | None = None) -> None:
        """Calibration as the stream takes it, valid for this eye circle (cx, cy, r); fitted: the same with the eye where it
        sits today (`eye_fit`, once the orchestrator has it, so that the stream uses the same). Any thread."""
        self._calibration = None if inputs is None else (inputs, None if circle is None else tuple(circle), fitted)

    def tracker_status(self) -> dict:
        return {"available": self.tracker_available, "enabled": self.tracker_on,
                "state": self._tracker_state if self.tracker_on else "off"}

    def _tracker_ready(self) -> bool:
        """Switched on, and its calibration fits the current eye circle? Otherwise the normal rules apply."""
        if not self.tracker_on:
            return False
        c = self._calibration
        if self.roi is None or c is None or c[1] != tuple(self.roi):
            self._tracker_state = "needs an eye circle" if self.roi is None else "waiting for the calibration"
            return False
        if c is not self._calibrated:
            if self._calibrated is None or c[:2] != self._calibrated[:2]:
                self._collector, self.eye_fit = autocal.Collector(), None
            if self._calibrated is None or c != self._calibrated:
                try:
                    self.tracker.calibrate(c[2] or c[0])
                except (KeyError, TypeError, ValueError) as exc:
                    self.tracker.geo = None
                    self._tracker_state = f"calibration not usable: {exc}"
            self._calibrated = c
        return self.tracker.geo is not None

    def _learn_eye(self, pts: np.ndarray, score: np.ndarray, wait: bool = False) -> None:
        """Collect clear frames (px of the 1080 px square) and find from them, in the background, where the eye sits."""
        now, col, (base, circle, _) = time.monotonic(), self._collector, self._calibrated
        col.add(pts, score, now)
        if self._fitting:
            return
        frames = col.due(now)
        if frames is None:
            return

        def work():
            try:
                inputs, info = autocal.solve(base, frames)
                if inputs is not None and self._collector is col:       # else switched off or another circle meanwhile
                    self.eye_fit = {"base": base, "circle": circle, "inputs": inputs, **info}
            except (ValueError, np.linalg.LinAlgError):
                pass                                    # odd frames: the next ones will do
            finally:
                self._fitting = False
        self._fitting = True
        thread = threading.Thread(target=work, daemon=True, name="eye-fit")
        thread.start()
        if wait:
            thread.join()

    def _search(self, forceps: MLToolPose, shadow: MLToolPose, side: int, work: np.ndarray, maps=None) -> MLToolPose:
        """The stored calibration is of another day, too far off for the tracker: until the eye is found everything is as
        without the tracker (same weights, same rules); its own weights only look at every other frame to find the eye."""
        u = 1080.0 / side
        two = lambda p: np.array([p.left_tip, p.right_tip], np.float64) * u if p.ok else None
        self._upside_down = self.tracker.upside_down(two(forceps), None if shadow.reason == "inferred" else two(shadow))
        if self._upside_down:
            self._tracker_state = "image upside down for this calibration"
        else:
            self._every_other = not self._every_other
            if self._every_other:
                pts, score = (a[0] for a in self.tracker_seg([work], *([maps] if maps else [])))
                self._learn_eye(pts * u, score)
            n = min(len(self._collector.frames(time.monotonic())), autocal.FEWEST)
            self._tracker_state = f"finding the eye's position ({n}/{autocal.FEWEST} clear views), normal rules until then"
        return self._hold_shadow(forceps, shadow, side)

    def _track(self, forceps: MLToolPose, shadow: MLToolPose, side: int, pts: np.ndarray, score: np.ndarray) -> MLToolPose:
        """The shadow the tracked height implies, instead of the two picked shadow tips."""
        u = 1080.0 / side
        two = lambda p: np.array([p.left_tip, p.right_tip], np.float64) * u if p.ok else None
        tips = two(forceps)
        got = self.tracker(self.tracker_seg.logits[0], tips, time.monotonic())
        if self.tracker.upside_down(tips, None if shadow.reason == "inferred" else two(shadow)):
            self._tracker_state = "image upside down for this calibration"
            return shadow                           # as without the tracker: the orchestrator then says so and stops
        self._learn_eye(pts * u, score)
        self._tracker_state = "tracking" if got else "height not certain" if forceps.ok else "no forceps"
        if got is None:
            return MLToolPose(False, "height not certain", None, None, None, shadow.scores)
        l, r = (tuple(float(v) for v in p / u) for p in got.shadow)
        return MLToolPose(True, "tracked", l, r, None, {**shadow.scores, "certain": got.certain, "support": got.support,
                                                        "height_mm": got.height})

    def detect(self, frame: np.ndarray, adapt: bool = False, prepared=None, priors=None) -> Detection:
        t0 = cv2.getTickCount()
        work, back = prepared or self._prepare(frame)
        track = adapt and self._tracker_ready()      # live only: a single image has no past
        search = track and self._calibrated[2] is None
        seg = self.tracker_seg if track and not search else self.seg
        maps = self._divided(work) if track else None
        if self.picker is None:
            pts, score = (a[0] for a in self.seg([work]))
            poses = self._strongest(pts, score, back)
        else:
            if track and not search:
                # Every other frame goes in turned by 180 deg: a scene the network misreads one way round, again and again,
                # it mostly reads right the other way, and the tracker needs lasting evidence (README, "Both ways round").
                self._turned = not self._turned
                got = seg.peaks([work], maps=maps, turned=self._turned)
            else:
                got = seg.peaks([work])
            pts, score, pxy, psc = (a[0] for a in got)
            if self.roi != self._picked_roi:            # another eye circle: other pixels, the light is elsewhere
                self.picker.reset()
                self._new_view()
                self._picked_roi = self.roi
            # only the live stream (adapt) has a previous frame; a single image is picked without memory
            picker = self.picker if adapt else Picker(self.seg.min_score, self.shadow_min)
            poses = self._picked(picker, pts, score, pxy, psc, back, work.shape[0])
        side = work.shape[0] if self.roi is not None else frame.shape[0]
        if search:
            poses[1] = self._search(*poses, side, work, maps)
        else:
            poses[1] = self._track(*poses, side, pts, score) if track else self._hold_shadow(*poses, side)
        # The rod rule does not wait for the eye: a stored calibration a few mm off is good enough for it (README)
        geo = self.tracker.geo if track and self.rod_poser is not None and not (search and self._upside_down) else None
        rod = self._rod(pts, score, back, 1080.0 / work.shape[0], adapt, geo, work) if len(score) >= 10 else None
        self.view = work if self.roi is not None else frame
        size = work.shape[1::-1] if self.roi is not None else frame.shape[1::-1]
        ms = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000
        return Detection(poses[0], poses[1], size, "learned", ms, rod)

    def _strongest(self, pts, score, back) -> list[MLToolPose]:
        """Each channel's strongest peak, if it passes the threshold."""
        poses = []
        for t, (_, keys) in enumerate(TOOLS):
            p = {}
            sc = {}
            for j, k in enumerate(keys):
                i = 2 * t + j
                sc[k] = float(score[i])
                if score[i] >= (self.shadow_min if t else self.seg.min_score):
                    p[k] = tuple(float(v) for v in back(pts[i]))
            poses.append(self._pose(t, p, sc, pts, score, back))
        return poses

    def _picked(self, picker: Picker, pts, score, pxy, psc, back, side: int) -> list[MLToolPose]:
        """The tips the picker chooses among the peaks (it works in px of a 1080 px frame)."""
        u = 1080.0 / side
        jn = len(score) > 4
        lines = ()
        if len(score) >= 10 and score[6:10].min() >= SURE:
            lines = zip(pts[6:8] * u, pair_rod_shadow(pts[6:8] * u, pts[8:10] * u))   # a certain rod: its ends' rays
        got = picker((pxy[0] * u, psc[0], pxy[1] * u, psc[1]), (pxy[2] * u, psc[2], pxy[3] * u, psc[3]),
                     pts[4] * u if jn else None, float(score[4]) if jn else 0.0, lines)
        poses = []
        for t, (_, keys) in enumerate(TOOLS):
            p = {}
            sc = {}
            for j, k in enumerate(keys):
                i = 2 * t + j
                sc[k] = float(got.score[i]) if got.xy[i] is not None else float(score[i])
                if got.xy[i] is not None:
                    p[k] = tuple(float(v) for v in back(np.asarray(got.xy[i]) / u))
            pose = self._pose(t, p, sc, pts, score, back)
            if pose.ok and any(i // 2 == t for i in got.inferred):
                pose.reason = "inferred"
            poses.append(pose)
        return poses

    def _pose(self, t: int, p: dict, sc: dict, pts, score, back) -> MLToolPose:
        jn = None
        if len(score) > 4:                              # 6-channel model: junction channel 4 (forceps) / 5 (shadow)
            sc["junction"] = float(score[4 + t])
            if score[4 + t] >= (self.shadow_min if t else self.seg.min_score) and len(p) == 2:
                jn = tuple(float(v) for v in back(pts[4 + t]))
        ok = len(p) == 2
        return MLToolPose(ok, "" if ok else ("tool not visible" if not p else "one jaw tip missing"),
                          p.get("left_tip"), p.get("right_tip"), jn, sc)

    def _hold_shadow(self, forceps: MLToolPose, shadow: MLToolPose, side: int = 1080) -> MLToolPose:
        """A lost shadow stays at its last offset from the tips, but only while that is still about true: the offset is
        the height above the retina, so an old one shows a tool that went down as still being high. Better no 3D for
        a moment than a wrong one."""
        now, u = time.monotonic(), 1080.0 / side
        if forceps.ok and shadow.ok and shadow.reason != "held":
            tips = np.array([forceps.left_tip, forceps.right_tip], np.float64)
            sure = min(shadow.scores.get(k, 1.0) for k in ("left_tip", "right_tip")) >= HOLD_SCORE
            self._offset = (np.subtract([shadow.left_tip, shadow.right_tip], tips), tips, now) if sure else None
            return shadow
        if not forceps.ok or self._offset is None or now - self._offset[2] > self.shadow_hold_s:
            return shadow
        off, was, _ = self._offset
        tips = np.array([forceps.left_tip, forceps.right_tip], np.float64)
        if np.linalg.norm((tips - was).mean(0)) * u > HOLD_MOVE:
            self._offset = None                     # not again when the tool happens to come back
            return shadow
        if self.roi is not None and np.linalg.norm(tips + off - side / 2, axis=1).max() > HOLD_RIM * side / 2:
            return shadow
        tip = lambda p, o: (float(p[0] + o[0]), float(p[1] + o[1]))
        return MLToolPose(True, "held", tip(forceps.left_tip, off[0]), tip(forceps.right_tip, off[1]), None,
                          shadow.scores)

    def _rod(self, pts, score, back, u: float = 1.0, adapt: bool = False, geo=None, work=None) -> RodPose:
        """Rows 6,7: rod ends; 8,9: rod-shadow ends (two peaks per channel). A part is reported when both its
        peaks pass the threshold; the shadow is paired to the rod ends. Live (adapt), once the picker knows where the
        light is, both shadow ends must lie on the rays of their rod ends: else it is another shadow (the forceps') and
        none is reported. geo (rod rule on): what the network misses is computed from the rod's length and the
        image `work` (rodpose.py). u: px of `pts` -> px of a 1080 px frame."""
        sc = {"rod": float(score[6:8].min()), "rod_shadow": float(score[8:10].min())}
        ends = np.array([back(p) for p in pts[6:8]], np.float64) if sc["rod"] >= self.rod_min else None
        sh = np.array([back(p) for p in pts[8:10]], np.float64) if sc["rod_shadow"] >= self.rod_shadow_min else None
        light = self.picker.light if adapt and self.picker is not None else None
        if geo is not None:
            seen = pair_rod_shadow(pts[6:8], pts[8:10])
            order = slice(None, None, 1 if np.array_equal(seen, pts[8:10]) else -1)
            on_ray = light is None or not (light.off(pts[6:8] * u, seen * u) > 1).any()
            self.rod_poser.calibrate(geo)
            ends, sh = (None if p is None else np.array([back(q / u) for q in p], np.float64) for p in self.rod_poser(
                pts[6:8] * u, score[6:8], seen * u, score[8:10][order], on_ray, lambda: work, time.monotonic()))
        elif ends is not None and sh is not None:
            sh = pair_rod_shadow(ends, sh)
            if light is not None and (light.off(pts[6:8] * u, pair_rod_shadow(pts[6:8], pts[8:10]) * u) > 1).any():
                sh = None
        tup = lambda a: None if a is None else tuple(tuple(float(v) for v in p) for p in a)
        return RodPose(tup(ends), tup(sh), sc)
