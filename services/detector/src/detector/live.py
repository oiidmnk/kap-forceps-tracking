"""Live worker: source -> eye-circle normalisation -> detector -> annotated MJPEG + orchestrator push."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import httpx
import numpy as np

from .config import Settings
from .contact import RodContact
from .pipeline import Detection, Detector, annotate
from .runtime import RuntimeConfig
from .sources import frames, rotate_frame
from .tracking import MotionTracker


class Smoother:
    """EMA on the pushed points. Points may come and go (forceps and rod are optional): a new one starts unsmoothed,
    one that vanishes is held for `hold` pushes (bridges single missed frames) and then dropped. Values that are not
    points (the rod_contact flag) pass through unchanged."""

    def __init__(self, w: float, hold: int = 3):
        self.w, self.hold, self.last, self.missing = w, hold, None, {}
        self.on_retina = False                  # the last shadows were computed on the retina (height tracker)

    # The rod's ends are unordered: keep each (end, its shadow) pair on the side it was on in the last push.
    SWAP = (("rod_a_px", "rod_a_shadow_px"), ("rod_b_px", "rod_b_shadow_px"))
    SHADOWS = ("left_shadow_px", "right_shadow_px")

    def __call__(self, pts: dict) -> dict:
        flags = {k: v for k, v in pts.items() if not isinstance(v, (list, tuple))}
        pts = {k: v for k, v in pts.items() if k not in flags}
        last = self.last or {}
        pts = self._align(pts, last)
        out = {}
        for k, v in pts.items():
            p = last.get(k)
            out[k] = v if p is None or self.w >= 1 else [self.w * v[0] + (1 - self.w) * p[0],
                                                         self.w * v[1] + (1 - self.w) * p[1]]
            self.missing.pop(k, None)
        for k, p in last.items():
            if k not in pts and self.missing.get(k, 0) < self.hold:
                self.missing[k] = self.missing.get(k, 0) + 1
                out[k] = p
        self.missing = {k: n for k, n in self.missing.items() if k in out}
        self.last = out
        if self.SHADOWS[0] in pts:
            self.on_retina = bool(flags.get("shadow_on_retina"))
        elif self.on_retina and self.SHADOWS[0] in out:      # held points keep what they are
            flags["shadow_on_retina"] = True
        return {**out, **flags}

    def swap_shadows(self) -> None:
        """The other tip <-> shadow pairing was the right one (see LiveWorker._push): continue from it."""
        a, b = self.SHADOWS
        if self.last and a in self.last and b in self.last:
            self.last[a], self.last[b] = self.last[b], self.last[a]

    def _align(self, pts: dict, last: dict) -> dict:
        (a, a_s), (b, b_s) = self.SWAP
        if not all(k in pts and k in last for k in (a, b)):
            return pts
        d = lambda p, q: (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
        if d(pts[a], last[b]) + d(pts[b], last[a]) < d(pts[a], last[a]) + d(pts[b], last[b]):
            pts = {**pts, a: pts[b], b: pts[a], a_s: pts[b_s], b_s: pts[a_s]}
        return pts


ROD_KEYS = ("rod_a_px", "rod_b_px", "rod_a_shadow_px", "rod_b_shadow_px")


class RodHold:
    """The rod floats still unless something pushes it: while it is not found (hidden by the forceps, its shadow merged
    with the forceps shadow, a weak frame) keep its last position instead of letting it vanish. If the forceps touched it
    when it was lost, it is being carried (and is often hidden by the forceps then): it moves along with the tips for up
    to `follow` frames, then stays where it is. Frames without anything found are still not pushed."""

    def __init__(self, follow: int = 30):
        self.follow = follow
        self.reset()

    def reset(self) -> None:
        self.last: dict | None = None
        self.tips: tuple[float, float] | None = None
        self.lost = 0

    @staticmethod
    def _tips(pts: dict):
        if "left_tip_px" not in pts or "right_tip_px" not in pts:
            return None
        (lx, ly), (rx, ry) = pts["left_tip_px"], pts["right_tip_px"]
        return (lx + rx) / 2, (ly + ry) / 2

    def __call__(self, pts: dict | None) -> dict | None:
        if not pts:
            return pts
        tips = self._tips(pts)
        if all(k in pts for k in ROD_KEYS):
            self.last = {k: pts[k] for k in ROD_KEYS} | {"rod_contact": bool(pts.get("rod_contact"))}
            self.tips, self.lost = tips, 0
            return pts
        if self.last is None:
            return pts
        self.lost += 1
        if self.last["rod_contact"] and tips is not None and self.tips is not None and self.lost <= self.follow:
            dx, dy = tips[0] - self.tips[0], tips[1] - self.tips[1]
            self.last = {k: [self.last[k][0] + dx, self.last[k][1] + dy] for k in ROD_KEYS} | {"rod_contact": True}
            self.tips = tips
        elif self.lost > self.follow or tips is None:
            self.last = {**self.last, "rod_contact": False}
        return {**pts, **self.last}


class RodFilter:
    """Steadies the rod. It floats still unless pushed, but its 3D pose comes from the shadow ends, whose detection
    jitters by a few px and now and then jumps (the 3D height and tilt then jump by mm). An adaptive EMA: the further
    the rod ends moved from the filtered pose, the more the new sample counts (`still_w` at rest, 1 from `move_px` on),
    so a pushed rod follows at once. A shadow end that jumps by more than `outlier_px` while the rod itself rests is
    ignored for up to `max_reject` frames. In contact the detection passes unfiltered (the stream puts the rod onto the
    forceps then)."""

    def __init__(self, still_w: float = 0.1, move_px: float = 6.0, outlier_px: float = 40.0, max_reject: int = 10):
        self.still_w, self.move_px, self.outlier_px, self.max_reject = still_w, move_px, outlier_px, max_reject
        self.reset()

    def reset(self) -> None:
        self.f: dict[str, np.ndarray] | None = None
        self.rejected = 0

    def __call__(self, pts: dict | None) -> dict | None:
        if not pts or not all(k in pts for k in ROD_KEYS):
            return pts
        raw = {k: np.asarray(pts[k], np.float64) for k in ROD_KEYS}
        f = self.f
        if f is not None:                          # the ends are unordered: pair them with the filtered ones
            keep = np.linalg.norm(raw["rod_a_px"] - f["rod_a_px"]) + np.linalg.norm(raw["rod_b_px"] - f["rod_b_px"])
            swap = np.linalg.norm(raw["rod_a_px"] - f["rod_b_px"]) + np.linalg.norm(raw["rod_b_px"] - f["rod_a_px"])
            if swap < keep:
                raw = {"rod_a_px": raw["rod_b_px"], "rod_b_px": raw["rod_a_px"],
                       "rod_a_shadow_px": raw["rod_b_shadow_px"], "rod_b_shadow_px": raw["rod_a_shadow_px"]}
        if f is None or pts.get("rod_contact"):
            self.f, self.rejected = raw, 0
        else:
            moved = max(np.linalg.norm(raw[k] - f[k]) for k in ("rod_a_px", "rod_b_px"))
            w = float(np.clip(moved / self.move_px, self.still_w, 1.0))
            jump = max(np.linalg.norm(raw[k] - f[k]) for k in ("rod_a_shadow_px", "rod_b_shadow_px"))
            hold_shadow = moved < self.move_px and jump > self.outlier_px and self.rejected < self.max_reject
            self.rejected = self.rejected + 1 if hold_shadow else 0
            self.f = {k: f[k] if hold_shadow and "shadow" in k else f[k] + w * (raw[k] - f[k]) for k in ROD_KEYS}
        return {**pts, **{k: [float(v[0]), float(v[1])] for k, v in self.f.items()}}


class ShadowPairing:
    """Which shadow tip belongs to which jaw. The detector labels each shadow tip left/right on its own, and now and
    then the other way round than the jaws (the shadow is the forceps seen from the light, not from the camera).
    Keep the pairing of the last push: swap the two shadow tips when that fits the previous ones better. A pairing
    the detector contradicts for `patience` pushes in a row gives way, so a wrong start does not stick."""

    def __init__(self, patience: int = 15):
        self.patience = patience
        self.reset()

    def reset(self) -> None:
        self.swapped, self.against = False, 0

    def __call__(self, pts: dict, smoother: Smoother) -> dict:
        a, b = Smoother.SHADOWS
        last = smoother.last or {}
        if a in last and b in last:
            d = lambda p, q: (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
            keep = d(pts[a], last[a]) + d(pts[b], last[b])
            swap = d(pts[a], last[b]) + d(pts[b], last[a])
            if min(keep, swap) < 0.25 * max(keep, swap):   # clear enough to tell (not with the jaws closed)
                self.swapped = swap < keep
        else:
            self.swapped = False
        self.against = self.against + 1 if self.swapped else 0
        if self.against > self.patience:
            smoother.swap_shadows()
            self.reset()
        return {**pts, a: pts[b], b: pts[a]} if self.swapped else pts


class LiveWorker(threading.Thread):
    def __init__(self, detector: Detector, cfg: Settings, runtime: RuntimeConfig):
        super().__init__(daemon=True, name="live")
        self.det, self.cfg, self.rt = detector, cfg, runtime
        self.jpeg: bytes | None = None
        self.raw: np.ndarray | None = None          # last un-normalised frame (for the circle editor)
        self.detection: Detection | None = None
        self.stats = {"fps": 0.0, "frames": 0, "pushed": 0, "push_error": None, "detect_error": None,
                      "source_error": None, "fit": None}
        self.cond = threading.Condition()
        self._stop_event = threading.Event()
        self._smooth = Smoother(cfg.smoothing)
        self._contact = RodContact()
        self._rod_hold = RodHold()
        self._rod_filter = RodFilter()
        self._last_push = 0.0
        self._applied_version = -1
        self._applied_resets = 0
        self._tracker = MotionTracker()
        self._pairing = ShadowPairing()

    def stop(self) -> None:
        self._stop_event.set()
        with self.cond:
            self.cond.notify_all()
        if self.is_alive():
            self.join(timeout=3)

    # -- configuration changes -------------------------------------------------
    def _apply(self, version: int, source: str, circle) -> None:
        first = self._applied_version < 0
        hard = self.rt.reset_count != self._applied_resets
        self._applied_version, self._applied_resets = version, self.rt.reset_count
        self.det.roi = circle
        if hard:
            self.det.bg.reset()                        # discard everything learned; relearn from the stream
        elif not first or source != self.cfg.source or circle is not None:
            self._reset_background(source, circle)
        self._smooth.last = None
        self._contact.reset()
        self._rod_hold.reset()
        self._rod_filter.reset()
        self._tracker.reset()
        self._pairing.reset()
        self.stats.update(detect_error=None, source_error=None)
        with self.cond:
            self.jpeg, self.detection = None, None

    def _reset_background(self, source: str, circle) -> None:
        """Geometry changed -> the old background no longer fits; relearn (or reload the shipped one)."""
        self.det.bg.reset()
        path = self.cfg.background_path
        if circle is None and source == self.cfg.source and path and Path(path).is_file():
            self.det.bg = self.det.new_background(path)

    # -- main loop ------------------------------------------------------------
    def run(self) -> None:
        client = httpx.Client(timeout=2.0) if self.cfg.orchestrator_url else None
        while not self._stop_event.is_set():
            version, source, circle = self.rt.snapshot()
            if not source:
                time.sleep(0.3)
                continue
            self._apply(version, source, circle)
            gen = frames(source, self.cfg.source_loop, self.cfg.source_realtime,
                         should_stop=lambda: self._stop_event.is_set() or self.rt.version != version,
                         on_error=lambda msg: self.stats.update(source_error=msg))
            try:
                self._consume(gen, version, client)
            finally:
                gen.close()

    def _consume(self, gen, version: int, client) -> None:
        cfg = self.cfg
        t_fps, n_fps, last_boot = time.monotonic(), 0, 0.0
        for frame in gen:
            if self._stop_event.is_set() or self.rt.version != version:
                return
            if cfg.rotate:
                frame = rotate_frame(frame, cfg.rotate)     # circle editor, autocircle and preview see the turned image
            self.raw = frame
            self.stats["source_error"] = None
            prepared = self.det._prepare(frame)
            work = prepared[0]
            if self.det.bg.state != "static":              # learn the empty retina from the live feed
                now = time.monotonic()
                if now - last_boot >= cfg.bootstrap_seconds / 30:
                    last_boot = now
                    self.det.bg.add_sample(work)
            try:
                if not cfg.motion_priors:
                    d = self.det.detect(frame, adapt=True, prepared=prepared)
                else:                                      # where the tips went since the last frame (optical flow)
                    view = work if self.det.roi is not None else frame
                    d = self.det.detect(frame, adapt=True, prepared=prepared, priors=self._tracker.predict(view))
                    self._tracker.update(view, d)
            except Exception as exc:  # noqa: BLE001 - one bad frame must not kill the live loop
                self.stats["detect_error"] = repr(exc)[:200]
                continue
            contact = self._contact(d)                     # every frame: the rod's motion is measured per frame
            if d.rod is not None:
                d.rod.contact = contact
            ok, buf = cv2.imencode(".jpg", annotate(self.det.view, d), [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
            with self.cond:
                self.detection, self.jpeg = d, buf.tobytes() if ok else None
                self.stats["frames"] += 1
                self.cond.notify_all()
            n_fps += 1
            if time.monotonic() - t_fps >= 1.0:
                self.stats["fps"] = round(n_fps / (time.monotonic() - t_fps), 1)
                t_fps, n_fps = time.monotonic(), 0
            pts = self._rod_filter(self._rod_hold(d.orchestrator_points()))   # every frame (carried rod, rod motion)
            if client and pts and time.monotonic() - self._last_push >= 1.0 / cfg.push_hz:
                self._last_push = time.monotonic()
                try:
                    self._push(client, pts)
                    self.stats["pushed"] += 1
                except Exception as exc:  # noqa: BLE001 - keep streaming when the orchestrator is down
                    self.stats["push_error"] = str(exc)[:200]

    def _push(self, client, pts: dict) -> None:
        """Smoothed points -> orchestrator. With the forceps, both tip <-> shadow pairings are offered (the one
        that continues the last push first); the orchestrator keeps the first that is possible in 3D."""
        url = f"{self.cfg.orchestrator_url.rstrip('/')}/api/manual-points"
        paired = self.cfg.pairing and all(k in pts for k in Smoother.SHADOWS)
        if paired:
            pts = self._pairing(pts, self._smooth)
        pts = self._smooth(pts)
        if not paired:
            r = client.post(url, json=pts)
        else:
            a, b = Smoother.SHADOWS
            r = client.post(url, json={"candidates": [pts, {**pts, a: pts[b], b: pts[a]}]})
        if r.status_code == 409:                          # the orchestrator refuses the 3D and says why
            raise RuntimeError(r.json().get("detail", "refused by the orchestrator"))
        r.raise_for_status()
        reply = r.json()
        if paired and reply.get("selected") == 1:
            self._smooth.swap_shadows()
        result = reply.get("stream_result") or {}
        self.stats.update(push_error=result.get("error"), fit=result.get("fit"))   # fit: how well the 3D explains it

    def raw_jpeg(self, max_side: int = 1280) -> tuple[bytes, tuple[int, int]] | None:
        frame = self.raw
        if frame is None:
            return None
        h, w = frame.shape[:2]
        k = min(1.0, max_side / max(h, w))
        img = frame if k == 1.0 else cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return (buf.tobytes(), (w, h)) if ok else None

    def mjpeg(self):
        last = -1
        while not self._stop_event.is_set():
            with self.cond:
                self.cond.wait_for(lambda: self.stats["frames"] != last, timeout=2.0)
                jpg, last = self.jpeg, self.stats["frames"]
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n"
