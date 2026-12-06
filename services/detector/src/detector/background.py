"""Background (tool-free retina) model: static file, or learned online from live footage."""
from __future__ import annotations

import cv2
import numpy as np


def value_channel(bgr: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32), (0, 0), 1.5)


def local_max_value(bgr: np.ndarray, window: int = 161) -> np.ndarray:
    """Single-frame fallback: bright envelope of V (tools/shadows are darker than their surroundings)."""
    v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
    small = cv2.resize(v, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(3, window // 4) | 1
    env = cv2.GaussianBlur(cv2.dilate(small, np.ones((k, k), np.uint8)).astype(np.float32), (0, 0), k / 3)
    return cv2.resize(env, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR)


def find_eye_disc(bgr: np.ndarray):
    """Retina circle (cx, cy, r) in px: the largest *bright*, saturated blob. The lens ring around it is darker,
    so the brightness threshold is relative to the frame's bright end (p98) instead of absolute."""
    hsv = cv2.cvtColor(cv2.resize(bgr, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    vmin = max(60.0, 0.68 * float(np.percentile(v, 98)))
    m = ((hsv[..., 1] > 90) & (v > vmin)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    cnt, _ = cv2.findContours((lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8),
                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (x, y), r = cv2.minEnclosingCircle(max(cnt, key=cv2.contourArea))
    return 4 * x, 4 * y, 4 * r


def alignment_mask(bgr: np.ndarray) -> np.ndarray:
    """Coloured (retinal) pixels. Black padding and monochrome screen overlays (the Haag-Streit logo) are not
    retina: they must neither anchor the registration nor be copied into the retinal reference."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 1] > 45) & (hsv[..., 2] > 20)).astype(np.uint8)


class Registration:
    """Similarity transform that maps a reference image onto later frames of the same, slightly moved scene.

    Landmarks (corners: vessel crossings) are picked once in the reference and searched in each frame with
    pyramidal Lucas-Kanade, starting from the last transform. Always reference -> frame, never frame -> frame, so
    nothing accumulates. Landmarks hidden by a tool or its shadow land somewhere else and are voted out (RANSAC)."""

    def __init__(self, bgr: np.ndarray, mask: np.ndarray, side: int = 540):
        self.k = min(1.0, side / bgr.shape[0])
        self._clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
        self.gray = self._gray(bgr)
        small = cv2.resize(mask * 255, self.gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        pts = cv2.goodFeaturesToTrack(self.gray, 300, 0.01, 12, mask=cv2.erode(small, np.ones((15, 15), np.uint8)))
        self.pts = np.zeros((0, 1, 2), np.float32) if pts is None else pts

    def _gray(self, bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.k != 1.0:
            gray = cv2.resize(gray, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA)
        return self._clahe.apply(gray)

    @property
    def usable(self) -> bool:
        return len(self.pts) >= 40

    def __call__(self, bgr: np.ndarray, guess: np.ndarray | None = None) -> np.ndarray | None:
        """2x3 transform (full-resolution px) reference -> `bgr`, or None. `guess`: the previous transform."""
        gray = self._gray(bgr)
        for start in ([guess] if guess is None else [guess, None]):
            init = self.pts.copy()
            if start is not None:
                m = start.astype(np.float64).copy()
                m[:, 2] *= self.k
                init = cv2.transform(self.pts, m).astype(np.float32)
            new, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.pts, init, winSize=(21, 21),
                                                  maxLevel=2 if start is not None else 5,
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            ok = ok[:, 0] > 0
            if ok.sum() < 30:
                continue
            warp, inliers = cv2.estimateAffinePartial2D(self.pts[ok], new[ok], method=cv2.RANSAC,
                                                      ransacReprojThreshold=1.5, maxIters=300)
            if warp is None or inliers.sum() < max(30, 0.15 * len(self.pts)):
                continue
            scale = float(np.hypot(warp[0, 0], warp[1, 0]))
            if not .9 < scale < 1.1 or abs(np.degrees(np.arctan2(warp[1, 0], warp[0, 0]))) > 20:
                continue
            warp[:, 2] /= self.k
            return warp.astype(np.float32)
        return None


class Background:
    """Reference image of the tool-free retina. States: `static` (loaded), `learning` (bootstrapping), `none`.

    With `align`, the retina may move below a fixed view. The reference V is split into two layers:
    brightness at large scale (illumination, the vignette towards the rim of the eye circle), which stays where
    it is in the image, and the fine texture relative to it (vessels, optic disc), which moves with the retina.
    The texture is registered to each frame (`Registration`) and grows into retina that comes into view; the eye
    circle, everything outside it and screen overlays never move. `exposure` scales the reference by the global
    brightness ratio, so an exposure change is not read as a shadow. Without both this is the plain per-pixel
    background."""

    SIGMA = 24             # px: brightness coarser than this is "illumination" (fixed), finer is "texture" (moves)
    RIM = (20, 45)         # px from the edge of the retina: plain fixed reference up to the first, layers from the second
    MAX_MISSES = 30        # failed registrations in a row (1 s) before the reference is given up
    SLOW = 0.25            # adaptation rate below what is taken for a shadow but is not the tool (see adapt)

    def __init__(self, path: str | None = None, size: int = 1080, align: bool = False, exposure: bool = False):
        self.size, self.align, self.exposure = size, align, exposure
        self.v: np.ndarray | None = None            # reference V with the retina where it was learned
        self.bgr: np.ndarray | None = None          # float32 colour background (for chromaticity tests)
        self.state = "none"
        self.disc: tuple[float, float, float] | None = None   # eye circle found in the background (fixed)
        self._samples: list[np.ndarray] = []
        self._clear()
        if path:
            img = cv2.imread(path)
            if img is not None:
                self.set_image(img)

    def _clear(self) -> None:
        self.alignment = "waiting" if self.align else "off"
        self.offset_px = 0.0                        # how far the retina currently is from the reference
        self.gain = 1.0
        self.aligned_v: np.ndarray | None = None    # the reference below the last frame
        self._low = None                            # illumination layer, frame coordinates
        self._inside = self._core = None            # 0..1 weight of the layers (0 at the rim), and where it is > 0
        self._texture = self._seen = None           # texture layer in reference coordinates, with room around
        self._reg: Registration | None = None
        self._warp = np.eye(2, 3, dtype=np.float32)
        self._misses = self._n = 0

    @property
    def extended(self) -> np.ndarray | None:
        """The texture layer with everything seen so far (grey; mid grey = no texture / not seen)."""
        return None if self._texture is None else self._texture * 128

    def set_image(self, bgr: np.ndarray) -> None:
        if bgr.shape[0] != self.size or bgr.shape[1] != self.size:
            bgr = cv2.resize(bgr, (self.size, self.size))
        self._clear()
        self.v = value_channel(bgr)
        self.bgr = cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), 1.5)
        self.disc = find_eye_disc(bgr)
        self.state = "static"
        if not self.align:
            return
        retina = alignment_mask(bgr)
        self._low, _ = self._illumination(self.v, retina)
        # The rim of the view darkens too steeply for the illumination layer and must not travel with the
        # texture: towards the edge of the retina the reference fades into the plain per-pixel one.
        edge = cv2.distanceTransform(cv2.copyMakeBorder(retina, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3)
        self._inside = np.clip((edge[1:-1, 1:-1] - self.RIM[0]) / (self.RIM[1] - self.RIM[0]), 0, 1)
        self._core = core = (self._inside > 0).astype(np.uint8)
        self._pad = pad = self.size // 4
        texture = np.where(core > 0, self.v / np.maximum(self._low, 1), 1).astype(np.float32)
        self._texture = cv2.copyMakeBorder(texture, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=1)
        self._seen = cv2.copyMakeBorder(core, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        self._reg = Registration(bgr, core)
        if not self._reg.usable:
            self.alignment = "no landmarks"

    def _illumination(self, v: np.ndarray, mask: np.ndarray, k: int = 4):
        """V at large scale from the pixels in `mask` only -> (illumination, share of the window in the mask)."""
        small = lambda img: cv2.resize(img, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        weight = cv2.GaussianBlur(small(mask.astype(np.float32)), (0, 0), self.SIGMA / k)
        low = cv2.GaussianBlur(small(v * mask), (0, 0), self.SIGMA / k) / np.maximum(weight, 1e-3)
        low[weight < 0.05] = 0
        full = lambda img: cv2.resize(img, v.shape[::-1], interpolation=cv2.INTER_LINEAR)
        return full(low), full(weight)

    def reset(self) -> None:
        self.v, self.bgr, self.state, self.disc, self._samples = None, None, "none", None, []
        self._clear()

    # -- registration ----------------------------------------------------
    def _register(self, bgr: np.ndarray) -> bool:
        warp = self._reg(bgr, self._warp)
        if warp is None:
            return False
        centre = np.array([self.size / 2, self.size / 2, 1.0])
        offset = float(np.linalg.norm(warp @ centre - centre[:2]))
        if offset > self.size * .2:                 # further than the reference has room for
            return False
        self._warp, self.offset_px = warp, offset
        return True

    def _to_frame(self) -> np.ndarray:
        """Texture px -> frame px."""
        warp = self._warp.copy()
        warp[:, 2] -= warp[:, :2] @ np.array([self._pad, self._pad], np.float32)
        return warp

    # -- online learning -------------------------------------------------
    def add_sample(self, bgr: np.ndarray, n_needed: int = 30) -> bool:
        """Collect frames; once enough exist build the background as a per-pixel bright percentile."""
        self.state = "learning"
        self._samples.append(bgr.copy())
        if len(self._samples) < n_needed:
            return False
        samples, self._samples = self._samples, []
        if self.align:
            samples = self._aligned_samples(samples)
        self.set_image(np.percentile(np.stack(samples), 80, axis=0).astype(np.uint8))
        return True

    def _aligned_samples(self, samples: list[np.ndarray]) -> list[np.ndarray]:
        """The retina may move while the background is learned: bring every sample onto the middle one first, or
        the percentile smears the vessels (they would then show as shadows). Only the retina is moved."""
        base = samples[len(samples) // 2]
        retina = alignment_mask(base)
        reg = Registration(base, retina)
        if not reg.usable:
            return samples
        out, warp, size = [], None, (self.size, self.size)
        for sample in samples:
            warp = reg(sample, warp)
            if warp is None:
                continue
            moved = cv2.warpAffine(sample, cv2.invertAffineTransform(warp), size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
            out.append(np.where((retina & alignment_mask(moved))[..., None] > 0, moved, sample))
        return out if len(out) >= len(samples) // 2 else samples

    def adapt(self, bgr: np.ndarray, tool_mask: np.ndarray, keep: np.ndarray | None = None,
              alpha: float = 0.02) -> None:
        """Slowly follow illumination changes where no tool/shadow is (`tool_mask` = 0). With `keep` (the tool
        that was actually found), the rest of `tool_mask` follows too, `SLOW` times slower: something that was in
        view while the reference was learned would otherwise look like a shadow for ever, as would a wrong
        reference never be corrected because it is taken for a shadow."""
        if self.v is None:
            return
        self._n += 1
        every = 6 if self.align else 3           # 10 (5) updates/s are plenty for slow drift, and much cheaper
        if self._n % every:
            return
        alpha *= every
        free = cv2.erode(1 - tool_mask, np.ones((9, 9), np.uint8))
        slow = None if keep is None else (1 - free) * (1 - np.minimum(keep, 1))
        v = value_channel(bgr)
        for mask, rate in ((free, alpha), (slow, alpha * self.SLOW)):
            if mask is not None:
                cv2.accumulateWeighted(bgr, self.bgr, rate, mask)
                cv2.accumulateWeighted(v, self.v, rate, mask)
        if not self.align or self.alignment not in ("aligned", "no landmarks"):
            return
        coloured = alignment_mask(bgr)
        retina = free * coloured
        low, weight = self._illumination(v, retina)
        sure = (weight > 0.5).astype(np.uint8)
        cv2.accumulateWeighted(low, self._low, alpha, sure)
        if slow is not None:
            low, weight = self._illumination(v, (free | slow) * coloured)
            cv2.accumulateWeighted(low, self._low, alpha * self.SLOW, (weight > 0.5).astype(np.uint8) * (1 - sure))
        # Texture: only the part of the layer the frame currently lies on.
        to_texture = cv2.invertAffineTransform(self._warp)
        to_texture[:, 2] += self._pad
        n, limit = self.size, self._seen.shape[0]
        corners = cv2.transform(np.float32([[[0, 0], [n, 0], [0, n], [n, n]]]), to_texture)[0]
        x0, y0 = np.clip(np.floor(corners.min(0)).astype(int), 0, limit)
        x1, y1 = np.clip(np.ceil(corners.max(0)).astype(int), 0, limit)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        to_texture[:, 2] -= (x0, y0)
        size, part = (int(x1 - x0), int(y1 - y0)), (slice(y0, y1), slice(x0, x1))
        seen, texture = self._seen[part], self._texture[part]
        move = lambda mask: cv2.warpAffine(mask * coloured * self._core, to_texture, size, flags=cv2.INTER_NEAREST)
        now = cv2.warpAffine(v / np.maximum(self._low, 1), to_texture, size)
        retina = move(free)
        fresh = retina & (1 - seen)                 # retina that came into view: take it as it is
        if cv2.countNonZero(fresh):
            cv2.copyTo(now, fresh, texture)
            seen |= fresh
        cv2.accumulateWeighted(now, texture, alpha, retina)
        if slow is not None:
            cv2.accumulateWeighted(now, texture, alpha * self.SLOW, move(slow) & seen)

    def reference(self, bgr: np.ndarray) -> tuple[np.ndarray, bool]:
        """Returns (reference V, is_background_model)."""
        if self.v is None:
            return local_max_value(bgr), False
        ref = self.v
        if self.align:
            if self._reg.usable:
                if self._register(bgr):
                    self._misses, self.alignment = 0, "aligned"
                else:
                    self._misses += 1
                    self.alignment = "lost"
            if self._misses > self.MAX_MISSES:       # the last transform is long out of date: plain reference
                self._warp, self.offset_px = np.eye(2, 3, dtype=np.float32), 0.0
                self.aligned_v = self.v
                return self.v, True
            layers = self._low * cv2.warpAffine(self._texture, self._to_frame(), (self.size, self.size),
                                                borderMode=cv2.BORDER_CONSTANT, borderValue=1)
            ref = self.v + self._inside * (layers - self.v)
        if self.exposure:
            # An exposure change darkens the whole retina, a shadow only a part of it.
            current = value_channel(bgr[::8, ::8])
            sampled = ref[::8, ::8]
            usable = (sampled > 40) & (cv2.cvtColor(bgr[::8, ::8], cv2.COLOR_BGR2HSV)[..., 1] > 150)
            if np.count_nonzero(usable) > sampled.size * .1:
                self.gain = float(np.clip(np.median(current[usable] / np.maximum(sampled[usable], 1)), .5, 2))
                ref = ref * self.gain
        self.aligned_v = ref
        return ref, True
