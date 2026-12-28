"""The rod's shadow where the network does not see all of it: from the rod's length and the image itself.

A rod end in the image can be at any depth of its camera ray; the other end is then on its own ray at the rod's length
from it. That leaves about 200 poses, each with a computed shadow. They are weighed by
* the retina: dark all along the shadow, bright just past its ends; rod, metal and the rim say nothing,
* the thin strip of shadow beside a rod that covers it: where it stops, the covered end is,
* the network's peaks near its ends; no peak costs little where the rod covers the end,
* the pose before: how far the rod can have moved in space, judging by its movement in the image.
Where the rod lay before settles most of what is covered: while enough of its ends and its shadow's ends are seen where
they were, it lies still, and rod and shadow stay (see _Rest).
Reported only while nearly all belief lies on one place for both ends. Where the network sees both ends, on the light's
rays, at the rod's length and not far from the computed place, they are taken as they are. The length is learnt while
running; until then it is that of the simulator's rod. See the README.

All px are those of a 1080 px square, times in s."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .rodcv import _grey_mask, darkness, rod_mask

LENGTHS = 300           # so many of the last measured lengths count
FEWEST = 30             # before that the simulator's rod is assumed, ...
ROD = 2.88              # mm: ... this long, ...
DENY = 5                # ... unless so many views say it is another one
SPREAD = 0.1            # nor while they disagree more than this (median deviation): the geometry does not fit
WRONG = 0.25            # a length this far off is not the rod
MEET, MEET_CLEAR = 40.0, 20.0   # px by which camera ray and light ray may miss: to be its shadow / to learn the length
APART = 50.0            # px: further from the computed place than this, a peak of the network was something else (the
                        # computed place itself can be 30-40 px off)
STILL = 5.0             # px: one end covered, the other moved less than this -> the rod lies still
WIDE, BELIEF = 18.0, 0.95       # that share of the belief lies within so many px, for each end
PEAK, CLEAR = 0.2, 0.5  # score of a peak that may take the place of the computed end / that corrects the geometry
SHADOW_STILL = 8.0      # px: the same for a shadow end
CALM = 1.3              # s over which a rod that lies still is averaged
SLOW = 1.5              # s: the same for an end that can only be computed: that place wanders by 20 px while nothing moves
DOUBT = 0.3             # s that image or network must contradict a resting rod before it counts as moved
RIDGE = 5.0             # so many shadow ends does the first guess (geometry right as it is) count
STEP = 0.133            # s between frames the weights were chosen for; faster frames count less each
MEMORY = 2.0            # s without the rod: start afresh
USUAL = 180.0           # px: length of shadow at which its darkness counts as it is; a longer one has more to show
STRIP, INSIDE, OUTSIDE = 0.8, 11.0, 21.0   # beside the rod darker than this share of the retina next to it: shadow; px from the
                        # shadow's axis that are surely in it / surely not
SIDE = 270              # px of the brightness map
UNKNOWN = 255
_ALONG = np.linspace(0.12, 0.88, 10)[:, None]
_PAST = np.array([22.0, 30.0, 38.0])


def brightness(bgr: np.ndarray) -> np.ndarray:
    """Square image -> SIDE px map: 200 = as bright as the surroundings, UNKNOWN = rod, metal or outside the eye."""
    im = cv2.resize(bgr, (2 * SIDE, 2 * SIDE), interpolation=cv2.INTER_AREA)
    d = np.clip(darkness(im, 7, 61) * 200, 0, 250).astype(np.uint8)
    d[cv2.dilate(rod_mask(im) | _grey_mask(im), np.ones((5, 5), np.uint8)) > 0] = UNKNOWN
    d[im.max(2) < 30] = UNKNOWN
    return d[::2, ::2]


def _look(light: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Brightness at places [..., 2], NaN where nothing can be said."""
    q = np.clip(np.round(p * SIDE / 1080).astype(int), 0, SIDE - 1)
    v = light[q[..., 1], q[..., 0]].astype(np.float32)
    v[(v == UNKNOWN) | (np.linalg.norm(p - 540, axis=-1) > 524)] = np.nan
    return v


def _middle(v: np.ndarray) -> np.ndarray:
    """Median of three [n, 3], NaN ignored (all NaN: NaN)."""
    v = np.sort(v, axis=1)                              # NaN last
    n = np.isfinite(v).sum(1)
    return np.where(n == 3, v[:, 1], np.where(n == 2, (v[:, 0] + v[:, 1]) / 2, v[:, 0]))


def _dark_along(light: np.ndarray, sh: np.ndarray) -> np.ndarray:
    """Is the retina dark along each shadow [n, 2, 2]? Compared with both sides, too: far from the lamp shadows are faint."""
    u = sh[:, 1] - sh[:, 0]
    u = np.stack([-u[:, 1], u[:, 0]], 1) / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1)
    p = sh[:, None, 0] + _ALONG * (sh[:, None, 1] - sh[:, None, 0])
    v, sides = _look(light, p), np.stack([_look(light, p + w * u[:, None]) for w in (-44, 44)])
    n = np.isfinite(sides).sum(0)
    beside = np.where(n > 0, np.nansum(sides, 0) / np.maximum(n, 1), 175)
    say = np.where((v < 146) | (v < beside - 14), 0.6, np.where((v < 162) | (v < beside - 7), 0.0, -0.8))
    # else a shadow that hides behind the rod loses against a shorter one: the same number of places, more of them in sight
    much = np.clip(np.linalg.norm(sh[:, 1] - sh[:, 0], axis=1) / USUAL, 0.3, 2.0)
    return np.where(np.isnan(v), 0.0, say).sum(1) * much


def _dark_past(light: np.ndarray, sh: np.ndarray) -> np.ndarray:
    """Does the shadow go on past its ends? 0 (no) .. 1 for each, summed."""
    u = sh[:, 1] - sh[:, 0]
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1)
    out = 0.0
    for e, way in ((0, -1), (1, 1)):
        o, i = (_middle(_look(light, sh[:, None, e] + s * way * _PAST[:, None] * u[:, None])) for s in (1, -1))
        out = out + np.where(np.isfinite(o) & np.isfinite(i), np.clip((i + 14 - o) / 28, 0, 1), 0.35)
    return out


def beside_rod(bgr: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Places [n, 2] just beside the rod, every 8 px on both sides, and whether they lie in a shadow. Full resolution: where
    the rod covers its shadow only 2-6 px of it show, which the brightness map has lost."""
    k = bgr.shape[0] / 1080
    u = ends[1] - ends[0]
    n = max(np.linalg.norm(u), 1.0)
    u = u / n
    w = np.array([-u[1], u[0]])
    lo = np.floor((ends.min(0) - 50) * k).astype(int).clip(0)
    hi = np.ceil((ends.max(0) + 50) * k).astype(int)
    part = bgr[lo[1]:hi[1], lo[0]:hi[0]]
    if min(part.shape[:2]) < 5:
        return np.empty((0, 2)), np.empty(0, bool)
    red, metal, v = rod_mask(part) > 0, _grey_mask(part) > 0, part.max(2).astype(np.float32)
    along, across = np.arange(14.0, n - 13, 8.0), np.arange(6.0, 46.0)
    places, dark = [], []
    for way in (w, -w):
        p = ends[0] + along[:, None, None] * u + across[None, :, None] * way
        q = np.round(p * k - lo).astype(int)
        ok = ((q >= 0) & (q < np.array(part.shape[1::-1]))).all(-1)
        x, y = q[..., 0].clip(0, part.shape[1] - 1), q[..., 1].clip(0, part.shape[0] - 1)
        rod, val = red[y, x], np.where(ok & ~metal[y, x], v[y, x], np.nan)
        for i in range(len(along)):
            on = np.flatnonzero(rod[i, :24])
            if not len(on):
                continue                                # something lies over the rod
            e = on[-1]
            near, far = val[i, e + 1:e + 5], val[i, e + 12:e + 22]
            if np.isfinite(near).all() and np.isfinite(far).sum() >= 6 and np.nanmedian(far) > 40:
                places.append(p[i, e + 3])
                dark.append(near.min() < STRIP * np.nanmedian(far))
    return np.array(places).reshape(-1, 2), np.array(dark, bool)


def _fits_beside(sh: np.ndarray, places: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """Shadow beside the rod that a pose does not explain, and shadow that should show there and does not: 0 or less."""
    if not len(places):
        return np.zeros(len(sh))
    a, u = sh[:, None, 0], (sh[:, 1] - sh[:, 0])[:, None]
    n = np.maximum(np.linalg.norm(u, axis=2), 1)
    t = ((places[None] - a) * u).sum(2) / n
    off = np.abs((places[None, :, 0] - a[..., 0]) * u[..., 1] - (places[None, :, 1] - a[..., 1]) * u[..., 0]) / n
    past = np.maximum(np.maximum(-t, t - n), 0)
    inside = (off < INSIDE) & (t > 14) & (t < n - 14)
    return -0.5 * ((dark & ((off > OUTSIDE) | (past > 6))).sum(1) + (~dark & inside).sum(1)).astype(float)


def _peaks(sh: np.ndarray, ends: np.ndarray, peak: np.ndarray, score: np.ndarray) -> np.ndarray:
    v = np.zeros(sh.shape[:2])
    for q, s in zip(peak, score):
        if s < CLEAR and np.linalg.norm(ends - q, axis=1).min() < 18:
            continue                                    # that is the rod's own end
        v = np.maximum(v, s * np.exp(-0.5 * (np.linalg.norm(sh - q, axis=-1) / 9) ** 2))
    a, b = ends
    t = np.clip(((sh - a) @ (b - a)) / max((b - a) @ (b - a), 1), 0, 1)
    behind = np.linalg.norm(sh - (a + t[..., None] * (b - a)), axis=-1) < 14
    outside = np.linalg.norm(sh - 540, axis=-1) > 530
    return np.log(np.maximum(v, np.where(behind, 0.12, np.where(outside, 0.06, 0.03)))).sum(1)


def _apart(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b, axis=1).max())


class _Rest:
    """Where rod and shadow were last. A covered end is reported by the network where the cover starts, or anywhere; the
    ends still in sight tell whether the rod moved at all."""

    def __init__(self, ends: np.ndarray, shadow: np.ndarray, now: float, peak: np.ndarray, peak_score: np.ndarray):
        self.ends, self.shadow, self.now = ends.copy(), shadow.copy(), now
        d = np.linalg.norm(shadow[:, None] - peak[None], axis=2)
        self.known = [bool(((d[k] < SHADOW_STILL) & (peak_score >= CLEAR)).any()) for k in (0, 1)]     # seen, or computed only
        self.since = now
        self.doubt = None                                   # since when something contradicts it

    def order(self, ends: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The ends in the order used here, judged by the one that fits best."""
        d = np.linalg.norm(self.ends[:, None] - ends[None], axis=2)
        i, k = np.unravel_index((d + 1000 * (score < 0.3)).argmin(), (2, 2))
        return (ends, score) if i == k else (ends[::-1], score[::-1])

    def _cut_short(self, k: int, q: np.ndarray) -> bool:
        """Is `q` on the resting rod, before its end k? Then something covers that end."""
        a, u = self.ends[1 - k], self.ends[k] - self.ends[1 - k]
        n = max(np.linalg.norm(u), 1.0)
        t, off = (q - a) @ u / n, abs((q - a)[0] * u[1] - (q - a)[1] * u[0]) / n
        return bool(off < STILL + 3 and 0 < t < n)

    def still(self, ends, score, peak, peak_score, least: float) -> tuple[np.ndarray, list] | None:
        """(which rod ends, which peaks) are where they were, None: the rod moved, or too little of it is seen."""
        at = (np.linalg.norm(ends - self.ends, axis=1) < STILL) & (score >= least)
        if any(not at[k] and score[k] >= CLEAR and not self._cut_short(k, ends[k]) for k in (0, 1)):
            return None
        d = np.where(peak_score >= CLEAR, np.linalg.norm(self.shadow[:, None] - peak[None], axis=2), np.inf)
        same = [int(d[k].argmin()) if d[k].min() < SHADOW_STILL else None for k in (0, 1)]
        return (at, same) if at.sum() + sum(i is not None for i in same) >= 2 else None

    def contradicted(self, yes: bool, now: float) -> bool:
        if not yes:
            self.doubt = None
        elif self.doubt is None:
            self.doubt = now
        return self.doubt is not None and now - self.doubt >= DOUBT

    def follow(self, old: np.ndarray, new: np.ndarray, reach: float, now: float) -> np.ndarray:
        """Average while it lies still; the further off, the faster it follows, so a slow drift does not end in a jump."""
        w = max((np.linalg.norm(new - old) / reach) ** 2, (now - self.now) / CALM)
        return old + min(w, 1.0) * (new - old)


class RodPoser:
    def __init__(self, least_rod: float = 0.3, least: float = 0.2):
        self.least_rod, self.least = least_rod, least       # score a rod end / a shadow end needs
        self.geo = None
        self.reset()

    def reset(self) -> None:
        self._lengths: deque[float] = deque(maxlen=LENGTHS)
        self._forget()

    def _forget(self) -> None:
        self._ends: np.ndarray | None = None                # the rod's ends in the last frame, in the order used here
        self._rest: _Rest | None = None
        self._taught: np.ndarray | None = None              # the shadow the correction was last learnt from
        self._belief: tuple | None = None                   # poses, their weights, the ends, when
        self._A, self._B = np.eye(3) * RIDGE, np.zeros((3, 2))     # what is left between geometry and image: a linear fit

    def calibrate(self, geo) -> None:
        if geo is not self.geo:
            if self.geo is not None and geo is not None and geo.re != self.geo.re:
                self._lengths.clear()                       # another size of eye: all lengths change
            self.geo = geo
            self._forget()

    @property
    def length(self) -> float | None:
        a = np.array(self._lengths)
        if len(a) < FEWEST:
            return None if len(a) >= DENY and abs(np.median(a) / ROD - 1) > WRONG else ROD
        m = float(np.median(a))
        return m if np.median(np.abs(a - m)) < SPREAD * m else None

    def _shadow(self, pose: np.ndarray) -> np.ndarray:
        return self.geo.project(self.geo.cast(pose))

    def _measure(self, ends: np.ndarray, shadow: np.ndarray) -> tuple[float, float]:
        """Length of the rod if this is its shadow, and by how many px the rays miss each other (worse end)."""
        at, off = [], 0.0
        for ray, s in zip(self.geo.along_ray(ends), shadow):
            d = np.linalg.norm(self._shadow(ray) - s, axis=1)
            k = int(np.argmin(d))
            at.append(ray[k])
            off = max(off, float(d[k]))
        return float(np.linalg.norm(at[0] - at[1])), off

    def _poses(self, ends: np.ndarray, length: float) -> np.ndarray:
        """[n, 2, 3]: all places inside the eye where the rod, seen at `ends`, has its length."""
        a, b = self.geo.along_ray(ends)
        a = a[np.linalg.norm(a, axis=1) <= self.geo.re + 0.05]
        a = a[::max(1, len(a) // 90)]
        if not len(a):
            return np.empty((0, 2, 3))
        d = np.linalg.norm(a[:, None] - b[None], axis=2) - length
        d[:, np.linalg.norm(b, axis=1) > self.geo.re + 0.05] = np.nan
        with np.errstate(invalid="ignore"):
            i, k = np.nonzero(d[:, :-1] * d[:, 1:] <= 0)
        w = np.abs(d[i, k]) / np.maximum(np.abs(d[i, k]) + np.abs(d[i, k + 1]), 1e-9)
        cross = np.stack([a[i], b[k] + (b[k + 1] - b[k]) * w[:, None]], 1)
        far = np.where(np.isfinite(d), np.abs(d), np.inf)
        k = far.argmin(1)                               # not quite reached: it lies across the view
        lies = np.setdiff1d(np.flatnonzero(far[np.arange(len(a)), k] < 0.12 * length), i)
        return np.concatenate([cross, np.stack([a[lies], b[k[lies]]], 1)])

    def _whole(self, ends: np.ndarray, rod_score: np.ndarray) -> np.ndarray | None:
        """The rod's ends; one of them covered and the other where it was: the rod lies still."""
        last = self._ends
        if rod_score.min() >= self.least_rod:
            if last is not None and np.linalg.norm(ends - last) > np.linalg.norm(ends[::-1] - last):
                return ends[::-1].copy()
            return ends.copy()
        if last is None or rod_score.max() < self.least_rod:
            return None
        return last if np.linalg.norm(last - ends[rod_score.argmax()], axis=1).min() < STILL else None

    def _computed(self, ends, peak, score, image, now, length) -> np.ndarray | None:
        poses = self._poses(ends, length)
        if not len(poses):
            return None
        raw = self._shadow(poses)
        fix = np.linalg.solve(self._A, self._B)
        sh = raw + np.concatenate([(raw - 540) / 540, np.ones((*raw.shape[:-1], 1))], -1) @ fix
        good = np.isfinite(sh).all((1, 2))
        poses, raw, sh = poses[good], raw[good], sh[good]
        if not len(poses):
            return None
        light = brightness(image)
        say = _fits_beside(sh, *beside_rod(image, ends)) + 1.5 * _peaks(sh, ends, peak, score) + _dark_along(light, sh) - 1.4 * _dark_past(light, sh)
        dt = STEP if self._belief is None else max(now - self._belief[3], 1e-3)
        p = np.exp((say - say.max()) * min(dt / STEP, 1.0))
        if self._belief is not None and dt <= MEMORY:
            was, w, there, _ = self._belief
            moved = np.linalg.norm(ends - there, axis=1).max() / 45                 # px -> mm, about
            far = np.linalg.norm(was[:, None] - poses[None], axis=3).max(2)
            can = 0.08 * min(np.sqrt(dt / STEP), 1.0) + 1.2 * moved + 0.15 * max(dt - 0.14, 0)
            p = (w @ ((1 + (far / can) ** 2) ** -2 + 1e-5)) * p
        p /= p.sum()
        self._belief = (poses, p, ends, now)
        best = int(p.argmax())
        near = np.linalg.norm(sh - sh[best], axis=2) <= WIDE
        if min(p[near[:, e]].sum() for e in (0, 1)) < BELIEF:
            return None
        got = sh[best].copy()
        d = np.linalg.norm(got[:, None] - peak[None], axis=2)
        if score.min() >= CLEAR and d.min(1).max() <= WIDE and d[0].argmin() != d[1].argmin():
            v = np.concatenate([(raw[best] - 540) / 540, np.ones((2, 1))], 1)
            seen = peak[d.argmin(1)]
            # every place counts once: a rod that lies still for minutes shows two places only, and three numbers fitted to
            # two places run away elsewhere in the image
            if self._taught is None or _apart(seen, self._taught) >= STILL:
                self._taught = seen
                self._A = self._A * 0.998 + v.T @ v + 0.002 * RIDGE * np.eye(3)
                self._B = self._B * 0.998 + v.T @ (seen - raw[best])
        for e in (0, 1):
            seen = np.where(score >= PEAK, d[e], np.inf)
            if seen.min() <= WIDE:
                got[e] = peak[seen.argmin()]
        return got

    def __call__(self, ends: np.ndarray, rod_score: np.ndarray, shadow: np.ndarray, score: np.ndarray, on_ray: bool,
                 image, now: float) -> tuple[np.ndarray | None, np.ndarray | None]:
        """ends, shadow: the network's two best peaks for the rod's ends and for its shadow's, paired, and their scores;
        on_ray: both lie on the light's rays; image(): the square picture. -> the rod's ends (None: not seen) and the shadow
        ends they cast (None: not known)."""
        seen = rod_score.min() >= self.least_rod
        full = seen and on_ray and score.min() >= self.least
        if full:
            long, off = self._measure(ends, shadow)
            if off <= MEET_CLEAR:
                self._lengths.append(long)
        length = self.length
        if length is None:                                  # as without this module
            return (ends if seen else None), (shadow if full else None)
        if self._belief is not None and now - self._belief[3] > MEMORY:
            self._ends = self._belief = None
        if self._rest is not None and not 0 <= now - self._rest.now <= MEMORY:
            self._rest = None
        if self._rest is not None:
            got = self._resting(ends, rod_score, shadow, score, full and off <= MEET and abs(long / length - 1) <= WRONG,
                                image, now, length)
            if got is not None:
                return got
        ends_, shadow_ = self._moving(ends, rod_score, shadow, score, full, long if full else 0, off if full else 0,
                                      image, now, length)
        if ends_ is not None and shadow_ is not None:
            self._rest = _Rest(ends_, shadow_, now, shadow, score)
        if shadow_ is None and rod_score.min() < self.least_rod <= rod_score.max() and score.min() >= CLEAR:
            return ends_, shadow.copy()                     # a rod end is covered, its shadow is not: both ends seen clearly
        return ends_, shadow_

    def _resting(self, ends, rod_score, peak, score, fits, image, now, length):
        """(ends, shadow) if the rod lies where it was, else None."""
        r = self._rest
        ends, rod_score = r.order(ends, rod_score)
        seen = r.still(ends, rod_score, peak, score, self.least_rod)
        if seen is None:                                    # maybe one bad frame: the place is kept until a new one is known
            return None
        at, same = seen
        whole = np.stack([ends[k] if at[k] else r.ends[k] for k in (0, 1)])
        got = self._computed(whole, peak, score, image(), now, length)
        self._ends = whole
        if fits and at.all() and score.min() >= CLEAR:      # both seen clearly: that goes before what is remembered
            pair = min(([0, 1], [1, 0]), key=lambda o: _apart(peak[o], r.shadow))
            if _apart(peak[pair], r.shadow) <= APART:
                same = pair
        both = None not in same
        other = min(_apart(peak, r.shadow), _apart(peak[::-1], r.shadow)) if fits and at.all() else 0.0
        most = at.sum() + sum(i is not None for i in same) >= 3     # then only the unseen end is in doubt: it glides over
        doubted = r.contradicted(not both and (other > WIDE or (got is not None and _apart(got, r.shadow) > WIDE)), now)
        if doubted and (other > WIDE or not most):
            self._rest = None
            return None
        for k in (0, 1):
            if at.all() and not r.known[k] and same[k] is None:       # computed so far, now seen a little off?
                free = [i for i in (0, 1) if i != same[1 - k] and score[i] >= CLEAR]
                if not free:
                    continue
                i = min(free, key=lambda i: np.linalg.norm(peak[i] - r.shadow[k]))
                new = r.shadow.copy()
                new[k] = peak[i]
                if _apart(new, r.shadow) <= APART and np.linalg.norm(whole - new[k], axis=1).min() > WIDE:
                    long, off = self._measure(whole, new)
                    if off <= MEET and abs(long / length - 1) <= WRONG:
                        r.shadow, same[k] = new, i
        drift = max([np.linalg.norm(ends[k] - r.ends[k]) for k in (0, 1) if at[k]], default=0.0) / STILL
        ease = min(max((now - r.now) / max(min(SLOW, now - r.since), 1e-3), drift ** 2), 1.0)      # the mean at first; quick if the rod drifts
        ease = max(ease, 0.3) if doubted else ease
        for k in (0, 1):
            r.known[k] = r.known[k] or same[k] is not None
            if at[k]:
                new = r.follow(r.ends[k], ends[k], STILL, now)
                if same[k] is None:
                    r.shadow[k] += new - r.ends[k]          # an unseen shadow end drifts along with its rod end
                r.ends[k] = new
            if same[k] is not None:
                r.shadow[k] = r.follow(r.shadow[k], peak[same[k]], SHADOW_STILL, now)
            elif got is not None and (doubted or np.linalg.norm(got[k] - r.shadow[k]) <= WIDE):
                r.shadow[k] += max(ease, min((np.linalg.norm(got[k] - r.shadow[k]) / WIDE) ** 2, 0.3)) * (got[k] - r.shadow[k])
        r.now = now
        return r.ends.copy(), r.shadow.copy()

    def _moving(self, ends, rod_score, shadow, score, full, long, off, image, now, length):
        whole = self._whole(ends, rod_score)
        if whole is None:
            return None, None
        self._ends = whole
        got = self._computed(whole, shadow, score, image(), now, length)
        if full and off <= MEET and abs(long / length - 1) <= WRONG:
            mine = got if got is None or np.linalg.norm(whole - ends) < 1e-6 else got[::-1]
            if mine is None or np.linalg.norm(mine - shadow, axis=1).max() <= APART:
                return ends, shadow
        return whole, got
