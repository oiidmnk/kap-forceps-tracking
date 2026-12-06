"""Pick the forceps and shadow tips among the peaks of the heatmaps instead of trusting each channel's strongest one.

The two channels of a pair (left/right jaw) often fire on the same jaw, while the other jaw only shows up as a weaker,
second peak in one of them. Four things tell the right picture apart:

* every strong peak wants an explanation,
* the shadows of jaws that open across the tool are the jaws' gap apart, slightly enlarged (measured 0.9 .. 1.5 x),
* the tool does not jump between two frames,
* a tip that is hidden (one jaw behind the other, a shadow tip behind the tool or in another shadow) is where the
  other three points say,
* a shadow lies on the ray from the light through the tip that casts it (`Light`, learned while running).

All lengths are px of the 1080 px eye-circle frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

MERGE = 8.0             # peaks of the two channels this close are the same spot
FLOOR = 0.03            # weaker peaks are noise
KAPPA = (0.9, 1.5)      # shadow gap / jaw gap
LABEL = (1.0, 0.5)      # weight of "this channel, not its twin, fired here": jaws, shadows (the shadows are confused more)
GEOM_CAP = 3.0          # most a shadow pair can lose for not matching the jaws (a wrong peak, not a wrong tool)
MOVE_CAP = 2.0          # ... a spot for being far from where the tip was (the tool may really have moved)
OPEN = 12.0             # jaws further apart than this are open
MAX_GAP = 110.0         # no jaws open this far: a "tip" that far from the other one is something else
ACROSS = 0.5            # |cos| between jaw gap and heading up to which the jaws open across the tool
KEEP = (0.1, 0.05)      # a jaw / shadow tip seen last frame is kept down to this score ...
TRACK = 15.0            # ... within this distance of where it was
SUPPORT = 8.0           # a weak shadow peak this close to where the jaws say it must be counts
INFER = 0.2             # a shadow tip must be this certain to place the hidden one from it
RAY = 8.0               # deg a shadow may be off the ray light -> tip (measured: half of them within 1.2, 90 % within 4.5)
RAY_CAP = 3.0           # most a shadow can lose for being off its ray
SURE = 0.5              # a shadow tip this certain is believed even off the ray (the light may have moved)


@dataclass
class Picked:
    xy: list                        # 4 x (x, y) | None: left tip, right tip, left shadow, right shadow
    score: list                     # evidence of the spot (the stronger of the pair's two channels)
    kappa: float | None = None      # shadow gap / jaw gap when the jaws are open
    residual: float | None = None   # px the shadow gap misses the scaled jaw gap by
    inferred: tuple = ()            # rows that were not seen but follow from the other three
    right_owns: bool = False        # the left row's shadow spot is stronger in the right channel


def spots(xy_a, sc_a, xy_b, sc_b):
    """Peaks of the two channels of a pair -> spots: xy [N,2], score [N,2] (per channel), strongest first."""
    peaks = sorted([(float(s), 0, p) for p, s in zip(xy_a, sc_a)] + [(float(s), 1, p) for p, s in zip(xy_b, sc_b)],
                   key=lambda t: -t[0])
    xy, sc = [], []
    for s, ch, p in peaks:
        if s < FLOOR:
            break
        for i, q in enumerate(xy):
            if np.hypot(p[0] - q[0], p[1] - q[1]) < MERGE:
                sc[i][ch] = max(sc[i][ch], s)
                break
        else:
            xy.append(np.asarray(p, np.float64))
            sc.append([0.0, 0.0])
            sc[-1][ch] = s
    return np.array(xy, np.float64).reshape(-1, 2), np.array(sc, np.float64).reshape(-1, 2)


def _pairs(xy, sc, label):
    """All ordered (left, right) choices among the spots, the same spot twice included (closed jaws): index arrays
    i, j and the score of each choice: evidence of the two spots, whether their own channel fired there, and what
    the spots left over cost (a strong peak that is nothing is unlikely)."""
    n = len(xy)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    e = sc.max(1)
    own = np.log((sc + 0.05) / (e[:, None] + 0.05))
    nothing = np.log(1 - np.minimum(e, 0.995))
    rest = nothing.sum() - nothing[i] - np.where(i == j, 0.0, nothing[j])
    return i, j, np.log(e[i]) + np.log(e[j]) + label * (own[i, 0] + own[j, 1]) + rest


def _across(left, right, junction, limit=ACROSS):
    """Do the jaws open across the tool in the image (gap perpendicular to the heading junction -> tips)? Then both
    tips are at the same height and their shadows are the same gap apart. Jaws that open along the heading are one
    above the other: their shadows can be anywhere along the light's direction, even on top of each other."""
    left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
    gap, h = right - left, (left + right) / 2 - np.asarray(junction, np.float64)
    cos = np.abs((gap * h).sum(-1)) / np.maximum(np.linalg.norm(gap, axis=-1) * np.linalg.norm(h, axis=-1), 1e-6)
    return cos < limit


class Light:
    """Where the light is in the image. A shadow lies on the line from the light through the point that casts it,
    whatever the height of the point and the shape of the retina - so in the image all lines tip -> shadow meet in
    one point, the image of the light (it may lie outside the frame). Measured on every recording: half of the
    certain shadow tips are within 1.2 deg of that ray, and so are the rod's shadow ends, which were not used to find
    the point. One direction for all (a far away light) misses by 7 .. 9 deg.

    The point is fitted to the last `keep` certain lines (the worst fifth is not trusted), so it follows a lamp that
    is moved; while the lines disagree or do not say where the light is seen from a tip, the tolerance grows."""

    def __init__(self, keep: int = 1500, least: int = 60, every: int = 15):
        self.least, self.every = least, every
        self._lines = deque(maxlen=keep)        # px, py, nx, ny: a point of the line and its unit normal
        self.reset()

    def reset(self):
        self._lines.clear()
        self._new, self.point, self._cov, self._rho = 0, None, None, 0.0

    def add(self, tip, shadow):
        d = np.subtract(shadow, tip).astype(np.float64)
        n = float(np.hypot(d[0], d[1]))
        if n >= 30.0:                           # shorter lines have no direction worth the name
            self._lines.append((float(tip[0]), float(tip[1]), -d[1] / n, d[0] / n))
            self._new += 1

    def step(self):
        """Fit again when enough new lines came in (call once per frame)."""
        if self._new < self.every or len(self._lines) < self.least:
            return
        self._new = 0
        a = np.array(self._lines)
        N, b = a[:, 2:], (a[:, 2:] * a[:, :2]).sum(1)
        keep = np.ones(len(a), bool)
        for _ in range(4):
            A = N[keep].T @ N[keep]
            if np.linalg.det(A) < 1e-6 * keep.sum() ** 2:       # all lines parallel: no point
                self.point = None
                return
            s = np.linalg.solve(A, N[keep].T @ b[keep])
            r = np.abs(N @ s - b)
            keep = r <= np.quantile(r, 0.8)
        self.point, self._rho, self._cov = s, 1.5 * float(np.median(r)) + 1.0, np.linalg.inv(N[keep].T @ N[keep])

    def off(self, tip, shadow):
        """How far the shadow is off the tip's ray, in tolerances (<= 1: on the ray; 0 while the light is unknown,
        for a shadow right at its tip, or where the lines seen so far do not tell the direction). Broadcasts over
        tip [..., 2] and shadow [..., 2]."""
        tip, shadow = np.asarray(tip, np.float64), np.asarray(shadow, np.float64)
        if self.point is None:
            return np.zeros(np.broadcast_shapes(tip.shape, shadow.shape)[:-1])
        a, d = tip - self.point, shadow - tip
        la, ld = np.maximum(np.linalg.norm(a, axis=-1), 1e-6), np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
        n = np.stack([-a[..., 1], a[..., 0]], -1) / la[..., None]   # the light seen from the tip may be off this way
        rho = self._rho * np.sqrt(1.0 + np.einsum("...i,ij,...j->...", n, self._cov, n))
        tol = np.maximum(RAY, np.degrees(np.arctan2(3 * rho, la))) + np.degrees(np.arctan2(6.0, ld))
        ang = np.degrees(np.arctan2(np.abs(a[..., 0] * d[..., 1] - a[..., 1] * d[..., 0]), (a * d).sum(-1)))
        return np.where((ld < 15.0) | (tol > 30.0), 0.0, ang / tol)


def _move(d, sigma):
    return -np.minimum(d * d / (2 * sigma * sigma), MOVE_CAP)


def pick(tips, shadows, junction=None, prev=None, sure=True, light: Light | None = None) -> Picked:
    """The most plausible left/right tip and left/right shadow tip among the peaks, no thresholds applied.

    tips, shadows: (xy_left, score_left, xy_right, score_right), the peaks of the left and the right channel.
    junction: (x, y) of the forceps junction or None; sure: it is certain enough to tell left from right by it (a
    weak junction peak still points the right way). prev: the xy of the previous frame's result or None. light:
    where the light is, if known - a shadow off its tip's ray is less likely."""
    txy, tsc = spots(*tips)
    sxy, ssc = spots(*shadows)
    out = Picked([None] * 4, [0.0] * 4)
    prev = prev or [None] * 4
    T = S = p = q = None
    if len(txy):
        ti, tj, T = _pairs(txy, tsc, LABEL[0])
        if junction is not None and sure:           # the left jaw is on the left of the heading (junction -> tips)
            jn = np.asarray(junction, np.float64)
            h = (txy[ti] + txy[tj]) / 2 - jn
            side = h[:, 0] * (txy[ti] - jn)[:, 1] - h[:, 1] * (txy[ti] - jn)[:, 0]
            T = T - 3.0 * (side / np.maximum(np.linalg.norm(h, axis=1), 1e-6) > 4)
        T = T - 3.0 * (np.linalg.norm(txy[tj] - txy[ti], axis=1) > MAX_GAP)
        for k, idx in ((0, ti), (1, tj)):
            if prev[k] is not None:
                T = T + _move(np.linalg.norm(txy[idx] - prev[k], axis=1), 25.0)
    if len(sxy):
        si, sj, S = _pairs(sxy, ssc, LABEL[1])
    if T is not None and S is not None:
        gt, gs = txy[tj] - txy[ti], sxy[sj] - sxy[si]                        # [P,2], [Q,2]
        wide = np.linalg.norm(gt, axis=1)
        k = np.clip((gt[:, None] * gs[None]).sum(-1) / np.maximum(wide * wide, 1e-6)[:, None], *KAPPA)
        r = np.linalg.norm(gs[None] - k[..., None] * gt[:, None], axis=-1)   # [P,Q]
        sigma = 5 + 0.15 * np.maximum(wide[:, None], np.linalg.norm(gs, axis=1)[None])
        # Only jaws that are open in the image say where the shadows are (one jaw behind the other is one spot and
        # still casts two shadows), and only if they open across the tool.
        says = wide > OPEN
        if junction is not None:
            says &= _across(txy[ti], txy[tj], junction)
        total = T[:, None] + S[None] - np.where(says[:, None], np.minimum(r * r / (2 * sigma * sigma), GEOM_CAP), 0.0)
        if light is not None and light.point is not None:                    # each shadow on the ray of its tip
            off = light.off(txy[:, None], sxy[None])                         # [spots, spots]
            a, b = (np.minimum(2.0 * off[t][:, s] ** 2, RAY_CAP) for t, s in ((ti, si), (tj, sj)))
            # one spot for both tips or both shadows: one of the two is hidden, the spot is only the other one's
            one = (ti == tj)[:, None] | (si == sj)[None]
            total = total - np.where(one, np.minimum(a, b), a + b)
        for a, b, tidx, sidx in ((0, 2, ti, si), (1, 3, tj, sj)):            # a shadow stays where it was from its tip
            if prev[a] is not None and prev[b] is not None:
                off = np.subtract(prev[b], prev[a])
                total = total + _move(np.linalg.norm(sxy[sidx][None] - txy[tidx][:, None] - off, axis=-1), 12.0)
        p, q = np.unravel_index(np.argmax(total), total.shape)
        if wide[p] > OPEN:
            out.kappa, out.residual = float(k[p, q]), float(r[p, q])
    elif T is not None:
        p = int(np.argmax(T))
    elif S is not None:
        for k, idx in ((2, si), (3, sj)):
            if prev[k] is not None:
                S = S + _move(np.linalg.norm(sxy[idx] - prev[k], axis=1), 25.0)
        q = int(np.argmax(S))
    if p is not None:
        for k, n in ((0, ti[p]), (1, tj[p])):
            out.xy[k], out.score[k] = (float(txy[n, 0]), float(txy[n, 1])), float(tsc[n].max())
    if q is not None:
        for k, n in ((2, si[q]), (3, sj[q])):
            out.xy[k], out.score[k] = (float(sxy[n, 0]), float(sxy[n, 1])), float(ssc[n].max())
        out.right_owns = bool(ssc[si[q], 1] > ssc[si[q], 0])
    return out


def _dist(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


class Picker:
    """pick() with memory and the thresholds. Remembers the last tips (the tool does not jump) and how much larger
    the shadow is than the jaws, keeps a fading tip that stays where it was, accepts a weak shadow peak where the
    jaws say it must be, and places the one tip that is hidden from the other three points. Learns where the light
    is and drops an uncertain shadow tip that is not on the ray of its jaw (something else's shadow). Apart from
    that it never reports less than the channels' strongest peaks alone would."""

    def __init__(self, min_score: float = 0.3, shadow_min: float = 0.1, patience: int = 5, light: bool = True):
        self.min = (min_score, min_score, shadow_min, shadow_min)
        self.patience = patience            # frames without the forceps after which the memory is stale
        self.light = Light() if light else None
        self.reset()

    def reset(self):
        self._prev, self._age = None, 0
        self._kappa = deque(maxlen=30)
        if self.light is not None:
            self.light.reset()

    @property
    def kappa(self) -> float:
        return float(np.median(self._kappa)) if self._kappa else 1.15

    def __call__(self, tips, shadows, junction=None, junction_score: float = 1.0, lines=()) -> Picked:
        """lines: other certain (point, its shadow) pairs of this frame, e.g. the rod's ends - they also tell where
        the light is."""
        if junction_score < FLOOR:
            junction = None
        prev = self._prev if self._age <= self.patience else None
        p = pick(tips, shadows, junction, prev, junction_score >= self.min[0], self.light)
        ok = [p.xy[k] is not None and p.score[k] >= self.min[k] for k in range(4)]
        if prev is not None:
            for k in (0, 1):                # a fading tip that stays where it was is still there
                if not ok[k] and p.xy[k] is not None and prev[k] is not None and p.score[k] >= KEEP[0]:
                    ok[k] = _dist(p.xy[k], prev[k]) <= TRACK
            for k in (2, 3):                # ... a shadow tip: where it was, seen from its jaw
                if ok[0] and ok[1] and not ok[k] and p.xy[k] is not None and prev[k] is not None and p.score[k] >= KEEP[1]:
                    ok[k] = _dist(p.xy[k], np.add(p.xy[k - 2], np.subtract(prev[k], prev[k - 2]))) <= TRACK
        strongest = (tips[:2], tips[2:], shadows[:2], shadows[2:])

        def fallback(k):                    # never less than the channel's own strongest peak
            xy, sc = strongest[k]
            if not ok[k] and len(sc) and sc[0] >= self.min[k]:
                p.xy[k], p.score[k], ok[k] = (float(xy[0][0]), float(xy[0][1])), float(sc[0]), True

        fallback(0), fallback(1)
        open_ = ok[0] and ok[1] and OPEN < _dist(p.xy[0], p.xy[1]) <= MAX_GAP
        if open_ and p.residual is not None and p.residual <= SUPPORT:
            for k in (2, 3):                # the weak one of two shadow tips that fit the jaws
                ok[k] = ok[k] or (ok[5 - k] and p.xy[k] is not None and p.score[k] >= FLOOR)
            if ok[2] and ok[3] and p.residual <= 5 and min(p.score) >= self.min[0]:
                self._kappa.append(p.kappa)
        fallback(2), fallback(3)
        if self.light is not None and ok[0] and ok[1]:
            for k in (2, 3):                # an uncertain shadow tip off the ray of its jaw is another shadow
                if ok[k] and p.score[k] < SURE and float(self.light.off(p.xy[k - 2], p.xy[k])) > 1:
                    ok[k] = False
        inferred = []
        if open_ and junction is not None and (ok[2] or ok[3]) and _across(p.xy[0], p.xy[1], junction, 0.35):
            self._hidden_shadow(p, ok, inferred)
        elif all(ok) and junction is not None and _dist(p.xy[0], p.xy[1]) < MERGE:
            self._hidden_jaw(p, junction, inferred)
        for k in range(4):
            if not ok[k]:
                p.xy[k] = None
        p.inferred = tuple(inferred)
        if self.light is not None:          # certain tips and their own shadows say where the light is
            for k in (0, 1):
                if ok[k] and ok[k + 2] and not {k, k + 2} & set(inferred) and min(p.score[k], p.score[k + 2]) >= SURE \
                        and (k == 0 or not ok[0] or _dist(p.xy[0], p.xy[1]) >= MERGE):
                    self.light.add(p.xy[k], p.xy[k + 2])
            for a, b in lines:
                self.light.add(a, b)
            self.light.step()
        if ok[0] and ok[1]:
            self._prev, self._age = list(p.xy), 0
        else:
            self._age += 1
        return p

    def _hidden_shadow(self, p: Picked, ok: list, inferred: list):
        """Open jaws but one shadow spot: the other shadow tip is hidden (behind the tool, in another shadow, too
        faint). It is the jaws' gap away from the one that is seen."""
        gap = np.subtract(p.xy[1], p.xy[0]) * self.kappa
        same = ok[2] and ok[3] and _dist(p.xy[2], p.xy[3]) < 0.4 * np.linalg.norm(gap)
        if not same and ok[2] and ok[3]:
            return
        seen = self._owner(p) if same else (2 if ok[2] else 3)
        k = 5 - seen
        if p.score[seen] < INFER:           # too uncertain to build on - but one spot is not two shadow tips either
            ok[k] = False
            return
        p.xy[k] = tuple(float(v) for v in (np.add(p.xy[seen], gap) if k == 3 else np.subtract(p.xy[seen], gap)))
        p.score[k], ok[k] = p.score[seen], True
        inferred.append(k)

    def _owner(self, p: Picked) -> int:
        """Both shadow rows sit on one spot although the jaws are open: whose shadow is it? The jaw on whose ray it
        lies, else the one it was last frame (same offset from its tip), else the one whose channel is stronger."""
        if self.light is not None:
            off = [float(self.light.off(p.xy[k], p.xy[2])) for k in (0, 1)]
            if min(off) <= 1 < max(off):
                return 2 + int(off[1] < off[0])
        prev = self._prev if self._age <= self.patience else None
        if prev is not None and all(q is not None for q in prev):
            d = [_dist(np.subtract(p.xy[2], p.xy[k]), np.subtract(prev[2 + k], prev[k])) for k in (0, 1)]
            return 2 + int(d[1] < d[0])
        return 2 + int(p.right_owns)

    def _hidden_jaw(self, p: Picked, junction, inferred: list):
        """One jaw behind the other (one spot) but two certain shadows: the hidden tip is where its shadow says,
        under the tool - so its shadow is the one further back along the tool."""
        if min(p.score[2:]) < self.min[0]:
            return
        back = np.subtract(junction, p.xy[0])
        gap = np.subtract(p.xy[3], p.xy[2]) / self.kappa        # right - left
        along = float(gap @ back) / max(float(np.linalg.norm(gap) * np.linalg.norm(back)), 1e-6)
        if OPEN < np.linalg.norm(gap) <= MAX_GAP and abs(along) > 0.3:
            k = int(along > 0)                                  # the right jaw is hidden if right - left points back
            p.xy[k] = tuple(float(v) for v in (np.add(p.xy[0], gap) if k else np.subtract(p.xy[1], gap)))
            inferred.append(k)
