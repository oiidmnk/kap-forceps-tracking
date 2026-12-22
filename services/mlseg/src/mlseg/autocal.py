"""Where does the eye sit under the microscope today? Found from the running image, without a log.

Between two sessions the eye is turned and shifted by a few degrees / mm; light, forceps trocar and camera keep their
places relative to each other much better (0.2-0.4 mm). So only the turn of the whole set-up about the eye's centre
(3 numbers) and the place of the eye's centre in the image (2) are fitted. Leaving the light or the camera free as well
fits the image better and the height worse: small offsets of the detections then bend the light's distance (README).

One frame shows both tips, both shadow tips, the jaws' fork and the end of the shaft's shadow: 12 numbers for the 5
unknowns of the tool (place, opening, its direction). Many different frames together give the eye's place.
The turn is about the centre of a sphere: heights are determined by it, the clock position on the retina much less.
Pixels are of the 1080 px normalised eye square, lengths in mm.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .tracker import HALF, SHAFT, Geometry

FORK = 1.95                                             # where the network sees the jaws' fork, behind the tips
SIGMA = np.array([1.5, 1.5, 5.0, 5.0, 4.0, 12.0])       # px: tips, shadow tips, fork, end of the shaft's shadow
START = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.35])       # weights while the height is searched
PRIOR = np.r_[[np.radians(1.5)] * 3, [0.07] * 2]        # how far a session may be from the stored calibration
WORTH = 15                                              # all frames together count as at most this many: their small errors repeat
SURE, SEEN = 0.6, 0.5                                   # tips and shadow tips / the other two points
CELL, PER_CELL = 60.0, 3                                # frames kept: this many per 60 px of tip place and shadow offset
FORGET_S = 300.0                                        # older frames go: the eye may have been moved
GROWTH, AGAIN_S = 1.6, 60.0                             # fit again with this many times more frames, or after this long
FEWEST, AGREE = 100, 0.25                               # frames for a fit; mm the two halves may differ in height
LIMIT = 5.0                                             # a result further out than this many PRIORs is not believed
MISFIT = 40.0                                           # nor one with a cost per frame above this (recordings: 1-25)


def _turn(w: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = w / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


class Setup:
    """Light, camera and forceps trocar of a calibration, turned and shifted by q = (turn 3, eye centre in the image 2)."""

    def __init__(self, inputs: dict, q: np.ndarray | None = None):
        g = Geometry(inputs)
        q = np.zeros(5) if q is None else q
        Q = _turn(q[:3])
        self.re, self.f = g.re, g.f
        self.light, self.entry, self.cam = Q @ g.light, Q @ g.entry, Q @ g.cam
        self.light_entry = Q @ g.light_entry
        self.pp = g.pp + q[3:] + (g.cam[:2] / g.cam[2] - self.cam[:2] / self.cam[2]) * g.f

    project, cast, _far = Geometry.project, Geometry.cast, Geometry._far

    def inputs(self, base: dict) -> dict:
        """The calibration in the form it came in."""
        angles = lambda v: (float(np.arccos(np.clip(-v[2] / np.linalg.norm(v), -1, 1))), float(np.arctan2(v[1], v[0])))
        up, clock = angles(self.light_entry)
        n = self.light_entry / np.linalg.norm(self.light_entry)
        d = self.light - self.light_entry
        depth = float(np.linalg.norm(d))
        out = {**base, "light_rot_up": up, "light_rot_clock": clock, "camera_center_mm": self.cam.tolist(),
               "camera_pp_r": self.pp.tolist()}
        if depth > 1e-9:
            e_up = np.array([np.cos(up) * np.cos(clock), np.cos(up) * np.sin(clock), np.sin(up)])
            e_clock = np.array([-np.sin(clock), np.cos(clock), 0.0])
            d = d / depth
            out["light_aim_tilt"] = float(np.arctan2(np.hypot(d @ e_up, d @ e_clock), -d @ n))
            out["light_aim_clock"] = float(np.arctan2(d @ e_clock, d @ e_up))
        out["forceps_rot_up"], out["forceps_rot_clock"] = angles(self.entry)
        return out

    def points(self, z: np.ndarray) -> np.ndarray:
        """n tools (tips' midpoint 3, half opening 2) -> n x 6 x 2 px, in the order of SIGMA."""
        m = z[:, :3]
        u, e1, e2 = self._axes(m)
        d = z[:, 3:4] * e1 + z[:, 4:5] * e2
        tips = np.stack([m + d, m - d], 1)
        shaft = (m - SHAFT * u)[:, None]
        return np.concatenate([self.project(tips), self.project(self.cast(tips)), self.project((m - FORK * u)[:, None]),
                               self.project(self.cast(shaft))], 1)

    def _axes(self, m):
        u = m - self.entry
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        e1 = np.cross(u, [0.0, 0.0, 1.0])
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        return u, e1, np.cross(u, e1)

    def tools(self, o: np.ndarray, step: float = 0.1) -> np.ndarray:
        """The tool in each frame: tips on their camera rays, at the depth where the shadows fit best."""
        ray = np.concatenate([(o[:, :2] - HALF) / HALF - self.pp, np.full((len(o), 2, 1), self.f)], -1)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        far = self._far(self.cam, ray)
        best, out = np.full(len(o), np.inf), np.zeros((len(o), 5))
        for t in np.arange(0.0, 12.0, step):
            p = self.cam + ray * (far - t)[..., None]
            m, d = p.mean(1), (p[:, 0] - p[:, 1]) / 2
            _, e1, e2 = self._axes(m)
            z = np.c_[m, (d * e1).sum(1), (d * e2).sum(1)]
            miss = np.minimum(np.linalg.norm(self.points(z) - o, axis=-1) * START, 20.0)
            miss = np.where(np.isfinite(miss), miss, 0.0).sum(1)
            k = miss < best
            best[k], out[k] = miss[k], z[k]
        return out

    def heights(self, o: np.ndarray) -> np.ndarray:
        return self.re - np.linalg.norm(self.tools(o)[:, :3], axis=1)


def fit(inputs: dict, o: np.ndarray, rounds: int = 3, iters: int = 15) -> tuple[np.ndarray, float]:
    """o: n x 6 x 2 px (nan = not seen) -> q, cost per frame. Robust least squares; the tools are eliminated per frame."""
    n, seen = len(o), np.isfinite(o).all(-1)
    w = np.where(seen, 1.0, 0.0) / SIGMA
    y = np.nan_to_num(o)
    q = np.zeros(5)
    prior = PRIOR / np.sqrt(max(1.0, n / WORTH))

    def miss(q, z):
        return (Setup(inputs, q).points(z) - y) * w[..., None]

    def cost(r, q, z):
        return 9 * np.log1p((r ** 2).sum(-1) / 9).sum() + ((q / prior) ** 2).sum() + 0.04 * (z[:, 3:] ** 2).sum()
    now = np.inf
    for _ in range(rounds):
        z = Setup(inputs, q).tools(o)
        r = miss(q, z)
        now, damp = cost(r, q, z), 1e-3
        for _ in range(iters):
            k = np.sqrt(1 / (1 + (r ** 2).sum(-1, keepdims=True) / 9))              # Cauchy weights
            rw = (r * k).reshape(n, 12)
            A = np.stack([((miss(q + e, z) - r) / 1e-5 * k).reshape(n, 12) for e in np.eye(5) * 1e-5], -1)
            B = np.stack([((miss(q, z + e) - r) / 1e-5 * k).reshape(n, 12) for e in np.eye(5) * 1e-5], -1)
            Bt = B.transpose(0, 2, 1)
            H, gz = Bt @ B, (Bt @ rw[..., None])[..., 0]
            H[:, [3, 4], [3, 4]] += 0.04
            gz[:, 3:] += 0.04 * z[:, 3:]
            P = np.diag(prior ** -2.0)
            better = False
            for _ in range(8):
                Hd = H + damp * np.einsum("nii->ni", H)[..., None] * np.eye(5) + 1e-9 * np.eye(5)
                C = Bt @ A                                                          # n,5,5
                S = np.linalg.solve(Hd, np.concatenate([C, gz[..., None]], -1))
                AA = np.einsum("nki,nkj->ij", A, A) + P
                left = AA + damp * np.diag(np.diag(AA)) - np.einsum("nki,nkj->ij", C, S[..., :5])
                g = np.einsum("nki,nk->i", A, rw) + P @ q - np.einsum("nki,nk->i", C, S[..., 5])
                dq = -np.linalg.solve(left, g)
                dz = -S[..., 5] - S[..., :5] @ dq
                r2 = miss(q + dq, z + dz)
                new = cost(r2, q + dq, z + dz)
                if np.isfinite(new) and new < now:
                    better = True
                    break
                damp *= 10
            if not better:
                break
            gain, q, z, r, now, damp = now - new, q + dq, z + dz, r2, new, damp / 5
            if gain < 1e-4 * now:
                break
    return q, float(now / n)


class Collector:
    """Clear and different frames of the running image, and when they are worth a (new) fit."""

    def __init__(self):
        self.cells: dict[tuple, deque] = {}
        self.fitted_n, self.fitted_t, self.fresh = 0, 0.0, 0

    def add(self, pts: np.ndarray, score: np.ndarray, now: float) -> bool:
        """pts: at least 6 x 2 px in the order of SIGMA, with their scores."""
        p, s = np.asarray(pts[:6], float), np.asarray(score[:6], float)
        if s[:4].min() < SURE or np.linalg.norm(p[2:4] - HALF, axis=1).max() > 0.95 * HALF:
            return False
        tip, off = p[:2].mean(0), p[2:4].mean(0) - p[:2].mean(0)
        cell = self.cells.setdefault(tuple(np.floor(np.r_[tip, off] / CELL).astype(int)), deque(maxlen=PER_CELL))
        if len(cell) == PER_CELL and now - cell[0][0] < FORGET_S / 2:
            return False                                # enough of these, and recent
        cell.append((now, np.where((s >= [0, 0, 0, 0, SEEN, SEEN])[:, None], p, np.nan)))
        self.fresh += 1
        return True

    def frames(self, now: float) -> list[np.ndarray]:
        """In the order they came."""
        got = sorted(((t, i, f) for i, c in enumerate(self.cells.values()) for t, f in c if now - t < FORGET_S), key=lambda x: x[:2])
        return [f for _, _, f in got]

    def due(self, now: float) -> list[np.ndarray] | None:
        """The frames, if a fit is worth it now."""
        if self.fresh == 0:
            return None
        f = self.frames(now)
        if len(f) < FEWEST or (len(f) < GROWTH * self.fitted_n and now - self.fitted_t < AGAIN_S):
            return None
        self.fitted_n, self.fitted_t, self.fresh = len(f), now, 0
        return f


def solve(inputs: dict, frames: list[np.ndarray]) -> tuple[dict | None, dict]:
    """The calibration for today, or None if the frames do not settle it; and what was found."""
    if len(frames) < FEWEST:
        return None, {"frames": len(frames)}
    o = np.stack(frames)
    half = len(o) // 2                                  # earlier against later frames
    q, cost = fit(inputs, o)
    h = [Setup(inputs, fit(inputs, part)[0]).heights(o) for part in (o[:half], o[half:])]
    differ = float(np.median(np.abs(h[0] - h[1])))
    info = {"frames": len(o), "cost": cost, "halves_differ_mm": differ, "turn_deg": float(np.degrees(np.linalg.norm(q[:3]))),
            "shift": q[3:].tolist()}
    if cost > MISFIT or differ > AGREE or np.abs(q / PRIOR).max() > LIMIT:
        return None, info
    return Setup(inputs, q).inputs(inputs), info
