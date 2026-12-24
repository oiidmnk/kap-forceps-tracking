"""Height of the forceps from ALL of its shadow, followed over time (optional, off by default).

The picker takes two shadow tips per frame and the stream turns them into a depth; when a shadow tip is hidden (under the
tool, inside another shadow, faint) that depth is missing or wrong. Here every possible depth along the camera ray of the
tips is asked instead: "if the tool were at this depth, its shadow would lie there - is it there?" (light and eye come from
the calibration). Three things are looked up in the network's heatmaps: both shadow tips, the shadow of each whole jaw, and
the end of the thick shaft's shadow. A causal Bayes filter carries the answer from frame to frame. A depth is only
reported when it is certain (`P_SHOWN` within +-1 mm) and the clues support it enough (`cut`); otherwise there is none.

Weights with 14 heatmaps give two more clues, which guide the filter but do not count as support: both sides of the shaft's
shadow (often still beside the tool when the jaws' shadow is under it), and the shaft's two front corners on the tool itself,
whose distance from each other and from the tips tells the depth roughly.

The result is handed on as the two shadow points this depth implies, so everything downstream stays as it is.
How well the scores speak for a depth (`tables`) and `cut` were learnt on other recordings than the one the numbers in the
README come from; they ship with the weights. Lengths in mm, pixels of the 1080 px normalised eye square.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as TF

HALF = 540.0                                    # half the normalised square = eye circle radius, px
TT = np.arange(401) * 0.05                      # depths asked, back from the retina along the camera ray
TM = np.arange(196) * 0.1                       # depths of the filter
DT = np.arange(-6, 7) * 0.1                     # left minus right jaw depth
JAW_GAP = 0.62                                  # the open tips are at most this far apart
LAT = np.linspace(-0.12, 0.12, 13)              # sideways tolerance, share of the tip -> shadow offset (light not exact)
JAW, SHAFT = 1.9, 2.15                          # behind the tips: the jaws' fork; where the shaft's thick shadow begins
SIDES = np.linspace(2.05, 7.0, 12)              # places along the shaft where the sides of its shadow are looked up
SIDE_AT, SIDE_PX = 0.28, np.array([-8.0, -4.0, 0.0, 4.0, 8.0])      # half its width; sideways tolerance, px
CORNER_AT = (2.0, 0.27)                         # the shaft's front corners: behind the tips, to the side
CORNER_SEEN = 0.5
ALPHA = 0.3                                     # weight of a frame at FPS (neighbouring frames repeat the same evidence)
P_SHOWN = 0.99
FPS = 30.0                                      # the motion model is per frame at this rate
FLIPPED, LEAST = -0.5, 30                       # as orchestrator.OrientationCheck: shadows fall towards the light


@dataclass
class Tracked:
    shadow: np.ndarray                          # 2x2, left / right shadow tip, px
    height: float                               # of the tips' midpoint above the retina
    certain: float
    support: float


class Geometry:
    """Camera, eye and light of one calibration, as the stream takes them (orchestrator `stream_calibration`)."""

    def __init__(self, c: dict):
        if c.get("camera_focal_r") is None:
            raise ValueError("the calibration has no perspective camera")
        self.re = float(c["eye_radius_mm"])
        on = lambda up, clock: np.array([np.sin(up) * np.cos(clock), np.sin(up) * np.sin(clock), -np.cos(up)])
        up, clock = float(c["light_rot_up"]), float(c["light_rot_clock"])
        tilt, turn = float(c.get("light_aim_tilt") or 0), float(c.get("light_aim_clock") or 0)
        self.light_entry = on(up, clock) * self.re
        e_up = np.array([np.cos(up) * np.cos(clock), np.cos(up) * np.sin(clock), np.sin(up)])
        e_clock = np.array([-np.sin(clock), np.cos(clock), 0.0])
        aim = -np.cos(tilt) * on(up, clock) + np.sin(tilt) * (np.cos(turn) * e_up + np.sin(turn) * e_clock)
        self.light = self.light_entry + float(c["light_depth_mm"]) * aim
        self.entry = on(float(c["forceps_rot_up"]), float(c["forceps_rot_clock"])) * self.re
        self.cam = np.asarray(c["camera_center_mm"], float)
        self.f, self.pp = float(c["camera_focal_r"]), np.asarray(c.get("camera_pp_r") or (0, 0), float)

    def project(self, x: np.ndarray) -> np.ndarray:
        q = x - self.cam
        return HALF + HALF * (q[..., :2] / q[..., 2:] * self.f + self.pp)

    def _far(self, o, v):
        b = (o * v).sum(-1)
        return -b + np.sqrt(np.maximum(b * b - ((o * o).sum(-1) - self.re ** 2), 0))

    def cast(self, x: np.ndarray) -> np.ndarray:
        """Where the light throws the shadow of x: on the retina."""
        v = x - self.light
        v = v / np.linalg.norm(v, axis=-1, keepdims=True)
        return self.light + v * self._far(self.light, v)[..., None]

    def along_ray(self, px: np.ndarray) -> np.ndarray:
        """2x2 tips in the image -> 2 x len(TT) x 3 places they can be at."""
        ray = np.concatenate([(px - HALF) / HALF - self.pp, np.full((2, 1), self.f)], -1)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        return self.cam + ray[:, None] * (self._far(self.cam, ray)[:, None] - TT)[..., None]


def _motion(w: float = 0.05, jump: float = 1e-4) -> np.ndarray:
    d = TM[:, None] - TM[None]
    k = (1 + (d / w) ** 2) ** -1.5
    return (1 - jump) * k / k.sum(0) + jump / len(TM)


def _jaw_motion() -> np.ndarray:
    b = np.eye(13) * 0.9
    b[range(12), range(1, 13)] += 0.05
    b[range(1, 13), range(12)] += 0.05
    return b / b.sum(0)


class HeightTracker:
    def __init__(self, params: dict):
        self.edges = np.asarray(params["edges"], float)
        self.tips, self.jaws, self.shaft = (np.asarray(params["tables"][k], float) for k in ("tips", "jaws", "shaft"))
        more = {k: np.asarray(v, float) for k, v in params["tables"].items()}
        self.sides, self.corners = more.get("sides"), more.get("corners")        # only weights with 14 heatmaps
        self.corner_edges = np.asarray(params.get("corner_edges", ()), float)    # px off the place a depth implies
        # Clues that steer the filter but do not count for `cut`: the corners speak without any shadow, and the sides of a
        # shadow that runs along the tool fit many depths. On their own they must not show a height.
        self.guides = set(params.get("guides", ("sides", "corners")))
        self.cut = float(params["cut"])
        self.K, self.B = _motion(), _jaw_motion()
        base = 2 * np.arange(len(TM))
        self.iL = np.clip(base[:, None] + np.arange(-6, 7), 0, 400)
        self.iR = np.clip(base[:, None] - np.arange(-6, 7), 0, 400)
        self.weight = np.exp(-(LAT / 0.06) ** 2 / 2)
        self.geo: Geometry | None = None
        self.reset()

    def reset(self) -> None:
        self.q = np.full((len(TM), 13), 1.0 / (len(TM) * 13))
        self.support: float | None = None
        self.t: float | None = None
        self.cosines: deque[float] = deque(maxlen=90)

    def calibrate(self, inputs: dict | None) -> None:
        self.geo = Geometry(inputs) if inputs else None
        self.reset()

    # -- is the image the way round the calibration assumes? ---------------------
    def upside_down(self, tips: np.ndarray | None, seen: np.ndarray | None) -> bool:
        """The reported shadows follow from the light, so they always look right; judge by the shadows the picker SAW."""
        if tips is not None and seen is not None:
            away, cast = tips.mean(0) - self.geo.project(self.geo.light_entry), (seen - tips).mean(0)
            n = np.linalg.norm(away) * np.linalg.norm(cast)
            if np.linalg.norm(cast) >= 0.08 * HALF and n > 0:
                self.cosines.append(float(away @ cast / n))
        return len(self.cosines) >= LEAST and float(np.median(self.cosines)) < FLIPPED

    # -- evidence ----------------------------------------------------------------
    def _places(self, tips: np.ndarray):
        g = self.geo
        P = g.along_ray(tips)                                                    # 2,T,3
        mid = P.mean(0)
        u = mid - g.entry
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        side = lambda o: np.stack([-o[..., 1], o[..., 0]], -1)
        tip = g.project(g.cast(P))                                               # shadow tips
        perp = side(tip - tips[:, None])
        s = np.linspace(0, 1, 14)[:, None]
        line = g.project(g.cast(P[:, :, None] + ((mid - JAW * u) - P)[:, :, None] * s))      # 2,T,14,2: tip .. fork
        J = mid - SHAFT * u
        at, over = g.project(g.cast(J)), g.project(J)                            # shaft end: its shadow, itself
        ab = g.project(mid - 14 * u) - over
        r = np.clip(((at - over) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-6), 0, 1)
        under = np.linalg.norm(at - over - r[:, None] * ab, axis=-1) < 12 + 0.33 * HALF * g.f / 12    # hidden by the shaft
        inn = lambda p, k: np.linalg.norm(p - HALF, axis=-1) < k * HALF
        return P, tip, perp, line, at, side(at - over), inn(tip, 0.98), inn(line, 0.98), inn(at, 0.96) & ~under

    def _scores(self, logits: torch.Tensor, tips: np.ndarray):
        P, tip, perp, line, at, perp_j, in_tip, in_line, in_at = self._places(tips)
        p = torch.sigmoid(logits.float())
        sharp = TF.max_pool2d(p[None, [2, 3, 5]], 3, 1, 1)[0]
        lat = LAT[:, None]
        q = np.concatenate([(tip[:, :, None] + perp[:, :, None] * lat).reshape(-1, 2),
                            (at[:, None] + perp_j[:, None] * lat).reshape(-1, 2)])
        ql = (line[:, :, None] + (perp[:, :, None] * lat)[..., None, :]).reshape(-1, 2)

        def look(maps, xy):
            grid = torch.from_numpy(np.nan_to_num(xy / HALF - 1, nan=9.0).astype(np.float32)).to(maps.device)
            return TF.grid_sample(maps[None], grid[None, None], align_corners=False)[0, :, 0]
        n = 2 * len(TT) * len(LAT)
        a = look(sharp, q)
        b = look(p[8:10], ql).reshape(2, 2, len(TT), len(LAT), 14)
        m = in_line.sum(-1)
        w = torch.from_numpy(in_line.astype(np.float32)).to(b.device)
        b = (b * w[None, :, :, None]).sum(-1) / w.sum(-1).clamp_min(1)[None, :, :, None]
        flat = torch.cat([a[:2, :n].reshape(-1), a[2, n:].reshape(-1), b.reshape(-1)]).cpu().numpy()   # one transfer
        e = (flat[:2 * n].reshape(2, 2, len(TT), -1) * self.weight).max(-1)      # channel, jaw, T
        j = (flat[2 * n:2 * n + len(TT) * len(LAT)].reshape(len(TT), -1) * self.weight).max(-1)
        l = (flat[2 * n + len(TT) * len(LAT):].reshape(2, 2, len(TT), -1) * self.weight).max(-1)
        own = lambda x: np.stack([np.maximum(x[0, 0], 0.5 * x[1, 0]), np.maximum(x[1, 1], 0.5 * x[0, 1])])
        rate = lambda table, x, ok: np.where(ok, table[np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, 11)], 0.0)
        both = rate(self.tips, own(e), in_tip) + rate(self.jaws, own(l), m >= 4)
        shaft = rate(self.shaft, j, in_at)
        guide = np.zeros(len(TT))
        if self.sides is not None:
            for name, x in (("sides", self._side_scores(p[10:12], P, look)), ("corners", self._corner_scores(p[12:14], P))):
                if name in self.guides:
                    guide = guide + x
                else:
                    shaft = shaft + x
        return P, tip, both, shaft, guide

    def _side_scores(self, maps: torch.Tensor, P: np.ndarray, look) -> np.ndarray:
        """Both edges of the shaft's shadow, along the shaft."""
        g, mid = self.geo, P.mean(0)
        u = mid - g.entry
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        n = np.cross(u, mid - g.light)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        axis = mid[:, None] - SIDES[:, None] * u[:, None]                        # T,12,3
        xy = g.project(g.cast(np.stack([axis - SIDE_AT * n[:, None], axis + SIDE_AT * n[:, None]])))       # 2,T,12,2
        d = np.diff(xy, axis=2)
        d = np.concatenate([d, d[:, :, -1:]], 2)
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-3)
        off = np.stack([-d[..., 1], d[..., 0]], -1)
        q = xy[:, :, None] + SIDE_PX[:, None, None] * off[:, :, None]            # 2,T,5,12,2
        inn = np.linalg.norm(xy - HALF, axis=-1) < 0.97 * HALF
        m = inn.sum(-1)
        v = torch.stack([look(maps[k:k + 1], q[k].reshape(-1, 2))[0] for k in (0, 1)]).cpu().numpy().reshape(q.shape[:-1])
        e = ((v * inn[:, :, None]).sum(-1) / np.maximum(m, 1)[..., None] * np.exp(-(SIDE_PX / 6) ** 2 / 2)).max(-1)   # 2,T
        ok = m >= 4
        mean = (e * ok).sum(0) / np.maximum(ok.sum(0), 1)
        return np.where(ok.any(0), self.sides[np.clip(np.searchsorted(self.edges, mean, side="right") - 1, 0, 11)], 0.0)

    def _corner_scores(self, maps: torch.Tensor, P: np.ndarray) -> np.ndarray:
        """The shaft's front corners as seen on the tool, against where they would be at each depth."""
        maps = maps.cpu().numpy()                                                # one transfer
        at = maps.reshape(2, -1).argmax(1)
        if maps.reshape(2, -1).max(1).min() <= CORNER_SEEN:
            return np.zeros(len(TT))
        g, mid, size, w = self.geo, P.mean(0), maps.shape[-1], maps.shape[-1]
        seen = []
        for m, i in zip(maps, at):
            y, x = np.clip(i // w + np.arange(-3, 4), 0, size - 1), np.clip(i % w + np.arange(-3, 4), 0, size - 1)
            patch = m[y][:, x]
            seen.append([(patch.sum(0) @ x / patch.sum() + 0.5) * 2 * HALF / size,
                         (patch.sum(1) @ y / patch.sum() + 0.5) * 2 * HALF / size])
        u = mid - g.entry
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        n = np.cross(u, mid - g.cam)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        back, out = CORNER_AT
        p = np.stack([g.project(mid - back * u + s * n) for s in (-out, out)])   # 2,T,2
        miss = np.sqrt((np.linalg.norm(p - np.array(seen)[:, None], axis=-1) ** 2).mean(0))
        k = np.clip(np.searchsorted(self.corner_edges, miss, side="right") - 1, 0, len(self.corners) - 1)
        return np.where(np.isfinite(miss), self.corners[k], 0.0)

    # -- one frame ---------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, logits: torch.Tensor, tips: np.ndarray | None, now: float) -> Tracked | None:
        """logits [10 or 14,H,W] of this frame, the forceps tips (2x2 px; None: not seen), time in s."""
        steps = 1 if self.t is None else int(np.clip(round((now - self.t) * FPS), 1, 30))
        self.t = now
        q = self.q
        for _ in range(steps):
            q = self.K @ q @ self.B
        if tips is None or not np.isfinite(tips).all():
            self.q = q / q.sum()
            return None
        P, shadow, both, shaft, guide = self._scores(logits, tips)
        gap = min(float(np.linalg.norm(P[0, 40] - P[1, 40])), JAW_GAP)
        # fewer frames per second: each is newer evidence and has to do the work of the skipped ones
        l = min(ALPHA * steps, 1.0) * (both[0][self.iL] + both[1][self.iR] + (shaft + guide)[::2][:len(TM), None])
        l = l - 20.0 * np.maximum(np.abs(DT) - np.sqrt(JAW_GAP ** 2 - gap ** 2) - 0.05, 0)
        q = q * np.exp(l - l.max())
        self.q = q = q / q.sum()
        z = q.sum(1)
        k = int(np.convolve(z, np.ones(11), "same").argmax())
        s = slice(max(k - 10, 0), k + 11)
        certain = float(z[s].sum())
        t = float((z[s] * TM[s]).sum() / certain)
        d = float((q[s] * DT).sum() / certain)
        depth = np.clip([t + d / 2, t - d / 2], 0, TT[-1])
        i = np.round(depth * 20).astype(int)
        support = float(both[0][i[0]] + both[1][i[1]] + shaft[min(int(round(t * 20)), 400)])
        keep = 0.9 ** steps
        self.support = support if self.support is None else keep * self.support + (1 - keep) * support
        if certain < P_SHOWN or self.support < self.cut:
            return None
        at = lambda a: np.stack([[np.interp(depth[j], TT, a[j, :, c]) for c in range(a.shape[-1])] for j in (0, 1)])
        return Tracked(at(shadow), self.geo.re - float(np.linalg.norm(at(P).mean(0))), certain, self.support)
