"""Jaw geometry: tips + junction of a two-jaw tool from a binary mask."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CW, CH, TX, TY = 700, 600, 60, 300     # canvas for the tool-aligned (tip-left) view
SCAN = 320                             # how far from the tip we look for the fork


@dataclass
class Jaws:
    ok: bool
    reason: str = ""
    left_tip: tuple[float, float] | None = None
    right_tip: tuple[float, float] | None = None
    junction: tuple[float, float] | None = None
    angle_deg: float = 0.0           # tool direction (tip -> base) in image
    jaw_len: float = 0.0
    spread: float = 0.0
    blob: np.ndarray | None = None   # the mask component taken for the tool (also when its jaws were not found)


def _largest(mask: np.ndarray, min_area: int = 800, prior=None):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    # A bright lens rim can be larger than the shaft. Ignore broad/curved
    # components before choosing the tool rather than rejecting the whole mask.
    candidates = []
    for i in sorted(range(1, n), key=lambda i: st[i, cv2.CC_STAT_AREA], reverse=True):
        if st[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, width, height = st[i, :4]
        region = (lab[y:y + height, x:x + width] == i).astype(np.uint8)
        pts = cv2.findNonZero(region).reshape(-1, 2)[::4].astype(np.float32) + [x, y]
        q = pts - pts.mean(0)
        ev = np.linalg.eigvalsh(q.T @ q)
        if np.sqrt(ev[-1] / max(ev[0], 1e-9)) >= 4:
            if prior is None:
                return (lab == i).astype(np.uint8)
            distance = float(np.min(np.linalg.norm(pts - np.mean(prior, axis=0), axis=1)))
            score = np.log(st[i, cv2.CC_STAT_AREA]) - distance / 30
            candidates.append((score, i))
    return (lab == max(candidates)[1]).astype(np.uint8) if candidates else None


def _runs(col: np.ndarray):
    d = np.diff(np.concatenate([[0], col, [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _column_runs(R, start, stop, step=1):
    columns = list(range(start, stop, step))
    section = R[:, start:stop:step].astype(np.uint8)
    _, top, _, height = cv2.boundingRect(section)
    section = section[top:top + height].astype(np.int8)
    delta = np.diff(section, axis=0, prepend=np.int8(0), append=np.int8(0))
    starts = [[] for _ in columns]
    ends = [[] for _ in columns]
    for y, x in zip(*np.nonzero(delta == 1)):
        starts[x].append(int(y) + top)
    for y, x in zip(*np.nonzero(delta == -1)):
        ends[x].append(int(y) + top - 1)
    return {x: list(zip(a, b)) for x, a, b in zip(columns, starts, ends)}


def _rot(angle: float, c):
    m = cv2.getRotationMatrix2D(c, angle, 1.0)
    m[0, 2] += TX - c[0]
    m[1, 2] += TY - c[1]
    return m


def _axis(R: np.ndarray, x0: int):
    pts = []
    for x, rr in _column_runs(R, x0 + 90, min(x0 + 260, CW), 3).items():
        if rr:
            a, b = max(rr, key=lambda r: r[1] - r[0])
            pts.append((x, (a + b) / 2))
    if len(pts) < 8:
        return None
    pts = np.array(pts)
    return np.polyfit(pts[:, 0], pts[:, 1], 1)


def _closed_tip(runs: dict, x0: int):
    """Tip (x, y in the tip-left view) of a tool without a visible fork: jaws closed, or one behind the other as
    seen from the camera (for a shadow: from the light). Then both tips are the one point the tool tapers to.
    Only if it is that shape - a point that widens evenly into the shaft, about the axis through the tip. A single
    jaw of an open forceps (the other one missed) runs off to one side; a tool cut off bluntly is no tip."""
    spans = {x: (min(a for a, _ in rr), max(b for _, b in rr)) for x, rr in runs.items() if rr}
    near = [spans[x] for x in range(x0 + 6, x0 + 13) if x in spans]
    far = [spans[x] for x in range(x0 + 70, x0 + 111) if x in spans]
    first = [spans[x] for x in range(x0, x0 + 3) if x in spans]
    if len(near) < 5 or len(far) < 30 or not first:
        return None
    y = float(np.mean([(a + b) / 2 for a, b in first]))
    width = lambda group: float(np.median([b - a + 1 for a, b in group]))
    off_axis = abs(float(np.median([(a + b) / 2 for a, b in far])) - y)
    if width(near) > 14 or width(far) < 18 or off_axis > 12:
        return None
    return float(x0), y


CLOSED = "jaws closed"      # reason of an ok pose whose two tips are the same point (no junction)


def analyze(mask: np.ndarray, min_area: int = 800, prior=None) -> Jaws:
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cc = _largest(m, min_area, prior)
    if cc is None or cc.sum() < min_area:
        return Jaws(False, "tool not visible")
    jaws = _jaws(cc, prior)
    jaws.blob = cc
    return jaws


def _jaws(cc: np.ndarray, prior=None) -> Jaws:
    h, w = cc.shape
    P = cv2.findNonZero(cc).reshape(-1, 2).astype(np.float32)
    c = P.mean(0)
    Q = P - c
    evals, evecs = np.linalg.eigh(Q.T @ Q)
    d = evecs[:, -1]                                # principal axis (2x2 eigenproblem, cheap)
    if np.sqrt(evals[-1] / max(evals[0], 1e-9)) < 4:     # a tool is long and thin, not a blob
        return Jaws(False, "blob is not tool-shaped")
    proj = (P - c) @ d
    # Jaws taper toward the tip; the shaft is wider at its entering end.
    # Distance to the image centre reverses tools reaching across the retina.
    centre = np.array([w / 2, h / 2])
    span = float(np.ptp(proj))
    low = np.count_nonzero(proj < proj.min() + .15 * span)
    high = np.count_nonzero(proj > proj.max() - .15 * span)
    reverse = high < low
    if max(low, high) < 1.2 * min(low, high):
        reverse = np.linalg.norm(c + d * proj.max() - centre) < np.linalg.norm(c + d * proj.min() - centre)
    if prior is not None and max(low, high) < 1.2 * min(low, high):
        expected = np.mean(prior, axis=0)
        reverse = np.linalg.norm(c + d * proj.max() - expected) < np.linalg.norm(c + d * proj.min() - expected)
    if reverse:
        d, proj = -d, -proj
    tip0 = P[np.argmin(proj)]
    c0 = (float(tip0[0]), float(tip0[1]))
    ang = float(np.degrees(np.arctan2(d[1], d[0])))
    k = None
    for _ in range(3):                       # refine the axis angle on the straight shaft
        M = _rot(ang, c0)
        R = cv2.warpAffine(cc * 255, M, (CW, CH), flags=cv2.INTER_NEAREST) > 127
        if not R.any():
            return Jaws(False, "tool out of view")
        x0 = int(np.nonzero(R.any(0))[0].min())
        k = _axis(R, x0)
        if k is None:
            return Jaws(False, "shaft too short")
        ang += float(np.degrees(np.arctan(k[0])))
    Minv = cv2.invertAffineTransform(M)
    to_img = lambda x, y: tuple(float(v) for v in Minv @ np.array([x, y, 1.0]))

    runs = _column_runs(R, x0, min(x0 + SCAN, CW))
    two = sorted(x for x in runs if len(runs[x]) >= 2)

    def no_fork(reason: str) -> Jaws:
        tip = _closed_tip(runs, x0)
        if tip is None:
            return Jaws(False, reason, angle_deg=ang)
        return Jaws(True, CLOSED, left_tip=to_img(*tip), right_tip=to_img(*tip), angle_deg=ang)

    if not two:
        return no_fork("no fork (jaws closed?)")
    blocks = [[two[0]]]
    for x in two[1:]:
        (blocks[-1].append(x) if x - blocks[-1][-1] <= 3 else blocks.append([x]))
    # The fork is at the distal end. Long gaps further along a metal shaft
    # are grooves/highlights, not another jaw opening.
    blocks = [b for b in blocks if b[0] <= x0 + (120 if prior is not None else 60) and len(b) >= 8]
    if not blocks:
        return no_fork("no distal fork (jaws closed?)")
    candidates = []
    for index, blk in enumerate(blocks):
        xj = blk[-1]
        kg = np.polyfit(blk, [(runs[x][0][1] + runs[x][1][0]) / 2 for x in blk], 1)
        start = x0 if prior is None else max(x0, blk[0] - 25)

        def jaw_tip(sign):
            pts = sorted((x, (a + b) / 2) for x in range(start, xj + 1) for a, b in runs[x]
                         if ((a + b) / 2 - (kg[0] * x + kg[1])) * sign > 0)
            if len(pts) < 3:
                return None
            return pts[0][0], float(np.mean([p[1] for p in pts[:3]]))

        up, dn = jaw_tip(-1), jaw_tip(+1)
        if up is None or dn is None:
            continue
        jx = xj + 1
        # In the tip-left view "left" of the heading is +y (image down).
        pose = Jaws(True, "", left_tip=to_img(*dn), right_tip=to_img(*up),
                    junction=to_img(jx, float(np.polyval(kg, jx))), angle_deg=ang,
                    jaw_len=float(jx - min(up[0], dn[0])), spread=float(dn[1] - up[1]))
        score = float(index) if prior is None else float(np.linalg.norm(
            np.asarray([pose.left_tip, pose.right_tip]) - prior))
        candidates.append((score, pose))
    return min(candidates, key=lambda item: item[0])[1] if candidates else Jaws(False, "jaw missing", angle_deg=ang)
