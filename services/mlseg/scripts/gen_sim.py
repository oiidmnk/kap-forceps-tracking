"""Exact forceps and shadow tip labels from a simulator recording and its trajectory log.

    gen_sim.py VIDEO --ckpt W --gt GT.npz [--csv LOG] [--train-out DIR --frames 1300 --skip A:B ...] [--seed 0]

The shadow labels do not come from any shadow detector (r5/r6 could only repeat what the model already believed): the
log has the forceps pose, the lamp and the eye, so each jaw tip is cast from the lamp onto the retina and projected.
Taken from the detector: the camera (fitted to the certain forceps tips, as in scripts/eval_sim_gt.py), the jaw opening per
frame (from the forceps tips; the log lacks it) and four numbers per recording (retina radius, lamp offset).
On the recordings of 2026-12-17 the labels are ~1 px (median) from r4b's certain shadow tips. Not valid while the tip
touches the retina (height < CONTACT_MM): it gives way there, the sphere does not.

GT.npz: F, H [n,2,2] forceps / shadow tips (left, right) in video px, valid, hid (under the tool), inn (in the lit
view) [n,2], half (mm), h (height, mm), ov / jov (jaws apart, but their shadows / the jaws themselves on top of each
other). Score with eval_sim.py.
--train-out: a folder for finetune.py --data or train.py --rod. Half of the frames are drawn evenly from the hard groups
(overlapping shadows or jaws, shadow under the tool, close to the retina, closed jaws, where the checkpoint is wrong), the
rest from everything. Hold out whole recordings, never frames of one: neighbours look alike.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
for p in ("services/mlseg/src", "services/detector/src", "services/stream", "scripts"):
    sys.path.insert(0, os.path.join(ROOT, p))
import eval_sim_gt as sim  # noqa: E402

CONTACT_MM = 0.15
R_EYE = 12.05                       # all trocars lie on this sphere
JAW_MM, SHAFT_MM = 0.09, 0.30       # half widths of the tool, to tell what lies under it


def live_pass(video, ckpt, circle=None):
    """The detector over the whole video as it runs live (picker memory, hold on video time) -> dict of arrays."""
    import mlseg.detector as md
    from detector.config import Settings

    clock = [0.0]
    real, md.time = md.time, type("VideoTime", (), {"monotonic": staticmethod(lambda: clock[0])})
    try:
        circle = circle or sim.auto_circle(video)
        det = md.MLDetector(ckpt, Settings(background_path=""), device=os.environ.get("MLSEG_DEVICE") or None)
        det.roi, last, peaks = circle, {}, det.seg.peaks
        det.seg.peaks = lambda frames, k=3: last.setdefault("r", peaks(frames, k))
        cap, live, reason, pts, sc = cv2.VideoCapture(video), [], [], [], []
        fps, nan = cap.get(cv2.CAP_PROP_FPS) or 30, (np.nan, np.nan)
        while True:
            ok, im = cap.read()
            if not ok:
                break
            clock[0] = len(live) / fps
            last.clear()
            d = det.detect(im, adapt=True)
            live.append([getattr(p, k) or nan for p in (d.forceps, d.shadow) for k in ("left_tip", "right_tip")])
            reason.append([p.reason if p.ok else "missing" for p in (d.forceps, d.shadow)])
            pts.append(last["r"][0][0])
            sc.append(last["r"][1][0])
            if len(live) % 1000 == 0:
                print(f"  frame {len(live)}", flush=True)
    finally:
        md.time = real
    return dict(circle=np.array(circle), fps=fps, live=np.array(live, np.float64), reason=np.array(reason),
                pts=np.array(pts, np.float64), sc=np.array(sc, np.float64))


def square(circle):
    """Crop of the eye circle, as Detector.normalize: x0, y0, side."""
    cx, cy, r = circle
    return round(cx - r), round(cy - r), max(2, round(2 * r))


def to_video(p, circle):
    x0, y0, side = square(circle)
    return np.array([x0, y0]) + p * side / sim.WORK


def cast(X, L, radius):
    """Where the ray from the light L through X hits the sphere."""
    d = X - L
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    b = (d * L).sum(1)
    return L + (-b + np.sqrt(np.maximum(b * b - ((L * L).sum(1) - radius ** 2), 0)))[:, None] * d


def labels(run, csv_path):
    """run: live_pass() of the recording -> the ground truth arrays (module docstring)."""
    log = sim.load_log(csv_path)
    live, sc, reason = to_video(run["live"], run["circle"]), run["sc"], run["reason"]
    tips, shadow = live[:, :2], live[:, 2:]
    n, tf, tro = len(live), log[sim.FORCEPS][0], sim.trocar(log[sim.FORCEPS][1])
    sure = np.isfinite(tips).all((1, 2)) & (sc[:, :2].min(1) > 0.6) & (reason[:, 0] == "")
    times = np.arange(n) * 1000 / float(run["fps"])

    def camera(lag, iters):
        T = times + lag
        s = sure & (T > tf[0] + 300) & (T < tf[-1] - 300)
        X = sim.apply(sim.pose_at(log[sim.EYE], T[s]), sim.pose_at(log[sim.FORCEPS], T[s])[:, :3, 3])
        P, r = sim.fit_camera(X, tips[s].mean(1), iters)
        return float(np.median(r)), P

    lag = min((camera(v, 3)[0], v) for v in np.arange(-500, 501, 1000 / float(run["fps"])))[1]
    lag = min((camera(v, 3)[0], v) for v in np.arange(lag - 40, lag + 41, 2))[1]
    err, P = camera(lag, 8)
    T = times + lag
    E, F, lamp = (sim.pose_at(log[k], T) for k in (sim.EYE, sim.FORCEPS, sim.LAMP))
    img = lambda X, m=slice(None): sim.project(P, sim.apply(E[m], X))
    mid, axis, lamp = F[:, :3, 3], F[:, :3, 1], lamp[:, :3, 3]          # the jaws open along the local y axis

    active = (T > tf[0] + 300) & (T < tf[-1] - 300)                     # the forceps is in the eye
    for g in np.flatnonzero(np.diff(tf) > 200):
        active &= ~((T > tf[g] - 400) & (T < tf[g + 1] + 400))
    sure &= active

    good = np.flatnonzero(sure & np.isfinite(shadow).all((1, 2)) & (sc[:, 2:4].min(1) > 0.6) & (reason[:, 1] == ""))[::5]
    fit = least_squares(lambda p: (img(cast(mid[good], lamp[good] + p[1:], p[0]), good) - shadow[good].mean(1)).ravel(),
                        [R_EYE, 0, 0, 0], loss="cauchy", f_scale=1.5).x
    throw = lambda X: cast(X, lamp + fit[1:], fit[0])

    s = np.linspace(0, 1.2, 61)                                         # half opening in mm that fits the forceps tips
    pos, neg = (np.stack([img(mid + k * v * axis) for v in s], 1) for k in (1, -1))
    half, miss = np.full(n, np.nan), np.full(n, np.inf)
    for f in np.flatnonzero(sure):
        for a, b in ((0, 1), (1, 0)):
            e = np.linalg.norm(pos[f] - tips[f, a], axis=1) + np.linalg.norm(neg[f] - tips[f, b], axis=1)
            if e.min() < miss[f]:
                miss[f], half[f] = e.min(), s[e.argmin()]
    span = lambda A: np.linalg.norm(A[0] - A[1], axis=1)
    A, B = mid + 0.5 * axis, mid - 0.5 * axis
    readable = span((img(throw(A)), img(throw(B)))) < 4 * span((img(A), img(B)))    # not edge-on to the camera
    known = np.flatnonzero((miss < 8) & readable)
    near = np.searchsorted(known, np.arange(n))
    gap = np.minimum(*(np.abs(np.arange(n) - known[np.clip(near - k, 0, len(known) - 1)]) for k in (0, 1)))
    half = np.interp(np.arange(n), known, half[known])

    A, B = mid + half[:, None] * axis, mid - half[:, None] * axis
    back = (tro - mid) / np.linalg.norm(tro - mid, axis=1, keepdims=True)
    ia, ib, sa, sb = img(A), img(B), img(throw(A)), img(throw(B))
    head = img(mid) - img(mid + 2 * back)
    a_left = (head[:, 0] * (ia - ib)[:, 1] - head[:, 1] * (ia - ib)[:, 0] < 0)[:, None, None]    # left of the heading
    tip = np.where(a_left, np.stack([ia, ib], 1), np.stack([ib, ia], 1))
    sh = np.where(a_left, np.stack([sa, sb], 1), np.stack([sb, sa], 1))

    along = np.linspace(0, 16, 81)
    tool = np.stack([img(mid + v * back) for v in along], 1)
    K, _, _ = sim.decompose(P)
    row = P[2] / np.linalg.norm(P[2, :3])
    px_per_mm = K[0, 0] / np.abs(sim.apply(E, mid) @ row[:3] + row[3])
    width = np.where(along < 1.9, JAW_MM, SHAFT_MM) * px_per_mm[:, None] + 1
    hid = np.stack([(np.linalg.norm(tool - sh[:, j][:, None], axis=2) < width).any(1) for j in (0, 1)], 1)

    def in_line(pair, head):                                    # apart, but one behind the other along the heading
        g, u = pair[:, 0] - pair[:, 1], head / np.maximum(np.linalg.norm(head, axis=1, keepdims=True), 1e-6)
        return (np.linalg.norm(g, axis=1) > 12) & (np.abs(g[:, 0] * u[:, 1] - g[:, 1] * u[:, 0]) < 8)
    ov, jov = in_line(sh, sh.mean(1) - img(throw(mid + 1.5 * back))), in_line(tip, head)
    h = R_EYE - np.linalg.norm(mid, axis=1)
    c = run["circle"]
    print(f"log offset {lag:+.0f} ms, forceps reprojection {err:.2f} px, retina radius {fit[0]:.2f} mm, "
          f"lamp offset {np.round(fit[1:], 2)} mm")
    return dict(F=tip, H=sh, half=half, h=h, hid=hid, ov=ov, jov=jov, valid=active & (gap <= 8) & (h > CONTACT_MM),
                inn=np.linalg.norm(sh - c[:2], axis=2) < 0.97 * c[2], circle=c)


def choose(run, gt, frames, skip, rng):
    """Frame numbers for training: half evenly from the hard groups, half from everything."""
    n = len(gt["h"])
    use = gt["valid"].copy()
    for a, b in skip:
        use[a:b] = False
    vis = use & gt["inn"].all(1) & ~gt["hid"].any(1)
    err = np.linalg.norm(to_video(run["live"], run["circle"])[:, 2:] - gt["H"], axis=2).max(1)
    groups = [vis & gt["ov"], use & gt["jov"], use & gt["inn"].all(1) & gt["hid"].any(1), vis & (gt["h"] < 1), vis & (gt["half"] < 0.075), vis & ~(err < 8)]
    picked: set[int] = set()
    for m in groups:
        c = np.setdiff1d(np.flatnonzero(m), list(picked))
        picked.update(rng.choice(c, min(len(c), frames // 12), replace=False).tolist())
    c = np.setdiff1d(np.flatnonzero(use), list(picked))
    picked.update(rng.choice(c, min(len(c), frames - len(picked)), replace=False).tolist())
    return sorted(picked), [int(m.sum()) for m in groups]


def write_training(video, run, gt, frames, skip, out, rng):
    os.makedirs(out, exist_ok=True)
    pick, sizes = choose(run, gt, frames, skip, rng)
    print(f"{len(pick)} frames; hard groups: overlapping shadows {sizes[0]}, jaws {sizes[1]}, shadow under the tool {sizes[2]}, "
          f"< 1 mm {sizes[3]}, closed {sizes[4]}, model wrong {sizes[5]}")
    x0, y0, side = square(run["circle"])
    pts, sc, want = to_video(run["pts"], run["circle"]), run["sc"], set(pick)
    cap, stem = cv2.VideoCapture(video), os.path.splitext(os.path.basename(video))[0]
    for f in range(pick[-1] + 1):
        if not cap.grab():
            break
        if f not in want:
            continue
        im = cap.retrieve()[1]
        rows = max(10, sc.shape[1])
        p, st = np.zeros((rows, 2)), np.full(rows, -1)
        p[:2], st[:2], p[2:4] = gt["F"][f], 1, gt["H"][f]
        st[2:4] = gt["inn"][f]              # also under the tool: ignored there, the net put it on the jaw = "touching"
        for k in (2, 3):                                        # on the red rod or cube nobody can see it
            x, y = p[k].astype(int)
            patch = im[max(0, y - 2):y + 3, max(0, x - 2):x + 3].reshape(-1, 3)
            if st[k] == 1 and len(patch) and patch[:, 2].mean() > 90 and patch[:, 1].mean() < 0.13 * patch[:, 2].mean():
                st[k] = -1
        for k in (4, 5):                                        # not in the log: junctions and rod from the model, if sure
            if sc[f, k] > 0.6:
                p[k], st[k] = pts[f, k], 1
        for a, b, t in ((6, 8, 0.6), (8, 10, 0.5)):
            if sc.shape[1] >= b and sc[f, a:b].min() > t:
                p[a:b], st[a:b] = pts[f, a:b], 1
            elif sc.shape[1] >= b and sc[f, a:b].max() < 0.03:
                st[a:b] = 0
        q = (p - [x0, y0]) * sim.WORK / side
        st[(st == 1) & ((q < 2) | (q > sim.WORK - 3)).any(1)] = 0
        pad = cv2.copyMakeBorder(im, side, side, side, side, cv2.BORDER_CONSTANT)
        crop = pad[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side]
        name = os.path.join(out, f"{stem}_{f:06d}")
        cv2.imwrite(name + ".png", cv2.resize(crop, (sim.WORK, sim.WORK)))
        with open(name + ".json", "w") as fh:
            json.dump({"kind": "pseudo", "pts": np.round(q, 2).tolist(), "state": st.tolist()}, fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--csv", help="trajectory log (default: <video stem>_trajectories.csv)")
    ap.add_argument("--gt", required=True, help="write the labels of every frame here (.npz)")
    ap.add_argument("--train-out", help="also write a training folder for train.py --rod")
    ap.add_argument("--frames", type=int, default=1300)
    ap.add_argument("--skip", nargs="*", default=[], metavar="A:B", help="frames to leave out of training (e.g. bleeding)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = live_pass(a.video, a.ckpt)
    gt = labels(run, a.csv or os.path.splitext(a.video)[0] + "_trajectories.csv")
    np.savez_compressed(a.gt, **gt)
    print(f"{gt['valid'].sum()} labelled frames -> {a.gt}")
    if a.train_out:
        skip = [tuple(int(v) for v in s.split(":")) for s in a.skip]
        write_training(a.video, run, gt, a.frames, skip, a.train_out, np.random.default_rng(a.seed))


if __name__ == "__main__":
    main()
