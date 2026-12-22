"""Score a checkpoint, run like live, against the exact tips of a simulator recording (gen_sim.py --gt).

    eval_sim.py VIDEO --gt GT.npz --ckpt W [--apart A:B ...]

Per situation: how often both tips are within 10 px, and how often a shadow is reported that is > 25 px off - a wrong
shadow is a wrong height, worse than none. Promote a model only if no group gets worse, above all "< 1 mm" and "wrong".
Two runs of one recipe differ by ~4 points. --apart: frames scored on their own (e.g. bleeding).
"""
import argparse

import numpy as np

from gen_sim import live_pass, to_video


def groups(gt, apart):
    base = gt["valid"] & gt["inn"].all(1)
    away = np.zeros(len(base), bool)
    for a, b in apart:
        away[a:b] = True
    m, h = base & ~away, gt["h"]
    apart_px = np.linalg.norm(gt["H"][:, 0] - gt["H"][:, 1], axis=1) > 12
    return [("all, shadow in view", m), ("< 1 mm above the retina", m & (h < 1)), ("1-3 mm", m & (h >= 1) & (h < 3)),
            ("3-8 mm", m & (h >= 3) & (h < 8)), ("> 8 mm", m & (h >= 8)), ("jaws closed", m & (gt["half"] < 0.075)),
            ("open, shadows overlap", m & gt["ov"]), ("open, jaws overlap", m & gt["jov"]),
            ("open, shadows apart", m & apart_px & ~gt["ov"]),
            ("shadow tip under the tool", m & gt["hid"].any(1)), ("set apart", base & away)]


def scores(run, gt, apart=()):
    """-> [(group, frames, forceps right %, shadow right %, shadow wrong %, shadow missing %)]"""
    live = to_video(run["live"], run["circle"])
    ef = np.linalg.norm(live[:, :2] - gt["F"], axis=2).max(1)
    es = np.linalg.norm(live[:, 2:] - gt["H"], axis=2).max(1)           # NaN where nothing is reported
    pc = lambda c, m: 100 * float(c[m].mean())
    out = [(name, int(m.sum()), pc(ef < 10, m), pc(es < 10, m), pc(es > 25, m), pc(np.isnan(es), m))
           for name, m in groups(gt, apart) if m.sum() >= 30]
    gone = gt["valid"] & ~gt["inn"].any(1)
    if gone.sum() >= 30:                                                # any shadow reported here is wrong
        out.append(("shadow out of view", int(gone.sum()), pc(ef < 10, gone), 0.0, pc(~np.isnan(es), gone), pc(np.isnan(es), gone)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--apart", nargs="*", default=[], metavar="A:B")
    a = ap.parse_args()
    gt = dict(np.load(a.gt))
    run = live_pass(a.video, a.ckpt, tuple(float(v) for v in gt["circle"]))
    print(f"{'':28s}{'frames':>7s} {'forceps<10px':>13s} {'shadow<10px':>12s} {'wrong>25px':>11s} {'missing':>8s}")
    for name, n, *v in scores(run, gt, [tuple(int(x) for x in s.split(":")) for s in a.apart]):
        print(f"{name:28s}{n:7d} {v[0]:12.1f}% {v[1]:11.1f}% {v[2]:10.1f}% {v[3]:7.1f}%")


if __name__ == "__main__":
    main()
