"""Compare runs of scripts/eval_videos.py against a reference run (e.g. the learned model as pseudo ground truth).

    compare_runs.py REFERENCE.json RUN.json [RUN.json ...] [--min-score 0.5] [--csv]

Per tool (forceps, shadow), over the frames in which the reference sees both tips with at least --min-score:
found = share in which the run reports the tool, med / p90 = error of its tips in px (mean of the two tips, better
of the two left/right assignments), <=10 / <=25 = share of those frames within that error, swap = share in which
left/right is the other way round. ghost = share of the frames in which the reference sees no tool but the run
reports one. good = share of ALL reference-visible frames in which the run has all four tips within 25 px
(what would reach the 3D reconstruction correctly).
"""
import argparse
import json
import sys

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("reference")
ap.add_argument("runs", nargs="+")
ap.add_argument("--min-score", type=float, default=0.5)
a = ap.parse_args()


def load(path):
    return {r["i"]: r for r in json.load(open(path))["frames"]}


def seen(row, tool, min_score):
    t = row[tool]
    if not t["ok"] or t["reason"] == "held":
        return False
    s = t.get("scores")
    return s is None or min(s.get("left_tip", 1), s.get("right_tip", 1)) >= min_score


def absent(row, tool):
    s = row[tool].get("scores")
    return not row[tool]["ok"] and (s is None or max(s.get("left_tip", 0), s.get("right_tip", 0)) < 0.1)


def error(t, g):
    """(px error, swapped) for the better of the two left/right assignments."""
    p, q = np.array([t["l"], t["r"]]), np.array([g["l"], g["r"]])
    keep = np.linalg.norm(p - q, axis=1).mean()
    swap = np.linalg.norm(p - q[::-1], axis=1).mean()
    return min(keep, swap), swap < keep


ref = load(a.reference)
print(f"reference {a.reference}: {len(ref)} frames, "
      + ", ".join(f"{tool} seen in {sum(seen(r, tool, a.min_score) for r in ref.values())}" for tool in ("forceps", "shadow")))
head = f"{'run':38s} {'ms':>5s} |" + "".join(f" {tool[:4]:>4s}:found  med  p90 <=10 <=25 swap ghost |" for tool in ("forceps", "shadow")) + "  good"
print(head)
for path in a.runs:
    run = load(path)
    frames = [i for i in ref if i in run]
    line = f"{path[-38:]:38s} {np.mean([run[i]['ms'] for i in frames]):5.1f} |"
    for tool in ("forceps", "shadow"):
        vis = [i for i in frames if seen(ref[i], tool, a.min_score)]
        found = [i for i in vis if run[i][tool]["ok"]]
        errs = np.array([error(run[i][tool], ref[i][tool]) for i in found]).reshape(-1, 2)
        none = [i for i in frames if absent(ref[i], tool)]
        ghost = np.mean([run[i][tool]["ok"] for i in none]) if none else float("nan")
        e = errs[:, 0] if len(errs) else np.array([np.nan])
        line += (f" {len(found) / max(len(vis), 1):10.1%} {np.median(e):4.1f} {np.percentile(e, 90):4.0f}"
                 f" {np.mean(e <= 10):4.0%} {np.mean(e <= 25):4.0%} {errs[:, 1].mean() if len(errs) else 0:4.0%} {ghost:5.0%} |")
    both = [i for i in frames if seen(ref[i], "forceps", a.min_score) and seen(ref[i], "shadow", a.min_score)]
    good = [i for i in both if run[i]["forceps"]["ok"] and run[i]["shadow"]["ok"]
            and max(error(run[i][t], ref[i][t])[0] for t in ("forceps", "shadow")) <= 25]
    line += f" {len(good) / max(len(both), 1):5.1%}"
    print(line)
