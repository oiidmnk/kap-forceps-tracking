"""Fine-tune published weights on folders of labelled frames, on one GPU or a Mac (mps).

    finetune.py --init weights/last.pt --out runs/x --data DIR [DIR ...] [--epochs 8 --seed 0]

DIR: folders in load_frames() format (gen_sim.py --train-out, gen_rod.py ...). Give frames of the old footage too:
trained on new recordings only, the net drifts on the old ones. What the net knows is kept on purpose: small steps, the
encoder at a quarter of them, batch norm statistics frozen, and the result is the running average of the weights.
Continues from OUT/state.pt after an interruption. Whole recordings are held out by not naming their folder.
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "services/mlseg/src"))
from mlseg.data import Aug, drop_merged, pad_rows, to_tensor  # noqa: E402
from mlseg.losses import focal  # noqa: E402
from mlseg.model import KeypointNet  # noqa: E402
from mlseg.relight import DiscRelight  # noqa: E402
from mlseg.rodshadow import RodShadowBank  # noqa: E402

THREADS = 6


class Epoch(torch.utils.data.Dataset):
    """The items of one epoch in their order; item(frame, epoch) decides everything random, whoever computes it."""

    def __init__(self, item, order, ep):
        self.item, self.order, self.ep = item, order, ep

    def __len__(self):
        return len(self.order)

    def __getitem__(self, k):
        return self.item(int(self.order[k]), self.ep)


def batches(data, bs, workers, pool):
    if workers:
        yield from torch.utils.data.DataLoader(data, bs, num_workers=workers, drop_last=True, pin_memory=True)
        return
    steps, ahead = len(data) // bs, []                              # threads: forked workers crash next to mps
    for k in range(steps):
        while len(ahead) < min(4, steps - k):
            b = (k + len(ahead)) * bs
            ahead.append([pool.submit(data.__getitem__, j) for j in range(b, b + bs)])
        yield [torch.stack(z) for z in zip(*[f.result() for f in ahead.pop(0)])]


def index(folders):
    """-> [(png path, pts, state)]; the images stay on disk."""
    out = []
    for d in folders:
        files = sorted(glob.glob(os.path.join(d, "*.json")))
        assert files, f"no labelled frames in {d}"
        for jf in files:
            r = json.load(open(jf))
            img = jf[:-4] + "png"
            out.append((img if os.path.exists(img) else jf[:-4] + "jpg", *drop_merged(*pad_rows(np.array(r["pts"], np.float32), np.array(r["state"], np.int8)))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--overlay", type=float, default=0.3, help="prob. of laying a real rod shadow over the shadow tips")
    ap.add_argument("--relight", default=os.path.join(ROOT, "data/background.png"), help="empty retina, for its optic disc")
    ap.add_argument("--workers", type=int, default=12, help="loader processes (cuda only)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    frames = index(a.data)
    lay = [f for f in frames if (f[2][8:10] == 1).all()]
    lay = [lay[i] for i in np.random.default_rng(a.seed).permutation(len(lay))[:200]] if a.overlay > 0 else []
    bank = RodShadowBank([(p, cv2.imread(p), q, s) for p, q, s in lay], 200, a.seed) if lay else None
    aug = Aug(768, 2, 3.0, True, DiscRelight(cv2.imread(a.relight)) if os.path.exists(a.relight) else None, 0.3,
              rod_bank=bank, overlay_p=a.overlay)
    print(f"{len(frames)} frames, {len(bank) if bank else 0} rod shadows to lay over, on {dev}", flush=True)

    ck = torch.load(a.init, map_location="cpu")
    model = KeypointNet(ck["args"]["backbone"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(dev)
    enc = {id(p) for p in model.enc.parameters()}
    opt = torch.optim.AdamW([{"params": list(model.enc.parameters()), "lr": a.lr / 4},
                             {"params": [p for p in model.parameters() if id(p) not in enc], "lr": a.lr}], weight_decay=1e-4)
    steps = len(frames) // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr / 4, a.lr], total_steps=a.epochs * steps, pct_start=0.1)
    mean = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    state, first = os.path.join(a.out, "state.pt"), 0
    if os.path.exists(state):
        s = torch.load(state, map_location=dev)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        mean, first = s["mean"], s["epoch"]
        print(f"continuing after epoch {first}", flush=True)

    def item(i, ep):
        path, pts, st = frames[i]
        x, hm, _, mask = aug(cv2.imread(path), pts, np.random.default_rng((a.seed, i, ep)), st, path)
        return to_tensor(x), torch.from_numpy(hm), torch.from_numpy(mask)

    t0, pool = time.time(), ThreadPoolExecutor(THREADS)
    for ep in range(first, a.epochs):
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        order = np.random.default_rng((a.seed, ep)).permutation(len(frames))
        total = 0.0
        for k, batch in enumerate(batches(Epoch(item, order, ep), a.bs, a.workers if dev == "cuda" else 0, pool)):
            x, hm, mask = (z.to(dev, non_blocking=True) for z in batch)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                out = model(x)
            loss = focal(out, hm, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
            if not np.isfinite(total):
                raise SystemExit(f"loss is not finite (epoch {ep}, step {k})")
            with torch.no_grad():
                for key, v in model.state_dict().items():
                    if key in mean:
                        mean[key].lerp_(v, 1 - a.ema)
            if k % 200 == 0:
                print(f"epoch {ep} step {k}/{steps} loss {total / (k + 1):.3f} {time.time() - t0:.0f} s", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "mean": mean,
                    "epoch": ep + 1}, state + ".tmp")
        os.replace(state + ".tmp", state)
        print(f"epoch {ep} done, loss {total / steps:.4f}, {time.time() - t0:.0f} s", flush=True)
    out = {k: mean.get(k, v).cpu() for k, v in model.state_dict().items()}
    torch.save({"model": out, "args": {**ck["args"], "finetune": vars(a)}}, os.path.join(a.out, "last.pt"))
    os.remove(state)


if __name__ == "__main__":
    main()
