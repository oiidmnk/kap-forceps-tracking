"""Inference wrapper: BGR square frame(s) -> keypoint rows in that frame's pixel coords + confidence."""
from __future__ import annotations

from concurrent.futures import Future

import cv2
import numpy as np
import torch

from .data import to_tensor
from .model import CHANNELS, KeypointNet, decode_rows, peaks
from .retina import SAME


def half_turn(img: np.ndarray) -> np.ndarray:
    """Turned by 180 deg about a place where heatmap px (every other image px) fall on heatmap px: heatmaps of the
    turned image, flipped both ways, lie exactly on those of the image as it was."""
    return np.pad(img[-2::-1, -2::-1], ((0, 1), (0, 1)) + ((0, 0),) * (img.ndim - 2), "edge")


class Segmenter:
    def __init__(self, ckpt: str, device: str | None = None, min_score: float = 0.3):
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        ck = torch.load(ckpt, map_location="cpu")
        self.extra = ck.get("tracker")          # what the height tracker needs to know about these weights (tracker.py)
        self.logits: torch.Tensor | None = None  # all heatmaps of the last peaks() call
        a = ck["args"]
        self.size, self.min_score = a["size"], min_score
        self.model = KeypointNet(a["backbone"], pretrained=False, n_out=ck["model"]["head.1.weight"].shape[0],
                                  n_in=ck["model"]["enc.conv1.weight"].shape[1])
        self.wants_map = ck["model"]["enc.conv1.weight"].shape[1] == 4      # the picture divided by the retina map, retina.py
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.amp = self.device == "cuda"

    @torch.no_grad()
    def _logits(self, frames: list[np.ndarray], maps: list[np.ndarray | None] | None = None,
                turned: bool = False):
        """maps: per frame its picture divided by the retina map (size x size, uint8), None = there is none; or a
        Future of it, so that it is made while the colour image is being prepared.
        turned: the network sees all of it turned by 180 deg; the heatmaps are for the frames as they came."""
        way = half_turn if turned else lambda img: img
        x = torch.stack([to_tensor(way(cv2.resize(f, (self.size, self.size), interpolation=cv2.INTER_AREA))) for f in frames])
        if self.wants_map:
            m = [d.result() if isinstance(d, Future) else d for d in maps or [None] * len(frames)]
            m = [None if d is None else torch.from_numpy(way(d)).float() for d in m]
            m = [torch.zeros(self.size, self.size) if d is None else (d - SAME) / 40 for d in m]
            x = torch.cat([x, torch.stack(m)[:, None]], 1)
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.amp):
            out = self.model(x.to(self.device))
        return torch.flip(out, (-2, -1)) if turned else out

    @torch.no_grad()
    def __call__(self, frames: list[np.ndarray], maps=None):
        """-> pts [N,R,2] (px of the input frames), score [N,R]; rows as model.ROWS (6 for older checkpoints).
        Frames must be square."""
        xy, sc = decode_rows(self._logits(frames, maps)[:, :len(CHANNELS)])
        return xy.cpu().numpy() * 2 * frames[0].shape[0] / self.size, sc.cpu().numpy()

    @torch.no_grad()
    def peaks(self, frames: list[np.ndarray], k: int = 3, maps=None, turned: bool = False):
        """As __call__, plus the k strongest peaks of every heatmap channel: xy [N,C,k,2], score [N,C,k]."""
        self.logits = self._logits(frames, maps, turned)
        lg = self.logits[:, :len(CHANNELS)]      # tracker weights have more channels: the jaws' shadow lines
        scale = 2 * frames[0].shape[0] / self.size
        xy, sc = decode_rows(lg)
        pxy, psc = peaks(lg, k)
        return xy.cpu().numpy() * scale, sc.cpu().numpy(), pxy.cpu().numpy() * scale, psc.cpu().numpy()
