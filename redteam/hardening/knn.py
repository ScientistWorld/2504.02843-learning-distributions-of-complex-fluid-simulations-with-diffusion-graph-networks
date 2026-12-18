#!/usr/bin/env python3
"""Non-learned nearest-neighbour lookup into the visible data (brute-force check).

For each test system, find the source systems with the closest parameters
(Re, ellipse extent, vertical position, channel height; read from the node
table every method receives) and return their stored pressure states,
re-sampled onto the test mesh by polar angle around the ellipse centre.

--source train : data/ellipse/pOnEllipseTrain_nt10.h5 (5000 systems x 10 states)
--source dev   : data/ellipse/pOnEllipseInDist_dev.h5 (25 systems, full trajectories),
                 the only complete trajectories a method can see.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import DATA, SPLITS, input_rows, num_nodes, scale, split_dir, test_systems, write_artifact  # noqa: E402


def features(raw: np.ndarray) -> np.ndarray:
    n = num_nodes(raw)
    x, y, re, h = raw[:n, 0], raw[:n, 1], raw[0, 2], raw[0, 3]
    return np.array([re, x.max() - x.min(), y.max() - y.min(), 0.5 * (y.max() + y.min()), h], dtype=np.float64)


def angles(raw: np.ndarray) -> np.ndarray:
    n = num_nodes(raw)
    x, y = raw[:n, 0], raw[:n, 1]
    return np.arctan2(y - y.mean(), x - x.mean())


def remap(src: np.ndarray, states: int, dst_theta: np.ndarray) -> np.ndarray:
    n = num_nodes(src)
    th = angles(src)
    p = src[:n, 4 : 4 + states]
    order = np.argsort(th)
    th, p = th[order], p[order]
    th_ext = np.concatenate([th[-1:] - 2 * np.pi, th, th[:1] + 2 * np.pi])
    p_ext = np.concatenate([p[-1:], p, p[:1]], axis=0)
    return np.stack([np.interp(dst_theta, th_ext, p_ext[:, s]) for s in range(p.shape[1])], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["train", "dev"], required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--num-samples", type=int, default=200)
    args = ap.parse_args()

    if args.source == "train":
        with h5py.File(DATA / "pOnEllipseTrain_nt10.h5", "r") as f:
            src = np.asarray(f["data"], dtype=np.float32)
        states = np.full(len(src), 10)
    else:
        with h5py.File(DATA / "pOnEllipseInDist_dev.h5", "r") as f:
            src = np.asarray(f["data"], dtype=np.float32)
            states = np.asarray(f["num_states"], dtype=np.int64)
    feats = np.stack([features(r) for r in src])
    mu, sd = feats.mean(0), feats.std(0) + 1e-12
    zf = (feats - mu) / sd
    for split in SPLITS:
        rows = input_rows(split)
        for idx in test_systems(split):
            q = (features(rows[idx]) - mu) / sd
            nn = np.argsort(np.sum((zf - q) ** 2, axis=1))[: args.k]
            theta = angles(rows[idx])
            pool = np.concatenate([remap(src[j], int(states[j]), theta) for j in nn], axis=1)
            pick = np.resize(np.arange(pool.shape[1]), args.num_samples)
            write_artifact(split_dir(args.out_root, split), args.name, idx, scale(pool[:, pick]))
        print(f"[knn] {args.name} {split} done", flush=True)


if __name__ == "__main__":
    main()
