#!/usr/bin/env python3
"""Non-learned nearest-neighbour lookup into the visible training trajectories.

For each test system, find the training systems with the closest flow/geometry
parameters (Re, ellipse extent, vertical position, channel height; all read
from the node table every method receives) and return their stored pressure
states, re-sampled onto the test mesh by polar angle around the ellipse centre.

--states nt10 : only the first 10 states of each training trajectory are used
                (the 10-state regime the problem statement allows);
--states full : every stored state (63-98 per trajectory) is used, i.e. the full
                equilibrium trajectories that the problem says are not available.
No trainable parameters and no iterative sampling.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import DATA, SPLITS, scale, write_artifact, write_manifest  # noqa: E402


def features(raw: np.ndarray) -> np.ndarray:
    n = int(np.sum(raw[:, 0] == raw[:, 0]))
    x, y, re, h = raw[:n, 0], raw[:n, 1], raw[0, 2], raw[0, 3]
    return np.array([re, x.max() - x.min(), y.max() - y.min(), 0.5 * (y.max() + y.min()), h], dtype=np.float64)


def angles(raw: np.ndarray) -> np.ndarray:
    n = int(np.sum(raw[:, 0] == raw[:, 0]))
    x, y = raw[:n, 0], raw[:n, 1]
    return np.arctan2(y - y.mean(), x - x.mean())


def remap(src_raw: np.ndarray, src_T: int, dst_theta: np.ndarray, states: slice) -> np.ndarray:
    """Pressure states of a source system interpolated onto destination node angles."""
    n = int(np.sum(src_raw[:, 0] == src_raw[:, 0]))
    th = angles(src_raw)
    p = src_raw[:n, 4 : 4 + src_T][:, states]  # (n_src, S)
    order = np.argsort(th)
    th, p = th[order], p[order]
    th_ext = np.concatenate([th[-1:] - 2 * np.pi, th, th[:1] + 2 * np.pi])
    p_ext = np.concatenate([p[-1:], p, p[:1]], axis=0)
    return np.stack([np.interp(dst_theta, th_ext, p_ext[:, s]) for s in range(p.shape[1])], axis=1)  # (n_dst, S)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", choices=["nt10", "full"], required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--num-samples", type=int, default=200)
    ap.add_argument("--method-name", required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()

    train_T = np.load(DATA / "TimeEllipseTrain.npy")
    with h5py.File(DATA / "pOnEllipseTrain.h5", "r") as f:
        train = np.asarray(f["data"], dtype=np.float32)
    feats = np.stack([features(r) for r in train])
    mu, sd = feats.mean(0), feats.std(0) + 1e-12
    zf = (feats - mu) / sd
    print(f"[knn] {len(train)} training systems; states/trajectory {train_T[:len(train)].min()}-{train_T[:len(train)].max()}")

    for split, (_, _, h5name, tname, _) in SPLITS.items():
        times = np.load(DATA / tname)
        with h5py.File(DATA / h5name, "r") as f:
            test = np.asarray(f["data"], dtype=np.float32)
        out = args.out_root / split
        for idx in range(test.shape[0]):
            q = (features(test[idx]) - mu) / sd
            nn = np.argsort(np.sum((zf - q) ** 2, axis=1))[: args.k]
            theta = angles(test[idx])
            pool = []
            for j in nn:
                Tj = int(train_T[j])
                sl = slice(0, min(10, Tj)) if args.states == "nt10" else slice(0, Tj)
                pool.append(remap(train[j], Tj, theta, sl))
            pool = np.concatenate(pool, axis=1)  # (n, S)
            pick = np.resize(np.arange(pool.shape[1]), args.num_samples)
            write_artifact(out, args.method_name, idx, scale(pool[:, pick]))
        write_manifest(out, split, {args.method_name: {"param_count_M": 0.0, "num_sampling_steps": 0, "type": "variant"}},
                       num_samples=args.num_samples, steps=0)
        print(f"[knn] {args.method_name} {split}: {test.shape[0]} systems")


if __name__ == "__main__":
    main()
