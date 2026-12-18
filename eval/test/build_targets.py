#!/usr/bin/env python3
"""Build the hidden-test answers in eval/test/targets/ from the public raw
Ellipse release (https://huggingface.co/datasets/mariolinov/Ellipse).

For each test system the target is its full simulated trajectory in
statistical equilibrium: the first num_states pressure states listed in the
release's Time*.npy file (60-98 states, about three shedding periods), on the
system's real nodes. Raw (unscaled) pressure is stored; the evaluator applies
the benchmark's fixed scaling.

Test systems: odd-index systems of pOnEllipseInDist (the even ones are the
visible development set) and every system of the five shifted splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

SPLITS = {
    "indist": ("pOnEllipseInDist.h5", "TimeEllipseInDist.npy", "odd"),
    "lowre": ("pOnEllipseLowRe.h5", "TimeEllipseLowRe.npy", "all"),
    "highre": ("pOnEllipseHighRe.h5", "TimeEllipseHighRe.npy", "all"),
    "thin": ("pOnEllipseThin.h5", "TimeEllipseThin.npy", "all"),
    "thick": ("pOnEllipseThick.h5", "TimeEllipseThick.npy", "all"),
    "aoa": ("pOnEllipseAoA10.h5", "TimeEllipseAoA10.npy", "all"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "targets")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sums = {}
    for split, (h5_name, time_name, which) in SPLITS.items():
        times = np.load(args.raw_dir / time_name).astype(np.int64)
        with h5py.File(args.raw_dir / h5_name, "r") as f:
            data = np.asarray(f["data"], dtype=np.float32)
        idxs = [i for i in range(len(data)) if which == "all" or i % 2 == 1]
        arrays = {"system_index": np.asarray(idxs, dtype=np.int64)}
        for i in idxs:
            n = int(np.sum(data[i, :, 0] == data[i, :, 0]))
            t = int(times[i])
            p = data[i, :n, 4 : 4 + t]
            assert p.shape == (n, t) and np.isfinite(p).all(), f"{split} system {i}: bad target {p.shape}"
            arrays[f"p_{i:03d}"] = p
        out = args.out_dir / f"{split}.npz"
        np.savez_compressed(out, **arrays)
        sums[out.name] = sha256(out)
        print(f"{split}: {len(idxs)} systems, states {min(int(times[i]) for i in idxs)}-{max(int(times[i]) for i in idxs)}"
              f" -> {out} ({out.stat().st_size / 1e6:.2f} MB)", flush=True)
    with (args.out_dir / "SHA256SUMS.json").open("w") as f:
        json.dump(sums, f, indent=2)


if __name__ == "__main__":
    main()
