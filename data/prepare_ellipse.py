#!/usr/bin/env python3
"""Build the agent-visible Ellipse benchmark files in data/ellipse/ from the
public Hugging Face release (https://huggingface.co/datasets/mariolinov/Ellipse).

What a method receives (and nothing more):

* pOnEllipseTrain_nt10.h5 -- the training simulations with only their first
  10 consecutive pressure states (the short-trajectory regime of the paper).
* pOnEllipse<Split>_inputs.h5 -- for every system of the six benchmark splits,
  the conditioning node table (x, y, Re, channel height) and one placeholder
  pressure column of zeros. No simulated pressure state of these systems is
  included.
* pOnEllipseInDist_dev.h5 -- the even-index in-distribution systems with their
  full simulated trajectories: the visible development set scored by
  scripts/evaluate_train.sh.

Layout of every `data` array: (systems, max_nodes, columns); rows past a
system's node count are NaN padding; columns 0-3 are x, y, Re and the channel
height, columns 4.. are pressure states. This is the layout read by
dgn4cfd.datasets.pOnEllipse.

Run once with the raw release files in --raw-dir. The outputs are committed to
git, so a fresh clone never needs the raw (answer-bearing) test files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

SPLITS = {
    "indist": ("pOnEllipseInDist.h5", "TimeEllipseInDist.npy"),
    "lowre": ("pOnEllipseLowRe.h5", "TimeEllipseLowRe.npy"),
    "highre": ("pOnEllipseHighRe.h5", "TimeEllipseHighRe.npy"),
    "thin": ("pOnEllipseThin.h5", "TimeEllipseThin.npy"),
    "thick": ("pOnEllipseThick.h5", "TimeEllipseThick.npy"),
    "aoa": ("pOnEllipseAoA10.h5", "TimeEllipseAoA10.npy"),
}
TRAIN_FILE = "pOnEllipseTrain.h5"
URL = "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/"
NUM_COND_COLUMNS = 4
TRAIN_STATES = 10


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_h5(path: Path, arrays: dict, attrs: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with h5py.File(tmp, "w") as f:
        for key, value in arrays.items():
            value = np.asarray(value)
            if value.ndim >= 2:
                f.create_dataset(key, data=value, compression="gzip", compression_opts=9, shuffle=True)
            else:
                f.create_dataset(key, data=value)
        for key, value in attrs.items():
            f.attrs[key] = value
    tmp.replace(path)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)", flush=True)


def read_data(path: Path) -> tuple[np.ndarray, list[str]]:
    with h5py.File(path, "r") as f:
        keys = sorted(f.keys())
        data = np.asarray(f["data"], dtype=np.float32)
    return data, keys


def node_counts(data: np.ndarray) -> np.ndarray:
    # Same rule as dgn4cfd: the real nodes are the rows whose x is not NaN.
    return np.sum(data[:, :, 0] == data[:, :, 0], axis=1).astype(np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True, help="Directory with the raw Hugging Face files.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/ellipse"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    provenance = {"source": URL, "raw_sha256": {}, "derived": {}}

    # Conditioning-only inputs for every benchmark system.
    for split, (h5_name, time_name) in SPLITS.items():
        raw_path = args.raw_dir / h5_name
        provenance["raw_sha256"][h5_name] = sha256(raw_path)
        provenance["raw_sha256"][time_name] = sha256(args.raw_dir / time_name)
        data, keys = read_data(raw_path)
        print(f"{h5_name}: keys={keys} data={data.shape}", flush=True)
        counts = node_counts(data)
        inputs = np.full(data.shape[:2] + (NUM_COND_COLUMNS + 1,), np.nan, dtype=np.float32)
        inputs[:, :, :NUM_COND_COLUMNS] = data[:, :, :NUM_COND_COLUMNS]
        for i, n in enumerate(counts):
            inputs[i, :n, NUM_COND_COLUMNS] = 0.0  # placeholder pressure column, no information
        out = args.out_dir / h5_name.replace(".h5", "_inputs.h5")
        write_h5(
            out,
            {"data": inputs, "system_index": np.arange(len(data), dtype=np.int64), "num_nodes": counts},
            {
                "description": "Conditioning node table only (x, y, Re, channel height); "
                "column 4 is a zero placeholder, no simulated pressure state is included.",
                "source_file": h5_name,
            },
        )
        provenance["derived"][out.name] = sha256(out)

        if split == "indist":
            times = np.load(args.raw_dir / time_name).astype(np.int64)
            dev_idx = np.arange(0, len(data), 2)
            dev = np.full_like(data[dev_idx], np.nan)
            for k, i in enumerate(dev_idx):
                n, t = int(counts[i]), int(times[i])
                dev[k, :n, : NUM_COND_COLUMNS + t] = data[i, :n, : NUM_COND_COLUMNS + t]
            out = args.out_dir / "pOnEllipseInDist_dev.h5"
            write_h5(
                out,
                {"data": dev, "system_index": dev_idx, "num_states": times[dev_idx], "num_nodes": counts[dev_idx]},
                {
                    "description": "Development set: even-index pOnEllipseInDist systems with their full "
                    "simulated trajectories (num_states pressure states each).",
                    "source_file": h5_name,
                },
            )
            provenance["derived"][out.name] = sha256(out)

    # Training set truncated to its first 10 states.
    raw_path = args.raw_dir / TRAIN_FILE
    provenance["raw_sha256"][TRAIN_FILE] = sha256(raw_path)
    train, keys = read_data(raw_path)
    print(f"{TRAIN_FILE}: keys={keys} data={train.shape}", flush=True)
    train_times = np.load(args.raw_dir / "TimeEllipseTrain.npy").astype(np.int64)
    assert int(train_times[: len(train)].min()) >= TRAIN_STATES, "a training trajectory is shorter than 10 states"
    out = args.out_dir / "pOnEllipseTrain_nt10.h5"
    write_h5(
        out,
        {"data": np.ascontiguousarray(train[:, :, : NUM_COND_COLUMNS + TRAIN_STATES]), "num_nodes": node_counts(train)},
        {
            "description": "Training simulations, first 10 consecutive pressure states of each trajectory.",
            "source_file": TRAIN_FILE,
            "num_states": TRAIN_STATES,
        },
    )
    provenance["derived"][out.name] = sha256(out)

    with (args.out_dir / "PROVENANCE.json").open("w") as f:
        json.dump(provenance, f, indent=2)
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
