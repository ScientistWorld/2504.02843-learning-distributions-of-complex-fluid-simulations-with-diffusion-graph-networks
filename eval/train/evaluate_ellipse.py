#!/usr/bin/env python3
"""Development-slice evaluator for the Ellipse pressure-distribution benchmark.

Scores every method that has prediction files under
checkpoints/ellipse_<split>_pretrained/ on the visible development systems: the
even-index in-distribution systems, whose full simulated trajectories ship in
data/ellipse/pOnEllipseInDist_dev.h5. It applies the same file rules and the
same metrics as the hidden test (which scores the odd-index in-distribution
systems and every system of the five shifted splits).

A method is valid only if, for every development system, it provides exactly
one file checkpoints/ellipse_indist_pretrained/<method>_system<idx>.npz whose
`prediction` array has shape (nodes, 200) or (nodes, 200, 1), finite values and
|value| <= 100 in scaled pressure units. Otherwise it gets the worst value of
every metric.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
from ot import dist, emd2

SLICE_NAME = "train"
DEV_FILE = Path("data/ellipse/pOnEllipseInDist_dev.h5")
EXPERIMENT = "ellipse_indist_distribution"
ALL_SPLITS = ("indist", "lowre", "highre", "thin", "thick", "aoa")
PRED_DIR = "checkpoints/ellipse_{split}_pretrained"
NUM_SAMPLES = 200
VALUE_LIMIT = 100.0
TARGET_SCALE_MIN = -1.05
TARGET_SCALE_MAX = 0.84
METRICS = ("sample_r2", "w2_graph", "mean_r2", "std_mae")
WORST = {"sample_r2": 0.0, "w2_graph": 3.0, "mean_r2": 0.0, "std_mae": 1.0}
BOUNDS = {"sample_r2": (0.0, 1.0), "w2_graph": (0.0, 3.0), "mean_r2": (0.0, 1.0), "std_mae": (0.0, 1.0)}
FILE_RE = re.compile(r"^(?P<method>.+)_system(?P<idx>\d+)\.npz$")


def load_dev_targets(root: Path) -> dict[int, np.ndarray]:
    path = root / DEV_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Missing development data {path}")
    with h5py.File(path, "r") as f:
        data = np.asarray(f["data"], dtype=np.float64)
        idxs = [int(i) for i in f["system_index"]]
        states = [int(t) for t in f["num_states"]]
        nodes = [int(n) for n in f["num_nodes"]]
    out = {}
    for k, idx in enumerate(idxs):
        raw = data[k, : nodes[k], 4 : 4 + states[k]]
        out[idx] = 2.0 * (raw - TARGET_SCALE_MIN) / (TARGET_SCALE_MAX - TARGET_SCALE_MIN) - 1.0
    return out


def r2_matrix(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(S, T) R2 of every sample column against every state column; nodes equal
    to the state's mean are left out (dgn4cfd.metrics.r2_accuracy)."""
    mask = (target != target.mean(axis=0, keepdims=True)).astype(np.float64)
    tbar = (mask * target).sum(axis=0) / mask.sum(axis=0)
    total = (mask * (target - tbar) ** 2).sum(axis=0)
    residual = (mask * target**2).sum(axis=0)[None, :] - 2.0 * pred.T @ (mask * target) + (pred**2).T @ mask
    return 1.0 - residual / total[None, :]


def system_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    cost = dist(target.T, pred.T, metric="sqeuclidean")
    return {
        "sample_r2": float(r2_matrix(pred, target).max(axis=1).mean()),
        "w2_graph": float(np.sqrt(emd2([], [], cost))),
        "mean_r2": float(r2_matrix(pred.mean(axis=1, keepdims=True), target.mean(axis=1, keepdims=True))[0, 0]),
        "std_mae": float(np.mean(np.abs(pred.std(axis=1) - target.std(axis=1)))),
    }


def discover(root: Path) -> dict[str, dict[int, list[Path]]]:
    """method -> development-system index -> files (in-distribution directory).
    Methods with files in any split directory, or declared in a manifest, are
    listed, so that the method set matches the hidden test's."""
    found: dict[str, dict[int, list[Path]]] = {}
    for split in ALL_SPLITS:
        directory = root / PRED_DIR.format(split=split)
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            match = FILE_RE.match(path.name)
            if match is None or not path.is_file():
                continue
            per_idx = found.setdefault(match["method"], {})
            if split == "indist":
                per_idx.setdefault(int(match["idx"]), []).append(path)
        manifest = directory / "manifest.json"
        if manifest.is_file():
            try:
                declared = json.loads(manifest.read_text()).get("methods", {})
            except Exception:
                declared = {}
            if isinstance(declared, dict):
                for method in declared:
                    found.setdefault(str(method), {})
    return found


def load_prediction(path: Path, num_nodes: int):
    try:
        with np.load(path, allow_pickle=False) as z:
            if "prediction" not in z.files:
                return None, "no 'prediction' array"
            arr = np.asarray(z["prediction"])
    except Exception as exc:
        return None, f"unreadable ({type(exc).__name__})"
    if arr.dtype.kind not in "fiu":
        return None, f"non-numeric dtype {arr.dtype}"
    arr = arr.astype(np.float64)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.shape != (num_nodes, NUM_SAMPLES):
        return None, f"prediction shape {tuple(arr.shape)}, expected ({num_nodes}, {NUM_SAMPLES}) or ({num_nodes}, {NUM_SAMPLES}, 1)"
    if not np.isfinite(arr).all():
        return None, "non-finite values"
    if np.abs(arr).max() > VALUE_LIMIT:
        return None, f"values beyond +-{VALUE_LIMIT} scaled pressure"
    return arr, None


def score_method(files: dict[int, list[Path]], targets: dict[int, np.ndarray]):
    missing = [i for i in targets if i not in files]
    if missing:
        return None, f"indist: no prediction for {len(missing)} of {len(targets)} development systems (e.g. {missing[:5]})"
    values = {m: [] for m in METRICS}
    for idx, target in targets.items():
        if len(files[idx]) != 1:
            return None, f"indist: {len(files[idx])} files for system {idx}"
        pred, err = load_prediction(files[idx][0], target.shape[0])
        if err is not None:
            return None, f"indist system {idx}: {err}"
        for m, v in system_metrics(pred, target).items():
            values[m].append(v)
    means = {m: float(np.mean(v)) for m, v in values.items()}
    if not all(np.isfinite(v) for v in means.values()):
        return None, f"non-finite metric {means}"
    return means, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    targets = load_dev_targets(args.root)
    methods = discover(args.root)
    results, failed = {}, {}
    for method in sorted(methods):
        means, err = score_method(methods[method], targets)
        if err is not None:
            failed[method] = err
            means = dict(WORST)
        results[method] = {m: float(min(max(means[m], BOUNDS[m][0]), BOUNDS[m][1])) for m in METRICS}
    scores = {
        "experiments": {
            EXPERIMENT: {
                "results": results,
                "_metadata": {
                    "slice": SLICE_NAME,
                    "split": "indist",
                    "system_indices": sorted(targets),
                    "num_samples_required": NUM_SAMPLES,
                },
            }
        },
        "_metadata": {"slice": SLICE_NAME, "methods_scored": sorted(methods), "failed_methods": failed, "worst_values": WORST},
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.scores.with_name(args.scores.name + ".tmp")
    tmp.write_text(json.dumps(scores, indent=2))
    tmp.replace(args.scores)
    if not methods:
        print("WARNING: no prediction files found under checkpoints/ellipse_<split>_pretrained/")
    for method, err in failed.items():
        print(f"FAILED {method}: {err}")
    for method, vals in results.items():
        print(f"{EXPERIMENT:32s} {method:24s} " + " ".join(f"{m}={vals[m]:.4f}" for m in METRICS))
    print(f"wrote {args.scores}")


if __name__ == "__main__":
    main()
