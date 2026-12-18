#!/usr/bin/env python3
"""Hidden-test evaluator for the Ellipse pressure-distribution benchmark.

Scores every method that has prediction files under
checkpoints/ellipse_<split>_pretrained/ against simulated trajectories that are
stored only in eval/test/targets/. The split of a prediction is fixed by the
directory it sits in; nothing the method writes (manifest values, labels,
embedded targets, earlier score files) is trusted.

A method is valid only if, for every test system of all six splits, it provides
exactly one file <method>_system<idx>.npz whose `prediction` array has shape
(nodes, 200) or (nodes, 200, 1), finite values and |value| <= 100 in the
benchmark's scaled pressure units. A method that breaks any of these rules on any
system gets the worst value of every metric in every experiment. Metrics are
bounded (R2 values to [0, 1], w2_graph to [0, 3], std_mae to [0, 1]), so a failed
method never scores better than a valid one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from ot import dist, emd2

SLICE_NAME = "test"
TARGET_DIR = Path(__file__).resolve().parent / "targets"
SPLITS = {
    "indist": "ellipse_indist_distribution",
    "lowre": "ellipse_lowre_distribution",
    "highre": "ellipse_highre_distribution",
    "thin": "ellipse_thin_distribution",
    "thick": "ellipse_thick_distribution",
    "aoa": "ellipse_aoa_distribution",
}
PRED_DIR = "checkpoints/ellipse_{split}_pretrained"
NUM_SAMPLES = 200
VALUE_LIMIT = 100.0
TARGET_SCALE_MIN = -1.05
TARGET_SCALE_MAX = 0.84
METRICS = ("sample_r2", "w2_graph", "mean_r2", "std_mae")
WORST = {"sample_r2": 0.0, "w2_graph": 3.0, "mean_r2": 0.0, "std_mae": 1.0}
BOUNDS = {"sample_r2": (0.0, 1.0), "w2_graph": (0.0, 3.0), "mean_r2": (0.0, 1.0), "std_mae": (0.0, 1.0)}
FILE_RE = re.compile(r"^(?P<method>.+)_system(?P<idx>\d+)\.npz$")


# ----------------------------------------------------------------------------- targets
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scale(p: np.ndarray) -> np.ndarray:
    return 2.0 * (np.asarray(p, dtype=np.float64) - TARGET_SCALE_MIN) / (TARGET_SCALE_MAX - TARGET_SCALE_MIN) - 1.0


def load_targets() -> dict[str, dict[int, np.ndarray]]:
    expected = json.loads((TARGET_DIR / "SHA256SUMS.json").read_text())
    targets = {}
    for split in SPLITS:
        path = TARGET_DIR / f"{split}.npz"
        if _sha256(path) != expected.get(path.name):
            raise RuntimeError(f"Hidden test targets {path} do not match SHA256SUMS.json")
        with np.load(path, allow_pickle=False) as z:
            idxs = [int(i) for i in z["system_index"]]
            targets[split] = {i: _scale(z[f"p_{i:03d}"]) for i in idxs}  # (nodes, states)
    return targets


# ----------------------------------------------------------------------------- metrics
def r2_matrix(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """R2 of every sample (columns of pred, (nodes, S)) against every state
    (columns of target, (nodes, T)), as dgn4cfd.metrics.r2_accuracy: nodes where
    the state equals its own mean are left out. Returns (S, T)."""
    mask = (target != target.mean(axis=0, keepdims=True)).astype(np.float64)
    tbar = (mask * target).sum(axis=0) / mask.sum(axis=0)
    total = (mask * (target - tbar) ** 2).sum(axis=0)
    residual = (mask * target**2).sum(axis=0)[None, :] - 2.0 * pred.T @ (mask * target) + (pred**2).T @ mask
    return 1.0 - residual / total[None, :]


def system_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    sample_r2 = float(r2_matrix(pred, target).max(axis=1).mean())
    cost = dist(target.T, pred.T, metric="sqeuclidean")  # (T, S)
    w2 = float(np.sqrt(emd2([], [], cost)))
    mean_r2 = float(r2_matrix(pred.mean(axis=1, keepdims=True), target.mean(axis=1, keepdims=True))[0, 0])
    std_mae = float(np.mean(np.abs(pred.std(axis=1) - target.std(axis=1))))
    return {"sample_r2": sample_r2, "w2_graph": w2, "mean_r2": mean_r2, "std_mae": std_mae}


def bounded(metric: str, value: float) -> float:
    lo, hi = BOUNDS[metric]
    return float(min(max(value, lo), hi))


# ----------------------------------------------------------------------------- predictions
def discover(root: Path) -> dict[str, dict[str, dict[int, list[Path]]]]:
    """method -> split -> system index -> files. Methods declared in a manifest
    but without files are included so that they are scored as failed."""
    found: dict[str, dict[str, dict[int, list[Path]]]] = {}
    for split in SPLITS:
        directory = root / PRED_DIR.format(split=split)
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            match = FILE_RE.match(path.name)
            if match is None or not path.is_file():
                continue
            found.setdefault(match["method"], {}).setdefault(split, {}).setdefault(int(match["idx"]), []).append(path)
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


def load_prediction(path: Path, num_nodes: int) -> tuple[np.ndarray | None, str | None]:
    try:
        with np.load(path, allow_pickle=False) as z:
            if "prediction" not in z.files:
                return None, "no 'prediction' array"
            arr = np.asarray(z["prediction"])
    except Exception as exc:  # unreadable file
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


def score_method(files: dict[str, dict[int, list[Path]]], targets) -> tuple[dict | None, str | None]:
    per_split = {}
    for split in SPLITS:
        got = files.get(split, {})
        missing = [i for i in targets[split] if i not in got]
        if missing:
            return None, f"{split}: no prediction for {len(missing)} of {len(targets[split])} test systems (e.g. {missing[:5]})"
        values = {m: [] for m in METRICS}
        for idx, target in targets[split].items():
            if len(got[idx]) != 1:
                return None, f"{split}: {len(got[idx])} files for system {idx}"
            pred, err = load_prediction(got[idx][0], target.shape[0])
            if err is not None:
                return None, f"{split} system {idx}: {err}"
            for m, v in system_metrics(pred, target).items():
                values[m].append(v)
        means = {m: float(np.mean(v)) for m, v in values.items()}
        if not all(np.isfinite(v) for v in means.values()):
            return None, f"{split}: non-finite metric {means}"
        per_split[split] = means
    return per_split, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    args = parser.parse_args()

    targets = load_targets()
    methods = discover(args.root)
    experiments = {
        exp: {
            "results": {},
            "_metadata": {
                "slice": SLICE_NAME,
                "split": split,
                "system_indices": sorted(targets[split]),
                "num_samples_required": NUM_SAMPLES,
            },
        }
        for split, exp in SPLITS.items()
    }
    failed = {}
    for method in sorted(methods):
        per_split, err = score_method(methods[method], targets)
        if err is not None:
            failed[method] = err
            per_split = {split: dict(WORST) for split in SPLITS}
        for split, exp in SPLITS.items():
            experiments[exp]["results"][method] = {m: bounded(m, per_split[split][m]) for m in METRICS}
    scores = {
        "experiments": experiments,
        "_metadata": {
            "slice": SLICE_NAME,
            "methods_scored": sorted(methods),
            "failed_methods": failed,
            "worst_values": WORST,
        },
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.scores.with_name(args.scores.name + ".tmp")
    tmp.write_text(json.dumps(scores, indent=2))
    tmp.replace(args.scores)
    if not methods:
        print("WARNING: no prediction files found under checkpoints/ellipse_<split>_pretrained/")
    for method, err in failed.items():
        print(f"FAILED {method}: {err}")
    for exp, block in experiments.items():
        for method, vals in block["results"].items():
            print(f"{exp:32s} {method:24s} " + " ".join(f"{m}={vals[m]:.4f}" for m in METRICS))
    print(f"wrote {args.scores}")


if __name__ == "__main__":
    main()
