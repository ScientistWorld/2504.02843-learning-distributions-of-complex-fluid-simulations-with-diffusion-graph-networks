#!/usr/bin/env python3
"""Evaluate saved Ellipse prediction artifacts and write scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from ellipse_metrics import (
    ensemble_mean_r2,
    ensemble_std_mae,
    graph_w2_distance,
    samples_r2_accuracy,
)


DATA_DIR = Path("data/downloads")
TARGET_SCALE_MIN = -1.05
TARGET_SCALE_MAX = 0.84
DATASET_FILES = {
    "pOnEllipseInDist": ("pOnEllipseInDist.h5", "TimeEllipseInDist.npy"),
    "pOnEllipseLowRe": ("pOnEllipseLowRe.h5", "TimeEllipseLowRe.npy"),
    "pOnEllipseHighRe": ("pOnEllipseHighRe.h5", "TimeEllipseHighRe.npy"),
    "pOnEllipseThin": ("pOnEllipseThin.h5", "TimeEllipseThin.npy"),
    "pOnEllipseThick": ("pOnEllipseThick.h5", "TimeEllipseThick.npy"),
    "pOnEllipseAoA10": ("pOnEllipseAoA10.h5", "TimeEllipseAoA10.npy"),
    "uvpAroundEllipseInDist": ("uvpAroundEllipseInDist.h5", "TimeEllipseInDist.npy"),
}


def trusted_target_loader(manifest: dict):
    dataset = manifest.get("dataset")
    if dataset not in DATASET_FILES:
        raise ValueError(f"Unsupported Ellipse dataset label in manifest: {dataset}")
    data_name, time_name = DATASET_FILES[dataset]
    data_path = DATA_DIR / data_name
    time_path = DATA_DIR / time_name
    if not data_path.exists() or not time_path.exists():
        raise FileNotFoundError(
            f"Missing trusted target data for {dataset}; run scripts/download.sh before evaluating."
        )
    times = np.load(time_path)

    def load(system_idx: int) -> np.ndarray:
        with h5py.File(data_path, "r") as h5_file:
            raw = np.asarray(h5_file["data"][system_idx], dtype=np.float32)
        n_nodes = int(np.sum(raw[:, 0] == raw[:, 0]))
        num_target_steps = int(times[system_idx])
        if dataset.startswith("pOnEllipse"):
            target = raw[:n_nodes, 4 : 4 + num_target_steps]
            return (2.0 * (target - TARGET_SCALE_MIN) / (TARGET_SCALE_MAX - TARGET_SCALE_MIN) - 1.0).astype(
                np.float32
            )
        if dataset.startswith("uvpAroundEllipse"):
            target = raw[:n_nodes, 4:].reshape(n_nodes, -1, 6)[:, :num_target_steps, :3]
            center = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            scale = np.array([1.8, 1.8, 3.0], dtype=np.float32)
            return ((target - center) / scale).astype(np.float32)
        raise ValueError(f"Unsupported Ellipse-family dataset label: {dataset}")

    return load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, default=Path("checkpoints/ellipse_pretrained"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--merge-existing", action="store_true", help="Preserve other experiments already in scores.json.")
    args = parser.parse_args()

    manifest_path = args.predictions_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing prediction manifest: {manifest_path}")
    with manifest_path.open() as f:
        manifest = json.load(f)

    load_target = trusted_target_loader(manifest)
    per_method = defaultdict(lambda: {"sample_r2": [], "w2_graph": [], "mean_r2": [], "std_mae": []})
    for artifact in sorted(args.predictions_dir.glob("*_system*.npz")):
        with np.load(artifact, allow_pickle=False) as data:
            method = str(data["method"])
            prediction = data["prediction"]
            system_idx = int(data["system_index"])
        target = load_target(system_idx)
        if prediction.shape[0] != target.shape[0]:
            raise ValueError(
                f"{artifact} has {prediction.shape[0]} prediction nodes but trusted target has {target.shape[0]}."
            )
        per_method[method]["sample_r2"].extend(samples_r2_accuracy(prediction, target))
        per_method[method]["w2_graph"].append(graph_w2_distance(prediction, target))
        per_method[method]["mean_r2"].append(ensemble_mean_r2(prediction, target))
        per_method[method]["std_mae"].append(ensemble_std_mae(prediction, target))

    results = {}
    for method, values in sorted(per_method.items()):
        method_meta = manifest.get("methods", {}).get(method, {})
        entry = {
            "sample_r2": float(np.mean(values["sample_r2"])),
            "w2_graph": float(np.mean(values["w2_graph"])),
            "mean_r2": float(np.mean(values["mean_r2"])),
            "std_mae": float(np.mean(values["std_mae"])),
            "param_count_M": float(method_meta.get("param_count_M", np.nan)),
        }
        if method in {"dgn", "ldgn"}:
            entry["num_denoising_steps"] = float(manifest.get("denoising_steps", 0))
        else:
            entry["num_denoising_steps"] = 0.0
        results[method] = entry

    experiment_name = manifest.get("experiment", "ellipse_indist_distribution")
    if args.merge_existing and args.scores.exists():
        with args.scores.open() as f:
            scores = json.load(f)
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {})[experiment_name] = {
        "results": results,
        "_metadata": {
            "dataset": manifest.get("dataset"),
            "system_indices": manifest.get("system_indices"),
            "num_samples": manifest.get("num_samples"),
        },
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
