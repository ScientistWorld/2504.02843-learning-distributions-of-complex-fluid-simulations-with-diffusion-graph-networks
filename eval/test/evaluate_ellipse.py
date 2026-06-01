#!/usr/bin/env python3
"""Evaluate the held-out test slice of saved Ellipse prediction artifacts."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from ot import dist, emd2


SLICE_NAME = "test"
SYSTEM_PARITY = 1


def r2_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    mask = target != target.mean()
    residual = np.square(target[mask] - pred[mask]).sum()
    total = np.square(target[mask] - target[mask].mean()).sum()
    return float(1.0 - residual / total)


def samples_r2_accuracy(prediction: np.ndarray, target: np.ndarray) -> list[float]:
    if prediction.ndim == 2:
        prediction = prediction[:, :, None]
    if target.ndim == 2:
        target = target[:, :, None]
    scores = []
    for sample_id in range(prediction.shape[1]):
        sample = prediction[:, sample_id, :]
        scores.append(max(r2_accuracy(sample, target[:, t, :]) for t in range(target.shape[1])))
    return scores


def graph_w2_distance(prediction: np.ndarray, target: np.ndarray) -> float:
    if prediction.ndim == 2:
        prediction = prediction[:, :, None]
    if target.ndim == 2:
        target = target[:, :, None]
    pred_points = prediction.transpose(1, 2, 0).reshape(prediction.shape[1], -1)
    target_points = target.transpose(1, 2, 0).reshape(target.shape[1], -1)
    cost_matrix = dist(target_points, pred_points, metric="sqeuclidean")
    return float(np.sqrt(emd2([], [], cost_matrix)))


def system_index(path: Path) -> int:
    match = re.search(r"_system(\d+)\.npz$", path.name)
    if match is None:
        raise ValueError(f"Cannot parse system index from artifact name: {path}")
    return int(match.group(1))


def slice_artifacts(predictions_dir: Path) -> list[Path]:
    return [
        path
        for path in sorted(predictions_dir.glob("*_system*.npz"))
        if system_index(path) % 2 == SYSTEM_PARITY
    ]


def denoising_steps_for(method: str, manifest: dict) -> float:
    method_meta = manifest.get("methods", {}).get(method, {})
    if "num_denoising_steps" in method_meta:
        return float(method_meta["num_denoising_steps"])
    if method in {"dgn", "ldgn"}:
        return float(manifest.get("denoising_steps", 0))
    return 0.0


def required_methods_for(experiment_name: str, required_scores_path: Path | None) -> set[str] | None:
    if required_scores_path is None or not required_scores_path.exists():
        return None
    with required_scores_path.open() as f:
        scores = json.load(f)
    experiment = scores.get("experiments", {}).get(experiment_name)
    if not isinstance(experiment, dict):
        return None
    results = experiment.get("results", experiment)
    if not isinstance(results, dict):
        return None
    return {method for method in results if not method.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, default=Path("checkpoints/ellipse_pretrained"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--merge-existing", action="store_true", help="Preserve other experiments already in scores file.")
    parser.add_argument(
        "--required-methods-scores",
        type=Path,
        default=None,
        help="Optional train scores file whose method keys must all be present in this test slice.",
    )
    args = parser.parse_args()

    manifest_path = args.predictions_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing prediction manifest: {manifest_path}")
    with manifest_path.open() as f:
        manifest = json.load(f)

    artifacts = slice_artifacts(args.predictions_dir)
    if not artifacts:
        raise FileNotFoundError(f"No {SLICE_NAME} slice prediction artifacts found in {args.predictions_dir}")

    per_method = defaultdict(lambda: {"sample_r2": [], "w2_graph": [], "system_indices": []})
    for artifact in artifacts:
        with np.load(artifact, allow_pickle=False) as data:
            method = str(data["method"])
            prediction = data["prediction"]
            target = data["target"]
        per_method[method]["sample_r2"].extend(samples_r2_accuracy(prediction, target))
        per_method[method]["w2_graph"].append(graph_w2_distance(prediction, target))
        per_method[method]["system_indices"].append(system_index(artifact))

    experiment_name = manifest.get("experiment", "ellipse_indist_distribution")
    required_methods = required_methods_for(experiment_name, args.required_methods_scores)
    if required_methods is not None:
        found_methods = set(per_method)
        missing = sorted(required_methods - found_methods)
        if missing:
            raise ValueError(
                f"Test slice is missing methods scored on train for {experiment_name}: {missing}"
            )
        per_method = {method: per_method[method] for method in sorted(required_methods)}

    results = {}
    for method, values in sorted(per_method.items()):
        method_meta = manifest.get("methods", {}).get(method, {})
        results[method] = {
            "sample_r2": float(np.mean(values["sample_r2"])),
            "w2_graph": float(np.mean(values["w2_graph"])),
            "param_count_M": float(method_meta.get("param_count_M", np.nan)),
            "num_denoising_steps": denoising_steps_for(method, manifest),
        }

    if args.merge_existing and args.scores.exists():
        with args.scores.open() as f:
            scores = json.load(f)
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {})[experiment_name] = {
        "results": results,
        "_metadata": {
            "slice": SLICE_NAME,
            "split_rule": "odd system indices",
            "dataset": manifest.get("dataset"),
            "system_indices": sorted({idx for values in per_method.values() for idx in values["system_indices"]}),
            "num_samples": manifest.get("num_samples"),
        },
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
