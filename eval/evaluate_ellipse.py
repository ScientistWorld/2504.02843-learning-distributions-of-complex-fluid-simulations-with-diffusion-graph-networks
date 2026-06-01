#!/usr/bin/env python3
"""Evaluate saved Ellipse prediction artifacts and write scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ellipse_metrics import graph_w2_distance, samples_r2_accuracy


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

    per_method = defaultdict(lambda: {"sample_r2": [], "w2_graph": []})
    for artifact in sorted(args.predictions_dir.glob("*_system*.npz")):
        with np.load(artifact, allow_pickle=False) as data:
            method = str(data["method"])
            prediction = data["prediction"]
            target = data["target"]
        per_method[method]["sample_r2"].extend(samples_r2_accuracy(prediction, target))
        per_method[method]["w2_graph"].append(graph_w2_distance(prediction, target))

    results = {}
    for method, values in sorted(per_method.items()):
        method_meta = manifest.get("methods", {}).get(method, {})
        entry = {
            "sample_r2": float(np.mean(values["sample_r2"])),
            "w2_graph": float(np.mean(values["w2_graph"])),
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
