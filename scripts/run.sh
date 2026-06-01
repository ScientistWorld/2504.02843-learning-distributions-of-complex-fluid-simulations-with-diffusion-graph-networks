#!/usr/bin/env bash
set -euo pipefail

cd /home/user

scripts/evaluate.sh
scripts/evaluate_train.sh
scripts/evaluate_test.sh
python validate.py --compare

python - <<'PY'
import json

expected = {
    "ellipse_indist_distribution",
    "ellipse_lowre_distribution",
    "ellipse_highre_distribution",
    "ellipse_thin_distribution",
    "ellipse_thick_distribution",
    "ellipse_aoa_distribution",
}
with open("scoring/scores.json", "r", encoding="utf-8") as f:
    scores = json.load(f)["experiments"]

missing = sorted(expected - set(scores))
assert not missing, f"Missing expected Ellipse experiments: {missing}"

for experiment_name in sorted(expected):
    results = scores[experiment_name]["results"]
    baseline_w2 = results["vanilla_gnn"]["w2_graph"]
    best_distribution_w2 = min(results["dgn"]["w2_graph"], results["ldgn"]["w2_graph"])
    assert best_distribution_w2 < baseline_w2, (
        f"{experiment_name}: best distribution w2_graph={best_distribution_w2} "
        f"does not beat deterministic baseline={baseline_w2}"
    )
    for method in ("dgn", "ldgn"):
        for metric in ("mean_r2", "std_mae"):
            assert metric in results[method], (
                f"{experiment_name}: {method} missing constraint metric {metric}"
            )
        assert results[method]["sample_r2"] > 0.95, (
            f"{experiment_name}: {method} sample_r2 too low: {results[method]['sample_r2']}"
        )
        assert results[method]["num_sampling_steps"] == 50.0, (
            f"{experiment_name}: {method} sampling steps changed"
        )

print("secondary-claims audit passed for", len(expected), "Ellipse experiments")
PY
