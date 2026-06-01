#!/usr/bin/env bash
set -euo pipefail

cd /home/user

# Extend the packaged reproduction to the paper's larger EllipseFlow graph.
METHODS="dgn ldgn vanilla_gnn" \
NUM_SYSTEMS=3 \
NUM_SAMPLES=50 \
DENOISING_STEPS=50 \
BATCH_SIZE=10 \
OUTPUT_DIR=checkpoints/ellipseflow_indist_pretrained \
  scripts/method_ellipseflow.sh

PREDICTIONS_DIR=checkpoints/ellipseflow_indist_pretrained \
MERGE_SCORES=1 \
  scripts/evaluate.sh

python validate.py --compare
python - <<'PY'
import json

with open("scoring/scores.json", "r", encoding="utf-8") as f:
    scores = json.load(f)["experiments"]

experiment = scores["ellipseflow_indist_distribution"]["results"]
baseline_w2 = experiment["vanilla_gnn"]["w2_graph"]
dgn_w2 = experiment["dgn"]["w2_graph"]
ldgn_w2 = experiment["ldgn"]["w2_graph"]
assert min(dgn_w2, ldgn_w2) < baseline_w2, (
    f"EllipseFlow diffusion W2 did not beat deterministic baseline: "
    f"dgn={dgn_w2}, ldgn={ldgn_w2}, baseline={baseline_w2}"
)
for method in ("dgn", "ldgn"):
    assert experiment[method]["sample_r2"] > 0.95, (
        f"EllipseFlow {method} sample_r2 too low: {experiment[method]['sample_r2']}"
    )
    assert experiment[method]["num_denoising_steps"] == 50.0

print("ellipseflow audit passed")
PY
