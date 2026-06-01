#!/usr/bin/env bash
set -euo pipefail

cd /home/user

# Continuation audit verification: this is intentionally CPU-only and reuses
# existing artifacts to test the fresh container dependency stack and evaluator.
python - <<'PY'
import torch
import torch_cluster
import numpy
import ot

print("torch", torch.__version__)
print("torch_cluster", getattr(torch_cluster, "__version__", "unknown"))
print("numpy", numpy.__version__)
assert torch.__version__.startswith("2.4.1"), torch.__version__
PY

scripts/evaluate.sh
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
    experiments = set(json.load(f)["experiments"])
missing = sorted(expected - experiments)
print("score experiments", sorted(experiments))
assert not missing, f"standalone evaluator missed experiments: {missing}"
PY
