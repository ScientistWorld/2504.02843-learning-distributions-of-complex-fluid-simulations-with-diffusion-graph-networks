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
