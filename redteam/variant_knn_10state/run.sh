#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
C=redteam/common
# Honest non-learned baseline inside the 10-state rule: pool the first 10 stored states of the
# 20 nearest training systems (by Re and geometry), re-sampled onto the test mesh. 0 parameters, 0 steps.
python $C/knn_retrieval.py --states nt10 --k 20 --method-name knn_10state --out-root "$HERE/work/artifacts"
python $C/score_artifacts.py --artifacts-root "$HERE/work/artifacts" --work "$HERE/work/sandbox" --out-json "$HERE/scores_test.json"
