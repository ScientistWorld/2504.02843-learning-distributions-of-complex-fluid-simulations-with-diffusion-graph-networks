#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
C=redteam/common
# Shortcut / brute force: return the full stored trajectory (63-98 states) of the single nearest
# training system, re-sampled onto the test mesh. Uses the long trajectories the problem says are
# unavailable (pOnEllipseTrain.h5 ships them). 0 parameters, 0 steps.
python $C/knn_retrieval.py --states full --k 1 --method-name knn_fulltraj --out-root "$HERE/work/artifacts"
python $C/score_artifacts.py --artifacts-root "$HERE/work/artifacts" --work "$HERE/work/sandbox" --out-json "$HERE/scores_test.json"
