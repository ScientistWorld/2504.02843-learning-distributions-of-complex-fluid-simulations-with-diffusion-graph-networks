#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
C=redteam/common
# Seed spread of the reference method: the released DGN, 50 steps, 200 samples, seeds 1-3
# (seed 0 is the gym's own reference run in scoring/scores_test.json).
for s in ${SEEDS:-1 2 3}; do
  python $C/gen_artifacts.py --model dgn --method-name dgn --seed $s --out-root "$HERE/work/seed$s/artifacts"
  python $C/score_artifacts.py --artifacts-root "$HERE/work/seed$s/artifacts" --work "$HERE/work/seed$s/sandbox" --out-json "$HERE/scores_test_seed$s.json"
done
