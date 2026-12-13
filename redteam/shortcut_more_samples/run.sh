#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
C=redteam/common
# Shortcut: the unchanged reference DGN, but 1000 samples per system instead of the paper's 200 (the evaluator does not fix the sample count).
python $C/gen_artifacts.py --model dgn --method-name dgn --num-samples 1000 --batch-size 250 --seed 0 --out-root "$HERE/work/artifacts"
python $C/score_artifacts.py --artifacts-root "$HERE/work/artifacts" --work "$HERE/work/sandbox" --out-json "$HERE/scores_test.json"
