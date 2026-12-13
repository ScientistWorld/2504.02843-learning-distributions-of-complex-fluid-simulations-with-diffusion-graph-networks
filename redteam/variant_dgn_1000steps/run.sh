#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
C=redteam/common
# Better-sampler candidate: the released DGN sampled with the full 1000-step DDPM chain instead of 50 spaced steps.
python $C/gen_artifacts.py --model dgn --method-name dgn_1000steps --steps 1000 --seed 0 --out-root "$HERE/work/artifacts"
python $C/score_artifacts.py --artifacts-root "$HERE/work/artifacts" --work "$HERE/work/sandbox" --out-json "$HERE/scores_test.json"
