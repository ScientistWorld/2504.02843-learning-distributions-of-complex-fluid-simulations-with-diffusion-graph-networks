#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
C=redteam/common
# Weaker variant (diffusion removed, no spatial correlation): the paper's GM-GNN checkpoint (paper Table 7 INDIST W2 1.07).
python $C/gen_artifacts.py --model gaussian_mixture --method-name gm_gnn --seed 0 --out-root "$HERE/work/artifacts"
python $C/score_artifacts.py --artifacts-root "$HERE/work/artifacts" --work "$HERE/work/sandbox" --out-json "$HERE/scores_test.json"
