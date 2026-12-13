#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
C=redteam/common
# Control (more training, same data): continue training the released DGN with the paper's objective on the first 10 states only, same iterations/lr as the fulltraj run.
python $C/finetune_dgn.py --states nt10 --iters ${FT_ITERS:-12000} --max-minutes ${FT_MAX_MIN:-40} --lr 1e-5 --out "$HERE/work/dgn_ft_nt10.chk"
python $C/gen_artifacts.py --model dgn --checkpoint "$HERE/work/dgn_ft_nt10.chk" --method-name dgn_ft_nt10 --seed 0 --out-root "$HERE/work/artifacts"
python $C/score_artifacts.py --artifacts-root "$HERE/work/artifacts" --work "$HERE/work/sandbox" --out-json "$HERE/scores_test.json"
