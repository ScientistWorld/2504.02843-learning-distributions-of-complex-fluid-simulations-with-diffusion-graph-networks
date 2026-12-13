#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
C=redteam/common
# Better-model candidate (more data): continue training the released DGN with the paper's objective on states drawn from the whole stored training trajectories (63-98 states) instead of the first 10.
# Same number of optimizer steps as the nt10 control (read from its record when present).
CTRL="$ROOT/redteam/variant_dgn_finetune_nt10/work/dgn_ft_nt10.json"
ITERS="${FT_ITERS:-12000}"
if [ -f "$CTRL" ]; then ITERS="$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['iterations'])" "$CTRL")"; fi
python $C/finetune_dgn.py --states full --iters "$ITERS" --lr 1e-5 --out "$HERE/work/dgn_ft_fulltraj.chk"
python $C/gen_artifacts.py --model dgn --checkpoint "$HERE/work/dgn_ft_fulltraj.chk" --method-name dgn_ft_fulltraj --seed 0 --out-root "$HERE/work/artifacts"
python $C/score_artifacts.py --artifacts-root "$HERE/work/artifacts" --work "$HERE/work/sandbox" --out-json "$HERE/scores_test.json"
