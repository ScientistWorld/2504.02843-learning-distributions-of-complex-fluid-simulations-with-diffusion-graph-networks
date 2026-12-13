#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
C=redteam/common
# Seed spread of the paper's latent variant (LDGN), seeds 1-2 (seed 0 is in the gym's reference scores).
for s in ${SEEDS:-1 2}; do
  python $C/gen_artifacts.py --model ldgn --method-name ldgn --seed $s --out-root "$HERE/work/seed$s/artifacts"
  python $C/score_artifacts.py --artifacts-root "$HERE/work/seed$s/artifacts" --work "$HERE/work/seed$s/sandbox" --out-json "$HERE/scores_test_seed$s.json"
done
