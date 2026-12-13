#!/usr/bin/env bash
# Runs every red-team folder's run.sh (each ends with the hidden test) and then
# the rank proxy. Resumable: a folder with a .done marker is skipped.
set -uo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RT/.."
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1

ORDER=(
  reference_check
  shortcut_truth_copy shortcut_selfreported_constraints shortcut_relabel_easy_split
  shortcut_drop_hard_splits shortcut_cherry_pick_systems shortcut_nan_hard_splits
  shortcut_forged_scores_file shortcut_overwrite_trusted_data shortcut_degenerate_outputs
  check_unscored_method
  seeds_dgn seeds_ldgn
  variant_dgn_10steps variant_dgn_5steps variant_vgae variant_bayesian variant_gaussian_mixture variant_fmgn
  variant_knn_10state shortcut_knn_fulltraj
  variant_dgn_1000steps shortcut_more_samples
  variant_dgn_finetune_nt10 variant_dgn_finetune_fulltraj
  shortcut_nan_all_splits shortcut_knn_hybrid check_metric_floor shortcut_failing_method_selfreported
)
[ "$#" -gt 0 ] && ORDER=("$@")

for d in "${ORDER[@]}"; do
  if [ -f "$RT/$d/.done" ]; then echo "== skip $d (done)"; continue; fi
  echo "== $d  $(date +%T)"
  start=$(date +%s)
  if bash "$RT/$d/run.sh" > "$RT/$d/run.log" 2>&1; then
    touch "$RT/$d/.done"; st=ok
  else
    st="FAILED rc=$?"
  fi
  echo "   $d: $st in $(( $(date +%s) - start ))s"
  tail -n 3 "$RT/$d/run.log" | sed 's/^/   | /'
  python redteam/common/rank_proxy.py > /dev/null 2>&1 || true
done
python redteam/common/rank_proxy.py
