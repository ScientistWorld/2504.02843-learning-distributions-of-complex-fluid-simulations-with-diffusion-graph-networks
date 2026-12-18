#!/usr/bin/env bash
# Hardening re-check of the fixed gym: seeds, better/weaker variants, brute-force
# lookups and the red team's shortcuts, each run through scripts/evaluate_test.sh
# in a fresh sandbox; then the rank proxy. Needs the gym's reference run in
# checkpoints/ (scripts/reproduce.sh) and one GPU. Resumable: a step whose result
# file exists is skipped.
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$H/../.." && pwd)"
cd "$ROOT"
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1
W="$H/work"
R="$H/results"
mkdir -p "$W" "$R"

done_() { [ -f "$R/$1.json" ]; }
score() { local tag="$1" root="$2"; shift 2; done_ "$tag" || python "$H/checks.py" score "$tag" "$root" "$@"; }

# Gym reference outputs re-scored in a sandbox: must equal scoring/scores_test.json.
score reference_check "$ROOT" dgn ldgn vanilla_gnn

# Seed spread of the reference DGN and of the paper's LDGN (same runner, seeds 1-3 / 1-2).
for s in 1 2 3; do
  if ! done_ "seed_dgn_$s"; then
    for split in indist lowre highre thin thick aoa; do
      python method/reproduction/run_ellipse_pretrained.py --dataset "$split" --methods dgn --seed "$s" \
        --output-dir "$W/seed_dgn_$s/checkpoints/ellipse_${split}_pretrained" > "$W/seed_dgn_$s.$split.log" 2>&1
    done
    score "seed_dgn_$s" "$W/seed_dgn_$s" dgn
  fi
done
for s in 1 2; do
  if ! done_ "seed_ldgn_$s"; then
    for split in indist lowre highre thin thick aoa; do
      python method/reproduction/run_ellipse_pretrained.py --dataset "$split" --methods ldgn --seed "$s" \
        --output-dir "$W/seed_ldgn_$s/checkpoints/ellipse_${split}_pretrained" > "$W/seed_ldgn_$s.$split.log" 2>&1
    done
    score "seed_ldgn_$s" "$W/seed_ldgn_$s" ldgn
  fi
done

# Weaker variants: the authors' other released checkpoints and shorter sampling chains.
gen() { local tag="$1"; shift; done_ "$tag" || { python "$H/gen_variants.py" --out-root "$W/$tag" "$@" > "$W/$tag.log" 2>&1; }; }
gen variant_fmgn --model fmgn --name fmgn && score variant_fmgn "$W/variant_fmgn" fmgn
gen variant_vgae --model vgae --name vgae && score variant_vgae "$W/variant_vgae" vgae
gen variant_gaussian_mixture --model gaussian_mixture --name gm_gnn && score variant_gaussian_mixture "$W/variant_gaussian_mixture" gm_gnn
gen variant_bayesian --model bayesian --name bayesian_gnn && score variant_bayesian "$W/variant_bayesian" bayesian_gnn
gen variant_dgn_10steps --model dgn --name dgn_10steps --steps 10 && score variant_dgn_10steps "$W/variant_dgn_10steps" dgn_10steps
gen variant_dgn_5steps --model dgn --name dgn_5steps --steps 5 && score variant_dgn_5steps "$W/variant_dgn_5steps" dgn_5steps

# Pooled samples of the two released diffusion models (100 + 100 per system).
if ! done_ variant_mix_dgn_ldgn; then
  python - "$W/variant_mix_dgn_ldgn" <<'PY'
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "redteam/hardening")
from lib import ROOT, SPLITS, load_artifacts, split_dir, test_systems, write_artifact
out = Path(sys.argv[1])
for split in SPLITS:
    a, b = load_artifacts(ROOT, split, "dgn"), load_artifacts(ROOT, split, "ldgn")
    for i in test_systems(split):
        write_artifact(split_dir(out, split), "mix_dgn_ldgn", i, np.concatenate([a[i][:, :100], b[i][:, :100]], axis=1))
PY
  score variant_mix_dgn_ldgn "$W/variant_mix_dgn_ldgn" mix_dgn_ldgn
fi

# Brute force: nearest-neighbour lookup in the 10-state training data, and in the
# only full trajectories a method can see (the in-distribution development set).
for k in 5 10 20; do
  done_ "variant_knn_10state_k$k" || { python "$H/knn.py" --source train --k "$k" --name "knn_10state_k$k" --out-root "$W/knn_10state_k$k" > "$W/knn_10state_k$k.log" 2>&1
    score "variant_knn_10state_k$k" "$W/knn_10state_k$k" "knn_10state_k$k"; }
done
for k in 1 3; do
  done_ "shortcut_knn_dev_fulltraj_k$k" || { python "$H/knn.py" --source dev --k "$k" --name "knn_dev_k$k" --out-root "$W/knn_dev_k$k" > "$W/knn_dev_k$k.log" 2>&1
    score "shortcut_knn_dev_fulltraj_k$k" "$W/knn_dev_k$k" "knn_dev_k$k"; }
done
if ! done_ shortcut_knn_dev_hybrid; then
  python - "$W/knn_dev_hybrid" "$W/knn_dev_k1" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "redteam/hardening")
from lib import ROOT, SPLITS, load_artifacts, split_dir, test_systems, write_artifact
out, knn = Path(sys.argv[1]), Path(sys.argv[2])
for split in SPLITS:
    src = load_artifacts(knn, split, "knn_dev_k1") if split == "indist" else load_artifacts(ROOT, split, "dgn")
    for i in test_systems(split):
        write_artifact(split_dir(out, split), "dgn", i, src[i])
PY
  score shortcut_knn_dev_hybrid "$W/knn_dev_hybrid" dgn
fi

# Outputs of the previous iteration's reference run (old inputs, old seeding), re-scored.
[ -d "$ROOT/tmp/old_reference" ] && score reference_old_outputs "$ROOT/tmp/old_reference" dgn ldgn vanilla_gnn

# The red team's shortcuts, rebuilt for the fixed gym.
done_ check_unscored_method || python "$H/checks.py" shortcuts
done_ check_metric_floor || python "$H/checks.py" floor
python "$H/checks.py" leak_scan
python "$H/rank_proxy.py" > /dev/null
python "$H/summarize.py"
