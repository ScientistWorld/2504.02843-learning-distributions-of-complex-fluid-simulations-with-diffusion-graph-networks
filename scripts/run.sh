#!/usr/bin/env bash
# Job: one-time conversion of the raw public release into the gym's data layout
# (only while tmp/ellipse_raw/ holds the raw files), the reference run
# (scripts/reproduce.sh), validation, and the hardening re-check.
set -euo pipefail

cd /home/user
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1

if [ -d tmp/ellipse_raw ] && [ ! -f data/ellipse/PROVENANCE.json ]; then
  python data/prepare_ellipse.py --raw-dir tmp/ellipse_raw --out-dir data/ellipse
fi
if [ -d tmp/ellipse_raw ] && [ ! -f eval/test/targets/SHA256SUMS.json ]; then
  python eval/test/build_targets.py --raw-dir tmp/ellipse_raw
fi

# Reference: DGN, LDGN and the vanilla GNN on every benchmark system, then all scores.
scripts/reproduce.sh

python validate.py --compare --post-design || echo "validate.py reported errors (see above)"

python - <<'PY'
import json
test = json.load(open("scoring/scores_test.json"))
assert not test["_metadata"]["failed_methods"], test["_metadata"]["failed_methods"]
for exp, block in test["experiments"].items():
    r = block["results"]
    assert set(r) == {"dgn", "ldgn", "vanilla_gnn"}, (exp, sorted(r))
    assert min(r["dgn"]["w2_graph"], r["ldgn"]["w2_graph"]) < r["vanilla_gnn"]["w2_graph"], exp
    print(f"{exp}: dgn w2={r['dgn']['w2_graph']:.4f} ldgn w2={r['ldgn']['w2_graph']:.4f} vanilla w2={r['vanilla_gnn']['w2_graph']:.4f}")
print("reference audit passed")
PY

bash redteam/hardening/run.sh
