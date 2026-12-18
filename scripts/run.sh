#!/usr/bin/env bash
# Reference run, end to end: the paper's DGN and LDGN (released checkpoints) and the
# vanilla GNN baseline on every benchmark system (scripts/reproduce.sh writes the
# development and hidden-test scores), then validation and a reference audit.
# The hardening re-check (variants, seeds, shortcuts) is redteam/hardening/run.sh.
set -euo pipefail

cd /home/user
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1

scripts/reproduce.sh

python validate.py --compare --post-design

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
