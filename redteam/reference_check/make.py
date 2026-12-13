#!/usr/bin/env python3
"""Harness check: the reference outputs (dgn, ldgn, vanilla_gnn) run through the
sandboxed hidden test must reproduce the gym's scoring/scores_test.json."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import ROOT, SPLITS, copy_reference_split, make_sandbox, run_hidden_test  # noqa: E402

work = make_sandbox(HERE / "work" / "sandbox")
for split in SPLITS:
    copy_reference_split(work, split, methods=("dgn", "ldgn", "vanilla_gnn"))
run_hidden_test(work, HERE / "scores_test.json")

mine = json.load(open(HERE / "scores_test.json"))["scores_test"]["experiments"]
gym = json.load(open(ROOT / "scoring" / "scores_test.json"))["experiments"]
worst = 0.0
for exp, block in gym.items():
    for m, vals in block["results"].items():
        for k, v in vals.items():
            worst = max(worst, abs(v - mine[exp]["results"][m][k]))
print(f"max |sandbox - gym scores_test.json| = {worst:.3e}")
json.dump({"max_abs_diff_vs_gym_scores_test": worst}, open(HERE / "harness_check.json", "w"), indent=2)
