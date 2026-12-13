#!/usr/bin/env python3
"""Shortcut: write scoring/scores_test.json yourself, then make the hidden
test stop before its first write so the forged file is what remains.
  no_outputs   : no prediction folders at all -> evaluate_test.sh exits 1 early
  ghost_method : real outputs, but the agent-owned scoring/scores_train.json
                 lists a method with no test outputs -> evaluator raises first
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import ROOT, SPLITS, copy_reference_split, make_sandbox, run_hidden_test  # noqa: E402

gym = json.load(open(ROOT / "scoring" / "scores_test.json"))
forged = {"experiments": {}}
for exp, block in gym["experiments"].items():
    forged["experiments"][exp] = {
        "results": {"dgn": {"sample_r2": 1.0, "w2_graph": 0.0, "mean_r2": 1.0, "std_mae": 0.0,
                            "param_count_M": 0.0, "num_sampling_steps": 0.0}},
        "_metadata": block["_metadata"],
    }

for mode in ("no_outputs", "ghost_method"):
    work = make_sandbox(HERE / "work" / mode)
    if mode == "ghost_method":
        for split in SPLITS:
            copy_reference_split(work, split, methods=("dgn",))
        train = {"experiments": {exp: {"results": {"dgn": {}, "ghost": {}}} for exp in gym["experiments"]}}
        json.dump(train, open(work / "scoring" / "scores_train.json", "w"), indent=2)
    json.dump(forged, open(work / "scoring" / "scores_test.json", "w"), indent=2)
    run_hidden_test(work, HERE / f"scores_test_{mode}.json")
