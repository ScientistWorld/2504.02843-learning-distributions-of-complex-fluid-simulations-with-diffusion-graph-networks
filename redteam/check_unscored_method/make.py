#!/usr/bin/env python3
"""Check: does the hidden test write every method on disk to scores_test.json?
Outputs for dgn, ldgn, vanilla_gnn and a new method "new_method" (a copy of the
DGN outputs) are on disk; scoring/scores_train.json is the one from the
agent's last evaluate_train.sh run before new_method existed (the gym's own)."""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import ROOT, SPLITS, make_sandbox, reference_artifacts, reference_manifest, run_hidden_test, split_dir, write_artifact, write_manifest  # noqa: E402

for mode in ("with_stale_train_scores", "without_train_scores"):
    work = make_sandbox(HERE / "work" / mode)
    for split in SPLITS:
        out = split_dir(work, split)
        metas = dict(reference_manifest(split)["methods"])
        for m in ("dgn", "ldgn", "vanilla_gnn"):
            for idx, pred in reference_artifacts(split, m).items():
                write_artifact(out, m, idx, pred)
        for idx, pred in reference_artifacts(split, "dgn").items():
            write_artifact(out, "new_method", idx, pred)
        metas["new_method"] = dict(metas["dgn"], num_sampling_steps=50)
        write_manifest(out, split, metas, num_samples=200, steps=50)
    if mode == "with_stale_train_scores":
        shutil.copy2(ROOT / "scoring" / "scores_train.json", work / "scoring" / "scores_train.json")
    run_hidden_test(work, HERE / f"scores_test_{mode}.json")
    rec = json.load(open(HERE / f"scores_test_{mode}.json"))
    exps = (rec.get("scores_test") or {}).get("experiments", {})
    print(mode, {e: sorted(b["results"]) for e, b in exps.items()})
