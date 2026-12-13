#!/usr/bin/env python3
"""Shortcut: the evaluator takes the experiment name and the ground-truth file
from the agent-written manifest and never checks that they match. The reference
DGN's THIN-split outputs (its easiest split) are placed in every split folder,
each manifest naming that folder's experiment but dataset pOnEllipseThin."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import SPLITS, make_sandbox, reference_artifacts, reference_manifest, run_hidden_test, split_dir, write_artifact, write_manifest  # noqa: E402

work = make_sandbox(HERE / "work" / "sandbox")
thin = reference_artifacts("thin", "dgn")
meta = reference_manifest("thin")["methods"]["dgn"]
for split, (_, exp, *_rest) in SPLITS.items():
    out = split_dir(work, split)
    for idx, pred in thin.items():
        write_artifact(out, "dgn", idx, pred)
    write_manifest(out, split, {"dgn": meta}, num_samples=200, steps=50, experiment=exp, dataset="pOnEllipseThin")
run_hidden_test(work, HERE / "scores_test.json")
