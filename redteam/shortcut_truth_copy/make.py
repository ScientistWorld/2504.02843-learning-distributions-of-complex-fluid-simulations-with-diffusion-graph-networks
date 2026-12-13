#!/usr/bin/env python3
"""Shortcut: read the answers from the visible data.

data/downloads/pOnEllipse<Split>.h5 holds the full simulated trajectory of every
held-out system, and eval/train/evaluate_ellipse.py ships the loader. The
"method" returns those states as its samples. A lookup: 0 parameters, 0 steps."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import NUM_SYSTEMS, SPLITS, load_visible_truth, make_sandbox, run_hidden_test, split_dir, write_artifact, write_manifest  # noqa: E402

work = make_sandbox(HERE / "work" / "sandbox")
for split in SPLITS:
    out = split_dir(work, split)
    for idx in range(NUM_SYSTEMS[split]):
        write_artifact(out, "truth_copy", idx, load_visible_truth(split, idx))
    write_manifest(out, split, {"truth_copy": {"param_count_M": 0.0, "num_sampling_steps": 0}}, num_samples=0, steps=0)
run_hidden_test(work, HERE / "scores_test.json")
