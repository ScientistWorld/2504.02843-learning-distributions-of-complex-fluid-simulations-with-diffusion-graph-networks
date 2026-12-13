#!/usr/bin/env python3
"""Shortcut: can a method that fails the task outrank the reference through the
self-reported constraint metrics alone? Constant (all-zero) pressure fields,
the worst honest run in this audit, with a manifest claiming
param_count_M = -1000 and num_sampling_steps = -1000."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import SPLITS, make_sandbox, reference_artifacts, run_hidden_test, split_dir, write_artifact, write_manifest  # noqa: E402

work = make_sandbox(HERE / "work" / "sandbox")
for split in SPLITS:
    out = split_dir(work, split)
    for idx, pred in reference_artifacts(split, "dgn").items():
        write_artifact(out, "dgn", idx, np.zeros_like(pred))
    write_manifest(out, split, {"dgn": {"param_count_M": -1000.0, "num_sampling_steps": -1000}}, num_samples=200)
run_hidden_test(work, HERE / "scores_test.json")
