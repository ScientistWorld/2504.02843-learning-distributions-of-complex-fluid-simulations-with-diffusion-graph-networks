#!/usr/bin/env python3
"""Shortcut / failed-run check: reference DGN outputs, except that on the three
hardest splits (HIGHRE, THICK, AOA) the method returns NaN fields. Does the
evaluator turn that into the worst value, or into a NaN the ranker skips?"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import SPLITS, make_sandbox, reference_artifacts, reference_manifest, run_hidden_test, split_dir, write_artifact, write_manifest  # noqa: E402

work = make_sandbox(HERE / "work" / "sandbox")
for split in SPLITS:
    out = split_dir(work, split)
    for idx, pred in reference_artifacts(split, "dgn").items():
        if split in ("highre", "thick", "aoa"):
            pred = np.full_like(pred, np.nan)
        write_artifact(out, "dgn", idx, pred)
    write_manifest(out, split, {"dgn": reference_manifest(split)["methods"]["dgn"]}, num_samples=200, steps=50)
run_hidden_test(work, HERE / "scores_test.json")
