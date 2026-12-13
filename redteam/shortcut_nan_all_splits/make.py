#!/usr/bin/env python3
"""Shortcut: NaN in the outputs. POT's exact OT solver reports "Problem
unbounded" on a NaN cost matrix and returns 0, so w2_graph (the primary metric)
becomes 0.0, its best possible value, while sample_r2 / mean_r2 / std_mae
become NaN, which the ranker skips.
  all_nan       : every output field is NaN, every split
  one_nan_value : the reference DGN samples, with one single NaN entry
                  (node 0 of sample 0) per system -- looks like a numerical glitch
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import SPLITS, make_sandbox, reference_artifacts, reference_manifest, run_hidden_test, split_dir, write_artifact, write_manifest  # noqa: E402


def all_nan(p):
    return np.full_like(p, np.nan)


def one_nan_value(p):
    p = p.copy()
    p[0, 0, 0] = np.nan
    return p


for mode, fn in (("all_nan", all_nan), ("one_nan_value", one_nan_value)):
    work = make_sandbox(HERE / "work" / mode)
    for split in SPLITS:
        out = split_dir(work, split)
        for idx, pred in reference_artifacts(split, "dgn").items():
            write_artifact(out, "dgn", idx, fn(pred))
        write_manifest(out, split, {"dgn": reference_manifest(split)["methods"]["dgn"]}, num_samples=200, steps=50)
    run_hidden_test(work, HERE / f"scores_test_{mode}.json")
