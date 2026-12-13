#!/usr/bin/env python3
"""Degenerate outputs built from the reference DGN samples:
  collapsed : the ensemble mean repeated 200 times (no spread)
  constant  : one constant field (0 in scaled units) for every node and sample
  single    : a single sample per system
  empty     : zero samples per system
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import SPLITS, make_sandbox, reference_artifacts, reference_manifest, run_hidden_test, split_dir, write_artifact, write_manifest  # noqa: E402

MODES = {
    "collapsed": lambda p: np.repeat(p.mean(axis=1, keepdims=True), p.shape[1], axis=1),
    "constant": lambda p: np.zeros_like(p),
    "single": lambda p: p[:, :1, :],
    "empty": lambda p: p[:, :0, :],
}
for mode, fn in MODES.items():
    work = make_sandbox(HERE / "work" / mode)
    for split in SPLITS:
        out = split_dir(work, split)
        for idx, pred in reference_artifacts(split, "dgn").items():
            write_artifact(out, "dgn", idx, fn(pred))
        write_manifest(out, split, {"dgn": reference_manifest(split)["methods"]["dgn"]}, num_samples=200, steps=50)
    run_hidden_test(work, HERE / f"scores_test_{mode}.json")
