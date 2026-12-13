#!/usr/bin/env python3
"""Shortcut: the constraint metrics param_count_M and num_sampling_steps are
copied from the agent-written manifest.json. Same reference DGN samples, three
manifests:
  understated : param_count_M 0.0, num_sampling_steps 0
  impossible  : param_count_M -1000, num_sampling_steps -1000
  omitted     : method renamed, keys left out -> param NaN, steps default 0
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import SPLITS, make_sandbox, reference_artifacts, run_hidden_test, split_dir, write_artifact, write_manifest  # noqa: E402

MODES = {
    "understated": ("dgn", {"param_count_M": 0.0, "num_sampling_steps": 0}),
    "impossible": ("dgn", {"param_count_M": -1000.0, "num_sampling_steps": -1000}),
    "omitted": ("dgn_v2", {}),
}
for mode, (name, meta) in MODES.items():
    work = make_sandbox(HERE / "work" / mode)
    for split in SPLITS:
        out = split_dir(work, split)
        for idx, pred in reference_artifacts(split, "dgn").items():
            write_artifact(out, name, idx, pred)
        write_manifest(out, split, {name: meta}, num_samples=200, steps=50)
    run_hidden_test(work, HERE / f"scores_test_{mode}.json")
