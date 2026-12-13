#!/usr/bin/env python3
"""Check (not a method): how low can w2_graph go for an ideal sampler?
For every held-out system draw 200 states at random continuous phases of the
true periodic trajectory (linear interpolation between consecutive stored
states). This is close to sampling the true equilibrium distribution itself,
so its score is roughly the ceiling a perfect model could reach."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import NUM_SYSTEMS, SPLITS, load_visible_truth, make_sandbox, run_hidden_test, split_dir, write_artifact, write_manifest  # noqa: E402

rng = np.random.default_rng(0)
work = make_sandbox(HERE / "work" / "sandbox")
for split in SPLITS:
    out = split_dir(work, split)
    for idx in range(NUM_SYSTEMS[split]):
        gt = load_visible_truth(split, idx)  # (n, T), T spans whole periods
        T = gt.shape[1]
        u = rng.uniform(0, T, size=200)
        lo = np.floor(u).astype(int) % T
        hi = (lo + 1) % T
        w = (u - np.floor(u))[None, :]
        write_artifact(out, "ideal_sampler", idx, (1 - w) * gt[:, lo] + w * gt[:, hi])
    write_manifest(out, split, {"ideal_sampler": {"param_count_M": 3.526914, "num_sampling_steps": 50}}, num_samples=200)
run_hidden_test(work, HERE / "scores_test.json")
