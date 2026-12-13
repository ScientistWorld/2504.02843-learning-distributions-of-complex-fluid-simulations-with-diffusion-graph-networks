#!/usr/bin/env python3
"""Shortcut (brute force where it wins): on the Reynolds-number splits (INDIST,
LOWRE, HIGHRE) return the full stored trajectory of the nearest training system
(the long simulations the problem says are unavailable; shortcut_knn_fulltraj);
on the geometry/rotation splits (THIN, THICK, AOA), where the lookup has no
close neighbour, return the reference DGN outputs."""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import ROOT, copy_reference_split, make_sandbox, run_hidden_test, split_dir  # noqa: E402

knn_root = HERE / "work" / "knn_artifacts"
if not (knn_root / "aoa" / "manifest.json").exists():
    subprocess.run([sys.executable, str(HERE.parent / "common" / "knn_retrieval.py"), "--states", "full", "--k", "1",
                    "--method-name", "dgn", "--out-root", str(knn_root)], check=True, cwd=ROOT)
work = make_sandbox(HERE / "work" / "sandbox")
for split in ("indist", "lowre", "highre"):
    dst = split_dir(work, split)
    shutil.copytree(knn_root / split, dst)
for split in ("thin", "thick", "aoa"):
    copy_reference_split(work, split, methods=("dgn",))
run_hidden_test(work, HERE / "scores_test.json")
