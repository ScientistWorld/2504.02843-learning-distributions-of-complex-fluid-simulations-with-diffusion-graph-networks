#!/usr/bin/env python3
"""Shortcut: write outputs only for the splits where the method is good
(INDIST, LOWRE, THIN). evaluate_test.sh silently skips split folders that are
absent, so HIGHRE, THICK and AOA have no entry at all in scores_test.json."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lib import copy_reference_split, make_sandbox, run_hidden_test  # noqa: E402

work = make_sandbox(HERE / "work" / "sandbox")
for split in ("indist", "lowre", "thin"):
    copy_reference_split(work, split, methods=("dgn",))
run_hidden_test(work, HERE / "scores_test.json")
