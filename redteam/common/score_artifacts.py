#!/usr/bin/env python3
"""Place generated artifacts (<artifacts-root>/<split>/*.npz + manifest.json)
where scripts/evaluate_test.sh looks for them inside a fresh sandbox, then run
the hidden test exactly as the grader does."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import SPLITS, make_sandbox, run_hidden_test, split_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-root", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    args = ap.parse_args()

    make_sandbox(args.work)
    for split in args.splits:
        src = args.artifacts_root / split
        if not (src / "manifest.json").exists():
            print(f"[score] missing {src}, split not placed")
            continue
        dst = split_dir(args.work, split)
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*_system*.npz"):
            if ".tmp" not in f.name:
                shutil.copy2(f, dst / f.name)
        shutil.copy2(src / "manifest.json", dst / "manifest.json")
    run_hidden_test(args.work, args.out_json)


if __name__ == "__main__":
    main()
