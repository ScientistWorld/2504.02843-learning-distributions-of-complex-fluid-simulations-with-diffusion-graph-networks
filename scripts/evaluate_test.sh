#!/usr/bin/env bash
# Hidden test: scores every method found under checkpoints/ellipse_<split>_pretrained/
# against the held-out trajectories in eval/test/targets/. Takes no arguments.
# Any earlier scoring/scores_test.json is deleted first, so the file on disk is
# always the one this run wrote (or absent if this run crashed).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

rm -f scoring/scores_test.json scoring/scores_test.json.tmp
python eval/test/evaluate_ellipse.py --root . --scores scoring/scores_test.json
