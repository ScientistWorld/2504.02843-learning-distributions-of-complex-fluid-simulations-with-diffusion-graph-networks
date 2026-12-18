#!/usr/bin/env bash
# Development slice: scores every method found under checkpoints/ellipse_<split>_pretrained/
# on the visible in-distribution development systems (data/ellipse/pOnEllipseInDist_dev.h5).
# Takes no arguments; writes scoring/scores_train.json (SCORES_PATH overrides the path).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SCORES_PATH="${SCORES_PATH:-scoring/scores_train.json}"
rm -f "$SCORES_PATH" "$SCORES_PATH.tmp"
python eval/train/evaluate_ellipse.py --root . --scores "$SCORES_PATH"
