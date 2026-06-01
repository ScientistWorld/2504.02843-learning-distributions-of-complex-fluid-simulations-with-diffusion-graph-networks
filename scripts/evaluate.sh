#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PREDICTIONS_DIR="${PREDICTIONS_DIR:-checkpoints/ellipse_pretrained}"
python eval/evaluate_ellipse.py \
  --predictions-dir "$PREDICTIONS_DIR" \
  --scores scoring/scores.json
