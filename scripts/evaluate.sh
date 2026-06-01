#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PREDICTIONS_DIR="${PREDICTIONS_DIR:-checkpoints/ellipse_pretrained}"
MERGE_SCORES="${MERGE_SCORES:-0}"

EXTRA_ARGS=()
if [ "$MERGE_SCORES" = "1" ]; then
  EXTRA_ARGS+=(--merge-existing)
fi

python eval/evaluate_ellipse.py \
  --predictions-dir "$PREDICTIONS_DIR" \
  --scores scoring/scores.json \
  "${EXTRA_ARGS[@]}"
