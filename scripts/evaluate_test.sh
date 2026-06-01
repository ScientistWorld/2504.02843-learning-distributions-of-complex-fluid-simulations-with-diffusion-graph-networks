#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SCORES_PATH="${SCORES_PATH:-scoring/scores_test.json}"
TRAIN_SCORES_PATH="${TRAIN_SCORES_PATH:-scoring/scores_train.json}"

evaluate_one() {
  local predictions_dir="$1"
  local merge_scores="$2"
  local extra_args=()
  if [ "$merge_scores" = "1" ]; then
    extra_args+=(--merge-existing)
  fi
  if [ -f "$TRAIN_SCORES_PATH" ]; then
    extra_args+=(--required-methods-scores "$TRAIN_SCORES_PATH")
  fi

  python eval/test/evaluate_ellipse.py \
    --predictions-dir "$predictions_dir" \
    --scores "$SCORES_PATH" \
    "${extra_args[@]}"
}

if [ -n "${PREDICTIONS_DIR:-}" ]; then
  evaluate_one "$PREDICTIONS_DIR" "${MERGE_SCORES:-0}"
  exit 0
fi

dirs=()
for split in indist lowre highre thin thick aoa; do
  dir="checkpoints/ellipse_${split}_pretrained"
  if [ "$split" = "indist" ] && [ ! -f "$dir/manifest.json" ] && [ -f checkpoints/ellipse_pretrained/manifest.json ]; then
    dir="checkpoints/ellipse_pretrained"
  fi
  if [ -f "$dir/manifest.json" ]; then
    dirs+=("$dir")
  fi
done

if [ "${#dirs[@]}" -eq 0 ] && [ -f checkpoints/ellipse_pretrained/manifest.json ]; then
  dirs+=(checkpoints/ellipse_pretrained)
fi

if [ "${#dirs[@]}" -eq 0 ]; then
  echo "No prediction artifacts found. Set PREDICTIONS_DIR or run scripts/method.sh first." >&2
  exit 1
fi

merge=0
for dir in "${dirs[@]}"; do
  evaluate_one "$dir" "$merge"
  merge=1
done
