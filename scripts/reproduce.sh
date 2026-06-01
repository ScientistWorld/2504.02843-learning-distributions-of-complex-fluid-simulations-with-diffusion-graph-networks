#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Assumes scripts/download.sh has already been run on an internet-connected node.
METHODS="${METHODS:-dgn ldgn vanilla_gnn}"
NUM_SYSTEMS="${NUM_SYSTEMS:-50}"
AOA_NUM_SYSTEMS="${AOA_NUM_SYSTEMS:-24}"
NUM_SAMPLES="${NUM_SAMPLES:-200}"
DENOISING_STEPS="${DENOISING_STEPS:-50}"
BATCH_SIZE="${BATCH_SIZE:-25}"

for DATASET_NAME in indist lowre highre thin thick aoa; do
  RUN_NUM_SYSTEMS="$NUM_SYSTEMS"
  if [ "$DATASET_NAME" = "aoa" ]; then
    RUN_NUM_SYSTEMS="$AOA_NUM_SYSTEMS"
  fi

  OUTPUT_DIR="checkpoints/ellipse_${DATASET_NAME}_pretrained" \
  DATASET="$DATASET_NAME" \
  METHODS="$METHODS" \
  NUM_SYSTEMS="$RUN_NUM_SYSTEMS" \
  NUM_SAMPLES="$NUM_SAMPLES" \
  DENOISING_STEPS="$DENOISING_STEPS" \
  BATCH_SIZE="$BATCH_SIZE" \
    scripts/method.sh

  MERGE=1
  if [ "$DATASET_NAME" = "indist" ]; then
    MERGE=0
  fi
  PREDICTIONS_DIR="checkpoints/ellipse_${DATASET_NAME}_pretrained" \
  MERGE_SCORES="$MERGE" \
    scripts/evaluate.sh
done

if [ "${INCLUDE_ELLIPSEFLOW:-0}" = "1" ]; then
  OUTPUT_DIR="checkpoints/ellipseflow_indist_pretrained" \
  METHODS="$METHODS" \
  NUM_SYSTEMS="${ELLIPSEFLOW_NUM_SYSTEMS:-3}" \
  NUM_SAMPLES="${ELLIPSEFLOW_NUM_SAMPLES:-50}" \
  DENOISING_STEPS="$DENOISING_STEPS" \
  BATCH_SIZE="${ELLIPSEFLOW_BATCH_SIZE:-10}" \
    scripts/method_ellipseflow.sh

  PREDICTIONS_DIR="checkpoints/ellipseflow_indist_pretrained" \
  MERGE_SCORES=1 \
    scripts/evaluate.sh
fi

python validate.py --compare
