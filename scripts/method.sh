#!/usr/bin/env bash
# Run the released DGN4CFD Ellipse checkpoints on one benchmark split.
# Writes checkpoints/ellipse_<DATASET>_pretrained/<method>_system<idx>.npz for every
# system of data/ellipse/<split>_inputs.h5 (NUM_SYSTEMS=0 means all of them).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

METHODS="${METHODS:-dgn}"
DATASET="${DATASET:-indist}"
NUM_SYSTEMS="${NUM_SYSTEMS:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-200}"
DENOISING_STEPS="${DENOISING_STEPS:-50}"
BATCH_SIZE="${BATCH_SIZE:-200}"
SEED="${SEED:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/ellipse_${DATASET}_pretrained}"

python method/reproduction/run_ellipse_pretrained.py \
  --dataset "$DATASET" \
  --methods $METHODS \
  --num-systems "$NUM_SYSTEMS" \
  --num-samples "$NUM_SAMPLES" \
  --denoising-steps "$DENOISING_STEPS" \
  --batch-size "$BATCH_SIZE" \
  --seed "$SEED" \
  --output-dir "$OUTPUT_DIR"
