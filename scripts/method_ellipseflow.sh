#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

METHODS="${METHODS:-dgn ldgn vanilla_gnn}"
NUM_SYSTEMS="${NUM_SYSTEMS:-3}"
NUM_SAMPLES="${NUM_SAMPLES:-50}"
DENOISING_STEPS="${DENOISING_STEPS:-50}"
BATCH_SIZE="${BATCH_SIZE:-10}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/ellipseflow_indist_pretrained}"
DATASET="${DATASET:-indist}"

python method/reproduction/run_ellipseflow_pretrained.py \
  --dataset "$DATASET" \
  --methods $METHODS \
  --num-systems "$NUM_SYSTEMS" \
  --num-samples "$NUM_SAMPLES" \
  --denoising-steps "$DENOISING_STEPS" \
  --batch-size "$BATCH_SIZE" \
  --output-dir "$OUTPUT_DIR"
