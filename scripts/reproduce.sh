#!/usr/bin/env bash
# Reference run: the paper's DGN and LDGN (released checkpoints) and the vanilla GNN
# baseline on every system of the six Ellipse splits, 200 samples per system,
# 50 evenly spaced denoising steps, seed 0; then the development and hidden-test scores.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

METHODS="${METHODS:-dgn ldgn vanilla_gnn}"
for DATASET_NAME in indist lowre highre thin thick aoa; do
  DATASET="$DATASET_NAME" METHODS="$METHODS" NUM_SYSTEMS=0 NUM_SAMPLES=200 \
  DENOISING_STEPS=50 BATCH_SIZE="${BATCH_SIZE:-200}" SEED="${SEED:-0}" \
    scripts/method.sh
done

scripts/evaluate_train.sh
scripts/evaluate.sh
if [ -d eval/test ]; then
  scripts/evaluate_test.sh
fi
