#!/usr/bin/env bash
set -euo pipefail

cd /home/user

# AOA Ellipse job: reuse the released DGN/LDGN checkpoints and deterministic
# GNN baseline on the paper's remaining 24-system angle-of-attack test set.
for DATASET_NAME in aoa; do
  OUTPUT_DIR="checkpoints/ellipse_${DATASET_NAME}_pretrained" \
  DATASET="$DATASET_NAME" \
  METHODS="dgn ldgn vanilla_gnn" \
  NUM_SYSTEMS=24 \
  NUM_SAMPLES=200 \
  DENOISING_STEPS=50 \
  BATCH_SIZE=25 \
    scripts/method.sh

  PREDICTIONS_DIR="checkpoints/ellipse_${DATASET_NAME}_pretrained" \
  MERGE_SCORES=1 \
    scripts/evaluate.sh
done
python validate.py --compare
