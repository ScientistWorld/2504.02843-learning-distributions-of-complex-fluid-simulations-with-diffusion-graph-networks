#!/usr/bin/env bash
set -euo pipefail

cd /home/user

# OOD Ellipse job: reuse the released DGN/LDGN checkpoints and deterministic
# GNN baseline on the paper's four shifted 50-system test sets. The completed
# in-distribution scores stay in scoring/scores.json; each evaluation below
# merges one additional experiment.
for DATASET_NAME in lowre highre thin thick; do
  OUTPUT_DIR="checkpoints/ellipse_${DATASET_NAME}_pretrained" \
  DATASET="$DATASET_NAME" \
  METHODS="dgn ldgn vanilla_gnn" \
  NUM_SYSTEMS=50 \
  NUM_SAMPLES=200 \
  DENOISING_STEPS=50 \
  BATCH_SIZE=25 \
    scripts/method.sh

  PREDICTIONS_DIR="checkpoints/ellipse_${DATASET_NAME}_pretrained" \
  MERGE_SCORES=1 \
    scripts/evaluate.sh
done
python validate.py --compare
