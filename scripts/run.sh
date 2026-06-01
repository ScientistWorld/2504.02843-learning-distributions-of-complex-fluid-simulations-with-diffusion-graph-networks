#!/usr/bin/env bash
set -euo pipefail

cd /home/user

# First submitted job: smoke-test the released DGN checkpoint and the
# deterministic GNN baseline on one Ellipse system. A later job can raise
# NUM_SYSTEMS/NUM_SAMPLES to the paper's 50-system/200-sample protocol.
METHODS="dgn vanilla_gnn" \
NUM_SYSTEMS=1 \
NUM_SAMPLES=8 \
DENOISING_STEPS=10 \
BATCH_SIZE=4 \
  scripts/method.sh

scripts/evaluate.sh
python validate.py --compare
