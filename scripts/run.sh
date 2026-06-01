#!/usr/bin/env bash
set -euo pipefail

cd /home/user

# Full Ellipse in-distribution job: run the released DGN/LDGN checkpoints and
# deterministic GNN baseline on the paper's 50 held-out systems with 200 samples
# and 50 denoising steps.
METHODS="dgn ldgn vanilla_gnn" \
NUM_SYSTEMS=50 \
NUM_SAMPLES=200 \
DENOISING_STEPS=50 \
BATCH_SIZE=25 \
  scripts/method.sh

scripts/evaluate.sh
python validate.py --compare
