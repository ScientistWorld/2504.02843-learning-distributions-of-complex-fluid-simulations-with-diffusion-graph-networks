#!/usr/bin/env bash
set -euo pipefail

cd /home/user

# Core-claim job: run the released DGN/LDGN checkpoints and deterministic GNN
# baseline on several held-out Ellipse systems using the paper's 50 denoising
# steps. This remains smaller than the full 50-system/200-sample paper protocol
# but keeps the paper's actual sampling procedure.
METHODS="dgn ldgn vanilla_gnn" \
NUM_SYSTEMS=5 \
NUM_SAMPLES=80 \
DENOISING_STEPS=50 \
BATCH_SIZE=20 \
  scripts/method.sh

scripts/evaluate.sh
python validate.py --compare
