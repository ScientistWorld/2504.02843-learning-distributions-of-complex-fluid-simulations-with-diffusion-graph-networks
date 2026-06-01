#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Assumes scripts/download.sh has already been run on an internet-connected node.
METHODS="${METHODS:-dgn ldgn vanilla_gnn}" \
NUM_SYSTEMS="${NUM_SYSTEMS:-50}" \
NUM_SAMPLES="${NUM_SAMPLES:-200}" \
DENOISING_STEPS="${DENOISING_STEPS:-50}" \
BATCH_SIZE="${BATCH_SIZE:-25}" \
  scripts/method.sh

scripts/evaluate.sh
