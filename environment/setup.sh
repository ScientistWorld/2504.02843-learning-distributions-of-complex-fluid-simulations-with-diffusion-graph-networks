#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

uv pip install --system \
  torch==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
  torch_geometric==2.6.1 \
  torch_cluster \
  -f https://data.pyg.org/whl/torch-2.4.1+cu121.html

uv pip install --system \
  --constraint environment/constraints.txt \
  numpy scipy h5py tqdm requests matplotlib pot vtk bayesian-torch
