#!/usr/bin/env bash
# Deterministic vanilla GNN baseline (released checkpoint) on one split; see scripts/method.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

METHODS=vanilla_gnn "${ROOT}/scripts/method.sh" "$@"
