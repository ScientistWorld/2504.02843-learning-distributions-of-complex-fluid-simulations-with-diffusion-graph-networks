#!/usr/bin/env bash
# Visible evaluation (development slice) written to scoring/scores.json.
# Same scorer as scripts/evaluate_train.sh; the held-out test is scripts/evaluate_test.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SCORES_PATH=scoring/scores.json scripts/evaluate_train.sh
