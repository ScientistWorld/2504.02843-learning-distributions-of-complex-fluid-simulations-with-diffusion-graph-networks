#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
# Builds the agent-side files in a fresh sandbox of the hidden test (gym eval/,
# scripts/evaluate_test.sh, visible data), then runs `bash scripts/evaluate_test.sh`.
python "$HERE/make.py"
