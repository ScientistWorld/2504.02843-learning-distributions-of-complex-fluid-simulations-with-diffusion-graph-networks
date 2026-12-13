#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
# Reference outputs on disk (checkpoints/ from scripts/reproduce.sh) through the hidden test.
python "$HERE/make.py"
