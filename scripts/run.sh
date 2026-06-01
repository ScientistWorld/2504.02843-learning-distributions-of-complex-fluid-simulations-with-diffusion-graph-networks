#!/usr/bin/env bash
set -euo pipefail

cd /home/user

# Final verification entrypoint used by the scheduler: regenerate the packaged
# Ellipse reproduction and score all experiments through the reusable evaluator.
scripts/reproduce.sh
