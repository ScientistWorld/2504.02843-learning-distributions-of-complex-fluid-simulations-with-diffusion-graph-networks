#!/usr/bin/env bash
# TEMPORARY (red-team iteration): runs every redteam/<name>/run.sh, each of which
# ends with the gym's hidden test in a sandbox. Restored with git at the end.
set -uo pipefail
cd /home/user
nvidia-smi -L || true
bash redteam/run_all.sh "$@"
