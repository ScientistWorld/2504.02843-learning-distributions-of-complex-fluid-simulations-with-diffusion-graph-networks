#!/usr/bin/env bash
set -euo pipefail

# Estimated download size for the core Ellipse reproduction:
# - upstream code + released checkpoints: about 1.5 GB
# - pOnEllipse in-distribution test data: about 2 MB
# - pOnEllipse training data: about 222 MB (included for reusable training)
# Total disk use after unpack/clone: about 1.8 GB.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads method

if [ ! -d method/dgn4cfd ]; then
  git clone --depth 1 https://github.com/tum-pbs/dgn4cfd.git method/dgn4cfd
fi

fetch() {
  local url="$1"
  local dst="$2"
  if [ ! -e "$dst" ]; then
    wget -c -O "$dst.tmp" "$url"
    mv "$dst.tmp" "$dst"
  fi
}

fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/pOnEllipseInDist.h5" \
  "data/downloads/pOnEllipseInDist.h5"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/TimeEllipseInDist.npy" \
  "data/downloads/TimeEllipseInDist.npy"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/pOnEllipseTrain.h5" \
  "data/downloads/pOnEllipseTrain.h5"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/TimeEllipseTrain.npy" \
  "data/downloads/TimeEllipseTrain.npy"
