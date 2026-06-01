#!/usr/bin/env bash
set -euo pipefail

# Estimated download size for the core Ellipse reproduction:
# - upstream code + released checkpoints: about 1.5 GB
# - pOnEllipse in-distribution test data: about 2 MB
# - four pOnEllipse OOD test datasets: about 9 MB total
# - pOnEllipse AOA test dataset: about 1 MB
# - pOnEllipse training data: about 222 MB (included for reusable training)
# - uvpAroundEllipse in-distribution test data: about 254 MB
# Total disk use after unpack/clone: about 2.1 GB.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads method

DGN4CFD_COMMIT="68311caa40030662f090c86e146d5f6ff19e1410"
if [ ! -d method/dgn4cfd ]; then
  git clone --depth 1 https://github.com/tum-pbs/dgn4cfd.git method/dgn4cfd
fi
git -C method/dgn4cfd remote set-url origin https://github.com/tum-pbs/dgn4cfd.git
git -C method/dgn4cfd fetch --depth 1 origin "$DGN4CFD_COMMIT"
git -C method/dgn4cfd checkout "$DGN4CFD_COMMIT"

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
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/pOnEllipseLowRe.h5" \
  "data/downloads/pOnEllipseLowRe.h5"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/TimeEllipseLowRe.npy" \
  "data/downloads/TimeEllipseLowRe.npy"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/pOnEllipseHighRe.h5" \
  "data/downloads/pOnEllipseHighRe.h5"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/TimeEllipseHighRe.npy" \
  "data/downloads/TimeEllipseHighRe.npy"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/pOnEllipseThin.h5" \
  "data/downloads/pOnEllipseThin.h5"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/TimeEllipseThin.npy" \
  "data/downloads/TimeEllipseThin.npy"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/pOnEllipseThick.h5" \
  "data/downloads/pOnEllipseThick.h5"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/TimeEllipseThick.npy" \
  "data/downloads/TimeEllipseThick.npy"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/pOnEllipseAoA10.h5" \
  "data/downloads/pOnEllipseAoA10.h5"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/TimeEllipseAoA10.npy" \
  "data/downloads/TimeEllipseAoA10.npy"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/pOnEllipseTrain.h5" \
  "data/downloads/pOnEllipseTrain.h5"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/TimeEllipseTrain.npy" \
  "data/downloads/TimeEllipseTrain.npy"
fetch "https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main/uvpAroundEllipseInDist.h5" \
  "data/downloads/uvpAroundEllipseInDist.h5"
