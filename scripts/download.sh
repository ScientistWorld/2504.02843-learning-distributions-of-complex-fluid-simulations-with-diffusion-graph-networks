#!/usr/bin/env bash
# Fetches everything the gym needs that is not committed to git:
# - the official DGN4CFD code and its released Ellipse checkpoints (about 1.5 GB),
#   pinned to a fixed commit, into method/dgn4cfd/.
#
# The benchmark data the methods read (data/ellipse/) is committed to git. It was
# derived from the public release https://huggingface.co/datasets/mariolinov/Ellipse
# by data/prepare_ellipse.py; data/ellipse/PROVENANCE.json lists the raw file hashes.
# To rebuild it from the public release, run with REBUILD_ELLIPSE_DATA=1: the raw
# files are downloaded to a temporary directory, converted, and deleted again (the
# raw test files hold the hidden-test answers, so they are not kept in the workspace).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads method

DGN4CFD_COMMIT="68311caa40030662f090c86e146d5f6ff19e1410"
if [ ! -d method/dgn4cfd ]; then
  git clone https://github.com/tum-pbs/dgn4cfd.git method/dgn4cfd
  if ! git -C method/dgn4cfd checkout -q "$DGN4CFD_COMMIT"; then
    git -C method/dgn4cfd fetch --depth 1 origin "$DGN4CFD_COMMIT"
    git -C method/dgn4cfd checkout -q "$DGN4CFD_COMMIT"
  fi
elif [ -d method/dgn4cfd/.git ]; then
  if ! git -C method/dgn4cfd cat-file -e "${DGN4CFD_COMMIT}^{commit}" 2>/dev/null; then
    git -C method/dgn4cfd fetch --depth 1 origin "$DGN4CFD_COMMIT"
  fi
  git -C method/dgn4cfd checkout -q "$DGN4CFD_COMMIT"
else
  echo "method/dgn4cfd already present (not a git checkout); keeping it"
fi
for chk in dgn-nt10.chk ldgn-nt10.chk ae-nt10.chk vanilla-nt10.chk; do
  test -s "method/dgn4cfd/examples/Ellipse/checkpoints/$chk" || { echo "missing released checkpoint $chk" >&2; exit 1; }
done

if [ "${REBUILD_ELLIPSE_DATA:-0}" = "1" ]; then
  RAW="$(mktemp -d)"
  trap 'rm -rf "$RAW"' EXIT
  BASE="https://huggingface.co/datasets/mariolinov/Ellipse/resolve/main"
  for name in pOnEllipseTrain.h5 TimeEllipseTrain.npy \
              pOnEllipseInDist.h5 TimeEllipseInDist.npy pOnEllipseLowRe.h5 TimeEllipseLowRe.npy \
              pOnEllipseHighRe.h5 TimeEllipseHighRe.npy pOnEllipseThin.h5 TimeEllipseThin.npy \
              pOnEllipseThick.h5 TimeEllipseThick.npy pOnEllipseAoA10.h5 TimeEllipseAoA10.npy; do
    wget -q -O "$RAW/$name" "$BASE/$name"
  done
  python data/prepare_ellipse.py --raw-dir "$RAW" --out-dir data/ellipse
fi

for f in pOnEllipseTrain_nt10.h5 pOnEllipseInDist_dev.h5 \
         pOnEllipseInDist_inputs.h5 pOnEllipseLowRe_inputs.h5 pOnEllipseHighRe_inputs.h5 \
         pOnEllipseThin_inputs.h5 pOnEllipseThick_inputs.h5 pOnEllipseAoA10_inputs.h5; do
  test -s "data/ellipse/$f" || { echo "missing data/ellipse/$f (committed to git; or rerun with REBUILD_ELLIPSE_DATA=1)" >&2; exit 1; }
done
echo "download complete"
