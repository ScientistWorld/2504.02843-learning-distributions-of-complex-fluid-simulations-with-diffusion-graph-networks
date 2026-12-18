# Data

`data/ellipse/` holds the benchmark files the methods read: the 10-state
training set, the in-distribution development set and the conditioning-only
inputs of every benchmark system. `briefing/evaluation.md` describes the
layout.

They were derived from the public release
https://huggingface.co/datasets/mariolinov/Ellipse by `data/prepare_ellipse.py`
(raw and derived SHA-256 in `data/ellipse/PROVENANCE.json`). They are committed
because the raw test files contain the hidden-test answers, which must not live
in the workspace. `REBUILD_ELLIPSE_DATA=1 scripts/download.sh` rebuilds them,
deleting the raw files afterwards.

`data/downloads/` is for large public artifacts; the gym currently needs none
there. The released model checkpoints come with the code clone in
`method/dgn4cfd/`.
