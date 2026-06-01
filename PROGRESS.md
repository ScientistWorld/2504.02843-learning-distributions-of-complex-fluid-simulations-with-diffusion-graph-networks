# Progress

## What works

- The official DGN4CFD repository is present locally under `method/dgn4cfd`
  and `scripts/download.sh` can repopulate it.
- Core in-distribution Ellipse data files needed for the first smoke job are in
  `data/downloads/`.
- `method/reproduction/run_ellipse_pretrained.py` loads the paper's released
  DGN and deterministic GNN checkpoints and writes method-neutral `.npz`
  prediction artifacts.
- `eval/evaluate_ellipse.py` computes sample `R^2` and graph-wise
  Wasserstein-2 from artifacts without importing from `method/`.
- `scoring/reference.json` validates.

## Results achieved

No compute job has completed yet. Current milestone remains `none`.

## What remains

- Run the smoke job to verify container dependencies, checkpoint loading,
  sampling, evaluation, and `scores.json` generation.
- If the smoke job succeeds, increase samples/systems toward the paper protocol
  and include LDGN.
- Compare reproduced DGN and baseline metrics with Tables 5 and 7.

## Issues encountered

- The upstream repository is large and includes released checkpoints, so it is
  ignored by the root repository and fetched by `scripts/download.sh`.
- Login-node Python lacks scientific dependencies such as `h5py`; all actual
  execution is deferred to the compute container.
- Audit found that stale `.npz` artifacts could remain if scripts were run in
  different orders. The method wrapper now cleans its output directory unless
  `--append` is requested.

## Deviations from Paper

- The first submitted job uses one held-out Ellipse system, eight generated
  samples, and ten denoising steps as a smoke test. The paper reports 50
  denoising steps and 200 samples over the full held-out sets.
- The first job uses released official checkpoints rather than retraining for
  5000 epochs. The method implementation and checkpoints are the paper authors'
  DGN4CFD release.
