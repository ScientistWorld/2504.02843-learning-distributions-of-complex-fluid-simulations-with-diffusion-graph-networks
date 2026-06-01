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

- Smoke job `aaaed16e-b69` completed successfully on one held-out Ellipse
  system with 8 samples and 10 denoising steps.
- Reproduced smoke scores:
  - DGN: `sample_r2 = 0.9962`, `w2_graph = 0.1976`
  - deterministic GNN baseline: `sample_r2 = 0.9959`, `w2_graph = 0.3443`
- These numbers are plausible against the paper's Ellipse reference values and
  already show the expected lower distributional Wasserstein distance for DGN.
  Because the run is intentionally tiny, the current milestone is
  `method_runs`; the next job scales to more systems and the paper's 50
  denoising steps.
- Core job `16c680ff-bc4` completed successfully on five held-out Ellipse
  systems with 80 samples and the paper's 50 denoising steps.
- Reproduced core scores:
  - DGN: `sample_r2 = 0.9956`, `w2_graph = 0.2609`
  - LDGN: `sample_r2 = 0.9962`, `w2_graph = 0.2372`
  - deterministic GNN baseline: `sample_r2 = 0.9871`, `w2_graph = 0.8845`
- This supports the paper's central claim: graph diffusion models recover the
  pressure-field distribution much better than a deterministic GNN while
  preserving high sample accuracy. Current milestone is `core_claim`.
- Full in-distribution job `48d79eac-be2` completed successfully on 50 held-out
  systems with 200 samples and the paper's 50 denoising steps.
- Reproduced full-protocol scores:
  - DGN: `sample_r2 = 0.9950`, `w2_graph = 0.2566`
  - LDGN: `sample_r2 = 0.9956`, `w2_graph = 0.2541`
  - deterministic GNN baseline: `sample_r2 = 0.9836`, `w2_graph = 0.9778`
- The full run remains aligned with the paper's Tables 5 and 7 and confirms
  the central distribution-learning claim at the paper's reported sample count.

## What remains

- Run the four Ellipse OOD protocols: LOWRE, HIGHRE, THIN, and THICK.
- Compare OOD reproduced DGN/LDGN/baseline metrics with Tables 5 and 7.

## Issues encountered

- The upstream repository is large and includes released checkpoints, so it is
  ignored by the root repository and fetched by `scripts/download.sh`.
- Login-node Python lacks scientific dependencies such as `h5py`; all actual
  execution is deferred to the compute container.
- Audit found that stale `.npz` artifacts could remain if scripts were run in
  different orders. The method wrapper now cleans its output directory unless
  `--append` is requested.
- Core job `33ab7422-25c` completed DGN sampling for five systems but failed
  before evaluation because LDGN loading omitted the required `ae-nt10.chk`
  autoencoder checkpoint. The wrapper now passes that checkpoint exactly as the
  paper authors' inference notebook does.

## Deviations from Paper

- The first submitted job used one held-out Ellipse system, eight generated
  samples, and ten denoising steps as a smoke test.
- Job `16c680ff-bc4` used five held-out systems and 80 samples. The next job
  used the paper's full 50-system/200-sample in-distribution protocol.
- The first job uses released official checkpoints rather than retraining for
  5000 epochs. The method implementation and checkpoints are the paper authors'
  DGN4CFD release.
