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
- `scripts/evaluate.sh` works standalone: with no `PREDICTIONS_DIR` it
  rebuilds all available split scores, and with `PREDICTIONS_DIR` it evaluates
  one artifact directory for reusable method comparisons.
- `method/reproduction/run_ellipseflow_pretrained.py` now wraps the released
  EllipseFlow DGN, LDGN, and deterministic GNN checkpoints and writes the same
  method-neutral artifact format for `uvpAroundEllipseInDist`.
- `eval/evaluate_ellipse.py` now reloads trusted EllipseFlow `u`, `v`, `p`
  targets from `data/downloads/uvpAroundEllipseInDist.h5`.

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
- OOD job `d36a3ebb-06c` completed LOWRE, HIGHRE, THIN, and THICK with the
  paper's 50-system/200-sample protocol.
- Reproduced OOD `w2_graph` scores:
  - LOWRE: DGN `0.2030`, LDGN `0.1847`, deterministic GNN `0.7025`
  - HIGHRE: DGN `0.4219`, LDGN `0.4324`, deterministic GNN `1.3119`
  - THIN: DGN `0.1599`, LDGN `0.1115`, deterministic GNN `0.3477`
  - THICK: DGN `0.4954`, LDGN `0.5799`, deterministic GNN `2.1114`
- These shifted-setting results reproduce the paper's core distributional
  advantage beyond the minimum in-distribution setting. Current milestone is
  `core_claim_plus`.
- AOA job `1bb35b8f-c4f` completed the remaining 24-system angle-of-attack
  split with the paper's 200-sample/50-denoising-step protocol.
- Reproduced AOA scores:
  - DGN: `sample_r2 = 0.9669`, `w2_graph = 0.6008`
  - LDGN: `sample_r2 = 0.9662`, `w2_graph = 0.5887`
  - deterministic GNN baseline: `sample_r2 = 0.9586`, `w2_graph = 1.4278`
- The packaged Ellipse gym now covers the in-distribution split plus LOWRE,
  HIGHRE, THIN, THICK, and AOA shifted settings. Current milestone is
  `secondary_claims`.
- Continuation audit restored `secondary_claims`: the method code is the
  paper's graph DDPM/latent graph DDPM implementation, evaluation remains
  artifact-based and method-independent, and `python validate.py --compare`
  passes across all packaged experiments.
- CPU audit job `d7d626d2-921` verified the container dependency constraints:
  Torch `2.4.1+cu121` and `torch_cluster 1.6.3+pt24cu121` are aligned.
  The same job exposed a standalone evaluator coverage regression where the
  in-distribution artifacts were skipped because that run uses the legacy
  `checkpoints/ellipse_pretrained` directory name. The evaluator now maps the
  `indist` split to that directory when needed, and the next CPU job asserts
  that all six packaged experiments are present in `scoring/scores.json`.
- Regression job `4ca73324-124` completed successfully. It reran standalone
  evaluation in the container, restored `ellipse_indist_distribution` alongside
  the five shifted Ellipse experiments in `scoring/scores.json`, passed
  `python validate.py --compare`, and printed the full six-experiment score
  set. Current milestone is restored to `secondary_claims`.
- Follow-up packaging audit found that the primary evaluator trusted labels
  embedded in method artifacts and omitted the `mean_r2`/`std_mae` constraint
  metrics declared in `reference.json`. The evaluator now reloads trusted
  targets from `data/downloads/`, computes the missing distribution-statistics
  metrics, and the next CPU job regenerates `scores.json` inside the container.
- Generated job and trajectory logs, plus root scaffold files, were removed
  from the git index so they remain local ignored artifacts rather than shipped
  benchmark contents.
- Final verification confirmed that the shipped evaluator is method-independent,
  `scores.json` contains all six target experiments and all scored constraint
  metrics, download URLs resolve, and `python validate.py --compare` passes.
- Prepared an EllipseFlow in-distribution expansion. The public
  `uvpAroundEllipseInDist.h5` URL was verified and downloaded locally; the next
  submitted job will generate DGN, LDGN, and Vanilla GNN artifacts for three
  held-out systems with 50 samples and the paper's 50 denoising steps.

## What remains

- Broader paper coverage would require adding the EllipseFlow and Wing tasks,
  which use different state fields, graph sizes, and evaluation metrics.
- The current pending expansion is EllipseFlow in-distribution inference using
  released checkpoints. If it succeeds, the next meaningful additions would be
  EllipseFlow OOD splits, high-frequency energy analysis, or Wing.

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
- Continuation audit found a fresh-container dependency risk where an
  unconstrained install could upgrade Torch away from the PyG CUDA wheel
  version. `environment/setup.sh` now applies explicit Torch/Torchvision/Triton
  constraints during the remaining dependency install.
- Job `d7d626d2-921` passed validation but revealed that standalone multi-split
  evaluation skipped `ellipse_indist_distribution` when out-of-distribution
  split directories were present. `scripts/evaluate.sh` now falls back from
  `checkpoints/ellipse_indist_pretrained` to the existing
  `checkpoints/ellipse_pretrained` in-distribution artifact directory.
- Job `4ca73324-124` verified that the evaluator fallback works and that
  `scores.json` now contains every experiment listed in `scoring/TARGETS.md`.
- Login-node Python lacks NumPy/h5py, so the regenerated `scores.json` must be
  produced by a CPU validation job in the container.
- Final audit found minor method hints in method-agnostic documentation and a
  missing top-level copy of the `mean_r2`/`std_mae` score metrics. The docs were
  neutralized and top-level scores now include those metrics from the
  train/test evaluator outputs.
- EllipseFlow test data is substantially larger than the surface-pressure
  Ellipse files, so only the in-distribution split is being added before the
  next GPU validation job.

## Deviations from Paper

- The first submitted job used one held-out Ellipse system, eight generated
  samples, and ten denoising steps as a smoke test.
- Job `16c680ff-bc4` used five held-out systems and 80 samples. The next job
  used the paper's full 50-system/200-sample in-distribution protocol.
- The first job uses released official checkpoints rather than retraining for
  5000 epochs. The method implementation and checkpoints are the paper authors'
  DGN4CFD release.
- The submitted AOA job uses all 24 public AOA systems because that split is
  smaller than the 50-system non-AOA test splits.
- The pending EllipseFlow job uses three held-out systems and 50 generated
  samples instead of the paper's 50-system/200-sample aggregate to stay within
  the remaining GPU budget while preserving the same inference procedure.
