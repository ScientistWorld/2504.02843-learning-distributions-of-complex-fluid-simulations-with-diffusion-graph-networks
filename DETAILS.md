# Overview

The paper proposes Diffusion Graph Networks: graph-based diffusion models
(DGN, and LDGN, a latent-space variant) that learn the distribution of fluid
simulation states on irregular meshes from short trajectories. The core claim
is that these models recover full equilibrium distributions better than
deterministic or simple probabilistic GNN baselines, even when each training
trajectory is far too short to show its own distribution.

The gym targets the paper's Ellipse surface-pressure benchmark. It uses the
official implementation and released checkpoints, and the public Hugging Face
data reduced to the paper's protocol: training simulations carry 10 states,
and test simulations carry their conditioning inputs only. A hidden test scores
the in-distribution split plus the LOWRE, HIGHRE, THIN, THICK and AOA shifted
splits.

---

# Problem

Learn the distribution of equilibrium states of an unsteady flow on an
irregular mesh graph, when only a short stretch of each training simulation is
available.

The benchmark is `pOnEllipse`: the surface pressure on a 2D ellipse in laminar
vortex-shedding flow. Each simulation is a graph whose nodes are the points of
the ellipse's surface mesh (about 70 nodes). A simulation is set by its
Reynolds number (Re), the ellipse's thickness, the channel height and, in one
test split, a 10-degree angle of attack. After an initial transient, the
pressure field cycles through a periodic set of states. The task is: given only
the mesh geometry and these parameters of an unseen simulation, generate
pressure fields whose distribution matches that simulation's full equilibrium
distribution (about three shedding periods, 60-98 states).

What is available:

- **Training data:** 5701 simulations (Re 500-1000, thickness 0.5-0.8), each
  with only its first 10 consecutive equilibrium states. That is roughly a
  quarter of one shedding period, so no training simulation shows its own full
  distribution.
- **Development data:** 25 in-distribution simulations with their full
  trajectories. Use them to measure progress, not to train on.
- **Test inputs:** the conditioning node table, with no pressure state, for
  every test simulation. The test simulations are 25 in-distribution
  simulations plus five shifted settings: lower Re (400-500), higher Re
  (1000-1100), thinner ellipses (0.45-0.5), thicker ellipses (0.8-0.9) and a
  10-degree angle of attack.

The problem definition is method-agnostic. A solution may use any model family
that reads these files and writes prediction files in the format described in
`briefing/evaluation.md`.

---

# Method

The reproduced method is the paper's Diffusion Graph Network (DGN). It uses a
DDPM-style reverse diffusion process on graph node fields. The denoising model
is a multi-scale, U-Net-like graph neural network that conditions on mesh
geometry and flow parameters. For each reverse step it predicts both the noise
and the learned variance interpolation used by the improved DDPM objective. The
paper's latent variant (LDGN) runs the same diffusion in the latent space of a
graph variational autoencoder and is scored alongside it.

For the Ellipse benchmark the graph node target is pressure. Node conditioning
holds the Reynolds number and the distances to the upper and lower walls. Edge
conditioning holds scaled relative positions plus the free-stream projection.
The released Ellipse checkpoints were trained on 10 observed states per
simulation with 1000 diffusion steps. Evaluation uses 50 evenly spaced
denoising steps and 200 samples per system.

This workspace wraps the official `tum-pbs/dgn4cfd` implementation and its
released checkpoints (`method/reproduction/run_ellipse_pretrained.py`,
`scripts/reproduce.sh`). The wrapper reads only the conditioning inputs in
`data/ellipse/*_inputs.h5`. It writes predictions in the method-neutral format
of `briefing/evaluation.md`, so `eval/` never imports from `method/`.

---

# Evaluation

## Data (`data/ellipse/`)

Every file stores a `data` array of shape `(systems, max_nodes, columns)`.
Rows past a system's node count are NaN padding (`num_nodes` gives the count).
Columns 0-3 are x, y, Re and the channel height; columns 4 and up are pressure
states. This is the layout read by `dgn4cfd.datasets.pOnEllipse`.

| file | systems | pressure columns |
|---|---|---|
| `pOnEllipseTrain_nt10.h5` | 5701 training simulations | first 10 states |
| `pOnEllipseInDist_dev.h5` | 25 development simulations (even indices of the in-distribution split; `system_index`) | full trajectory (`num_states`, 60-98) |
| `pOnEllipse{InDist,LowRe,HighRe,Thin,Thick,AoA10}_inputs.h5` | every system of each split | one zero placeholder column, no information |

Pressure is scored in scaled units:
`p_scaled = 2 * (p + 1.05) / (0.84 + 1.05) - 1`.

## Prediction files

For each split `<split>` in `indist`, `lowre`, `highre`, `thin`, `thick` and
`aoa`, write one file per system:

```
checkpoints/ellipse_<split>_pretrained/<method>_system<idx>.npz
```

`<idx>` is the system's row in the split's `_inputs.h5` file, written as three
digits. The file holds an array `prediction` of shape `(nodes, 200)` or
`(nodes, 200, 1)`: 200 generated pressure fields in scaled units, with the nodes
in the order of the input file. The directory fixes the split. Manifests and
other fields in the file are not read.

Systems that are scored:

- **Development (`scripts/evaluate_train.sh`):** the even-index systems of
  `indist`.
- **Hidden test (`scripts/evaluate_test.sh`):** the odd-index systems of
  `indist` and every system of `lowre`, `highre`, `thin`, `thick` and `aoa`
  (50 each; 24 for `aoa`). The test answers are not in the workspace.

A method is scored only if, for every scored system of every split, there is
exactly one file for it, holding exactly 200 finite samples with
|value| <= 100. A method that breaks this anywhere, or that is listed in a
`manifest.json` without its files, counts as failed. A failed method gets the
worst value of every metric in every experiment: `sample_r2 = 0`,
`w2_graph = 3`, `mean_r2 = 0`, `std_mae = 1`. Valid scores are clipped to the
same ranges.

## Metrics

All metrics are computed per system on scaled pressure, then averaged over the
systems of a split.

- `w2_graph` (primary, lower is better): Wasserstein-2 distance between the
  200 generated fields and the simulation's equilibrium states, each field
  treated as one point in R^nodes, with uniform weights (exact optimal
  transport).
- `sample_r2` (higher is better): for each generated field, the best
  coefficient of determination against any true state, averaged over the
  samples. It measures whether individual samples are realistic states.
- `mean_r2` (higher is better): coefficient of determination between the
  generated ensemble mean and the true time-mean field.
- `std_mae` (lower is better): mean absolute error between the generated and
  the true per-node standard deviation.

Every number is recomputed from the prediction files. Nothing a method reports
about itself is read.

## Scripts

- `scripts/evaluate_train.sh` writes `scoring/scores_train.json`, the
  development score of every method on disk.
- `scripts/evaluate.sh` runs the same scorer and writes `scoring/scores.json`.
- `scripts/evaluate_test.sh` writes `scoring/scores_test.json`, the hidden
  test. Its answers are held by the grader. Any earlier file of that name is
  deleted first.

All three take no arguments and score every method found on disk.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 24m | **GPU**: 0.5h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 05:02] - none
- Read the paper and identified the core Ellipse pressure-distribution benchmark.
- Located the official `tum-pbs/dgn4cfd` code release, released checkpoints, and Hugging Face Ellipse data.
- Integrated a first method/evaluation pipeline for a smoke job, but no compute job has completed yet.

### [2026-06-01 05:04] - none
- Audited `method/` and confirmed the wrapper runs the paper authors' DGN/LDGN code rather than a surrogate.
- Audited `eval/` and confirmed it reads saved prediction artifacts without importing from `method/`.
- Fixed output cleanup so stale artifacts cannot leak into later scores.

### [2026-06-01 05:14] - method_runs
- Smoke job `aaaed16e-b69` completed with exit code 0.
- DGN and deterministic GNN artifacts were generated and scored by `scripts/evaluate.sh`.
- Validation with `python validate.py --compare` passed.

### [2026-06-01 05:17] - method_runs
- Core job `33ab7422-25c` failed while loading LDGN because the wrapper did not pass `ae-nt10.chk`.
- Fixed LDGN checkpoint loading to match the official inference notebook.

### [2026-06-01 05:20] - core_claim
- Job `16c680ff-bc4` completed on five held-out Ellipse systems with 80 samples and 50 denoising steps.
- DGN reproduced the paper's core distributional effect: `w2_graph = 0.2609` vs deterministic GNN `0.8845`.
- LDGN also reproduced the reported improvement: `w2_graph = 0.2372`, close to the paper reference `0.23`.

### [2026-06-01 05:31] - core_claim
- Job `48d79eac-be2` completed the full Ellipse in-distribution protocol on 50 systems with 200 samples and 50 denoising steps.
- Reproduced DGN `w2_graph = 0.2566` and LDGN `w2_graph = 0.2541`, both far below deterministic GNN `w2_graph = 0.9778`.
- Updated the next job to run the four Ellipse OOD settings from the paper.

### [2026-06-01 05:48] - core_claim_plus
- Job `d36a3ebb-06c` completed LOWRE, HIGHRE, THIN, and THICK Ellipse OOD protocols.
- DGN and LDGN stayed close to the paper's reported Tables 5 and 7 values on every completed OOD split.
- The next submitted job adds the remaining 10-degree angle-of-attack Ellipse test split.

### [2026-06-01 06:05] - secondary_claims
- Job `1bb35b8f-c4f` completed the 24-system 10-degree angle-of-attack Ellipse split.
- AOA `w2_graph` reproduced the paper trend: DGN `0.6008`, LDGN `0.5887`, deterministic GNN `1.4278`.
- All six packaged Ellipse Table 5/7 splits now score DGN, LDGN, and deterministic GNN with benefit and constraint metrics.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 20m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 06:35] - secondary_claims
- Audited the inherited reproduction after the milestone reset.
- Confirmed the implementation wraps the paper authors' DGN4CFD graph diffusion and latent graph diffusion checkpoints rather than using a surrogate.
- Confirmed `eval/` reads saved prediction artifacts without importing from `method/`.
- Verified `python validate.py --compare` passes and compares six Ellipse experiments against the paper references: in-distribution, LOWRE, HIGHRE, THIN, THICK, and AOA.
- Restored the milestone to `secondary_claims`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 08:00] - secondary_claims
- CPU evaluator regression job `4ca73324-124` completed successfully.
- Confirmed `scripts/evaluate.sh` now rebuilds `scoring/scores.json` with all
  six packaged Ellipse experiments: in-distribution, LOWRE, HIGHRE, THIN,
  THICK, and AOA.
- `python validate.py --compare` passed with method-independent evaluation,
  artifact reads, no `shared/` references, and reproduced Wasserstein/R2 values
  aligned with the paper's Ellipse tables.

### [2026-06-01 07:45] - core_claim_plus
- Reviewed CPU audit job `d7d626d2-921`: dependency constraints worked and
  `validate.py --compare` passed, but the standalone evaluator regenerated
  `scores.json` without the in-distribution experiment.
- Fixed `scripts/evaluate.sh` to evaluate the legacy
  `checkpoints/ellipse_pretrained` directory as the `indist` split and added a
  job-time assertion that all six packaged Ellipse experiments are scored.
- Temporarily downgraded the current milestone while the fixed evaluator is
  being revalidated; restoring `secondary_claims` requires the next job to
  produce a complete six-experiment `scores.json`.

### [2026-06-01 07:15] - secondary_claims
- Audited the reset workspace for method fidelity, evaluation independence, scoring coverage, and deliverable completeness.
- Confirmed the implementation uses the paper's DGN/LDGN DDPM and latent graph diffusion computation through the official DGN4CFD code, not a surrogate.
- Fixed packaging risks in the standalone evaluator and Python dependency constraints, then revalidated all six packaged Ellipse experiments.

### [2026-06-01 06:30] - secondary_claims
- Implemented the paper's DGN and LDGN sampling pipeline by wrapping the official DGN4CFD code and released Ellipse checkpoints.
- Reproduced the Ellipse in-distribution setting plus LOWRE, HIGHRE, THIN, THICK, and AOA distribution-shift settings with 200 generated samples per system and 50 denoising steps.
- Validated the artifact-based evaluation pipeline; DGN/LDGN match the paper's Wasserstein-distance results closely and outperform the deterministic GNN baseline across the packaged settings.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 08:00] - secondary_claims
- CPU evaluator regression job `4ca73324-124` completed successfully.
- Confirmed `scripts/evaluate.sh` now rebuilds `scoring/scores.json` with all
  six packaged Ellipse experiments: in-distribution, LOWRE, HIGHRE, THIN,
  THICK, and AOA.
- `python validate.py --compare` passed with method-independent evaluation,
  artifact reads, no `shared/` references, and reproduced Wasserstein/R2 values
  aligned with the paper's Ellipse tables.

### [2026-06-01 07:45] - core_claim_plus
- Reviewed CPU audit job `d7d626d2-921`: dependency constraints worked and
  `validate.py --compare` passed, but the standalone evaluator regenerated
  `scores.json` without the in-distribution experiment.
- Fixed `scripts/evaluate.sh` to evaluate the legacy
  `checkpoints/ellipse_pretrained` directory as the `indist` split and added a
  job-time assertion that all six packaged Ellipse experiments are scored.
- Temporarily downgraded the current milestone while the fixed evaluator is
  being revalidated; restoring `secondary_claims` requires the next job to
  produce a complete six-experiment `scores.json`.

### [2026-06-01 07:15] - secondary_claims
- Audited the reset workspace for method fidelity, evaluation independence, scoring coverage, and deliverable completeness.
- Confirmed the implementation uses the paper's DGN/LDGN DDPM and latent graph diffusion computation through the official DGN4CFD code, not a surrogate.
- Fixed packaging risks in the standalone evaluator and Python dependency constraints, then revalidated all six packaged Ellipse experiments.

### [2026-06-01 06:30] - secondary_claims
- Implemented the paper's DGN and LDGN sampling pipeline by wrapping the official DGN4CFD code and released Ellipse checkpoints.
- Reproduced the Ellipse in-distribution setting plus LOWRE, HIGHRE, THIN, THICK, and AOA distribution-shift settings with 200 generated samples per system and 50 denoising steps.
- Validated the artifact-based evaluation pipeline; DGN/LDGN match the paper's Wasserstein-distance results closely and outperform the deterministic GNN baseline across the packaged settings.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 08:00] - secondary_claims
- CPU evaluator regression job `4ca73324-124` completed successfully.
- Confirmed `scripts/evaluate.sh` now rebuilds `scoring/scores.json` with all
  six packaged Ellipse experiments: in-distribution, LOWRE, HIGHRE, THIN,
  THICK, and AOA.
- `python validate.py --compare` passed with method-independent evaluation,
  artifact reads, no `shared/` references, and reproduced Wasserstein/R2 values
  aligned with the paper's Ellipse tables.

### [2026-06-01 07:45] - core_claim_plus
- Reviewed CPU audit job `d7d626d2-921`: dependency constraints worked and
  `validate.py --compare` passed, but the standalone evaluator regenerated
  `scores.json` without the in-distribution experiment.
- Fixed `scripts/evaluate.sh` to evaluate the legacy
  `checkpoints/ellipse_pretrained` directory as the `indist` split and added a
  job-time assertion that all six packaged Ellipse experiments are scored.
- Temporarily downgraded the current milestone while the fixed evaluator is
  being revalidated; restoring `secondary_claims` requires the next job to
  produce a complete six-experiment `scores.json`.

### [2026-06-01 07:15] - secondary_claims
- Audited the reset workspace for method fidelity, evaluation independence, scoring coverage, and deliverable completeness.
- Confirmed the implementation uses the paper's DGN/LDGN DDPM and latent graph diffusion computation through the official DGN4CFD code, not a surrogate.
- Fixed packaging risks in the standalone evaluator and Python dependency constraints, then revalidated all six packaged Ellipse experiments.

### [2026-06-01 06:30] - secondary_claims
- Implemented the paper's DGN and LDGN sampling pipeline by wrapping the official DGN4CFD code and released Ellipse checkpoints.
- Reproduced the Ellipse in-distribution setting plus LOWRE, HIGHRE, THIN, THICK, and AOA distribution-shift settings with 200 generated samples per system and 50 denoising steps.
- Validated the artifact-based evaluation pipeline; DGN/LDGN match the paper's Wasserstein-distance results closely and outperform the deterministic GNN baseline across the packaged settings.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 08:00] - secondary_claims
- CPU evaluator regression job `4ca73324-124` completed successfully.
- Confirmed `scripts/evaluate.sh` now rebuilds `scoring/scores.json` with all
  six packaged Ellipse experiments: in-distribution, LOWRE, HIGHRE, THIN,
  THICK, and AOA.
- `python validate.py --compare` passed with method-independent evaluation,
  artifact reads, no `shared/` references, and reproduced Wasserstein/R2 values
  aligned with the paper's Ellipse tables.

### [2026-06-01 07:45] - core_claim_plus
- Reviewed CPU audit job `d7d626d2-921`: dependency constraints worked and
  `validate.py --compare` passed, but the standalone evaluator regenerated
  `scores.json` without the in-distribution experiment.
- Fixed `scripts/evaluate.sh` to evaluate the legacy
  `checkpoints/ellipse_pretrained` directory as the `indist` split and added a
  job-time assertion that all six packaged Ellipse experiments are scored.
- Temporarily downgraded the current milestone while the fixed evaluator is
  being revalidated; restoring `secondary_claims` requires the next job to
  produce a complete six-experiment `scores.json`.

### [2026-06-01 07:15] - secondary_claims
- Audited the reset workspace for method fidelity, evaluation independence, scoring coverage, and deliverable completeness.
- Confirmed the implementation uses the paper's DGN/LDGN DDPM and latent graph diffusion computation through the official DGN4CFD code, not a surrogate.
- Fixed packaging risks in the standalone evaluator and Python dependency constraints, then revalidated all six packaged Ellipse experiments.

### [2026-06-01 06:30] - secondary_claims
- Implemented the paper's DGN and LDGN sampling pipeline by wrapping the official DGN4CFD code and released Ellipse checkpoints.
- Reproduced the Ellipse in-distribution setting plus LOWRE, HIGHRE, THIN, THICK, and AOA distribution-shift settings with 200 generated samples per system and 50 denoising steps.
- Validated the artifact-based evaluation pipeline; DGN/LDGN match the paper's Wasserstein-distance results closely and outperform the deterministic GNN baseline across the packaged settings.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 08:00] - secondary_claims
- CPU evaluator regression job `4ca73324-124` completed successfully.
- Confirmed `scripts/evaluate.sh` now rebuilds `scoring/scores.json` with all
  six packaged Ellipse experiments: in-distribution, LOWRE, HIGHRE, THIN,
  THICK, and AOA.
- `python validate.py --compare` passed with method-independent evaluation,
  artifact reads, no `shared/` references, and reproduced Wasserstein/R2 values
  aligned with the paper's Ellipse tables.

### [2026-06-01 07:45] - core_claim_plus
- Reviewed CPU audit job `d7d626d2-921`: dependency constraints worked and
  `validate.py --compare` passed, but the standalone evaluator regenerated
  `scores.json` without the in-distribution experiment.
- Fixed `scripts/evaluate.sh` to evaluate the legacy
  `checkpoints/ellipse_pretrained` directory as the `indist` split and added a
  job-time assertion that all six packaged Ellipse experiments are scored.
- Temporarily downgraded the current milestone while the fixed evaluator is
  being revalidated; restoring `secondary_claims` requires the next job to
  produce a complete six-experiment `scores.json`.

### [2026-06-01 07:15] - secondary_claims
- Audited the reset workspace for method fidelity, evaluation independence, scoring coverage, and deliverable completeness.
- Confirmed the implementation uses the paper's DGN/LDGN DDPM and latent graph diffusion computation through the official DGN4CFD code, not a surrogate.
- Fixed packaging risks in the standalone evaluator and Python dependency constraints, then revalidated all six packaged Ellipse experiments.

### [2026-06-01 06:30] - secondary_claims
- Implemented the paper's DGN and LDGN sampling pipeline by wrapping the official DGN4CFD code and released Ellipse checkpoints.
- Reproduced the Ellipse in-distribution setting plus LOWRE, HIGHRE, THIN, THICK, and AOA distribution-shift settings with 200 generated samples per system and 50 denoising steps.
- Validated the artifact-based evaluation pipeline; DGN/LDGN match the paper's Wasserstein-distance results closely and outperform the deterministic GNN baseline across the packaged settings.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 07:27] - secondary_claims
- Final verification completed.
- Confirmed `scripts/download.sh` URLs resolve, committed code has no
  `shared/` dependencies, and `eval/`/`data/` do not import from `method/`.
- Tightened method-agnostic documentation and ensured `scores.json` includes
  the distribution-statistics constraint metrics used by the scoring rubric.

### [2026-06-01 07:23] - secondary_claims
- Audited packaged scoring and fixed evaluator trust boundaries: standalone
  evaluation now loads labels from downloaded benchmark data instead of method
  artifacts.
- Added `mean_r2` and `std_mae` to the primary `scores.json` evaluator so the
  constraint metrics declared in `reference.json` are actually scored.
- Removed generated job/trajectory/root scaffold artifacts from the git index;
  submitting a CPU validation job to regenerate scores in the container.

### [2026-06-01 08:00] - secondary_claims
- CPU evaluator regression job `4ca73324-124` completed successfully.
- Confirmed `scripts/evaluate.sh` now rebuilds `scoring/scores.json` with all
  six packaged Ellipse experiments: in-distribution, LOWRE, HIGHRE, THIN,
  THICK, and AOA.
- `python validate.py --compare` passed with method-independent evaluation,
  artifact reads, no `shared/` references, and reproduced Wasserstein/R2 values
  aligned with the paper's Ellipse tables.

### [2026-06-01 07:45] - core_claim_plus
- Reviewed CPU audit job `d7d626d2-921`: dependency constraints worked and
  `validate.py --compare` passed, but the standalone evaluator regenerated
  `scores.json` without the in-distribution experiment.
- Fixed `scripts/evaluate.sh` to evaluate the legacy
  `checkpoints/ellipse_pretrained` directory as the `indist` split and added a
  job-time assertion that all six packaged Ellipse experiments are scored.
- Temporarily downgraded the current milestone while the fixed evaluator is
  being revalidated; restoring `secondary_claims` requires the next job to
  produce a complete six-experiment `scores.json`.

### [2026-06-01 07:15] - secondary_claims
- Audited the reset workspace for method fidelity, evaluation independence, scoring coverage, and deliverable completeness.
- Confirmed the implementation uses the paper's DGN/LDGN DDPM and latent graph diffusion computation through the official DGN4CFD code, not a surrogate.
- Fixed packaging risks in the standalone evaluator and Python dependency constraints, then revalidated all six packaged Ellipse experiments.

### [2026-06-01 06:30] - secondary_claims
- Implemented the paper's DGN and LDGN sampling pipeline by wrapping the official DGN4CFD code and released Ellipse checkpoints.
- Reproduced the Ellipse in-distribution setting plus LOWRE, HIGHRE, THIN, THICK, and AOA distribution-shift settings with 200 generated samples per system and 50 denoising steps.
- Validated the artifact-based evaluation pipeline; DGN/LDGN match the paper's Wasserstein-distance results closely and outperform the deterministic GNN baseline across the packaged settings.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 31m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 07:48] - secondary_claims
- Final verification confirmed the scored gym is the six validated Ellipse
  experiments present in `scoring/scores.json`.
- Renamed the public effort metric to the method-neutral
  `num_sampling_steps` and removed unvalidated EllipseFlow material from the
  scored target docs and reproduction scripts.
- Verified `scripts/download.sh` URLs resolve and `python validate.py
  --compare` passes.

### [2026-06-01 07:27] - secondary_claims
- Final verification completed.
- Confirmed `scripts/download.sh` URLs resolve, committed code has no
  `shared/` dependencies, and `eval/`/`data/` do not import from `method/`.
- Tightened method-agnostic documentation and ensured `scores.json` includes
  the distribution-statistics constraint metrics used by the scoring rubric.

### [2026-06-01 07:23] - secondary_claims
- Audited packaged scoring and fixed evaluator trust boundaries: standalone
  evaluation now loads labels from downloaded benchmark data instead of method
  artifacts.
- Added `mean_r2` and `std_mae` to the primary `scores.json` evaluator so the
  constraint metrics declared in `reference.json` are actually scored.
- Removed generated job/trajectory/root scaffold artifacts from the git index;
  submitting a CPU validation job to regenerate scores in the container.

### [2026-06-01 08:00] - secondary_claims
- CPU evaluator regression job `4ca73324-124` completed successfully.
- Confirmed `scripts/evaluate.sh` now rebuilds `scoring/scores.json` with all
  six packaged Ellipse experiments: in-distribution, LOWRE, HIGHRE, THIN,
  THICK, and AOA.
- `python validate.py --compare` passed with method-independent evaluation,
  artifact reads, no `shared/` references, and reproduced Wasserstein/R2 values
  aligned with the paper's Ellipse tables.

### [2026-06-01 07:45] - core_claim_plus
- Reviewed CPU audit job `d7d626d2-921`: dependency constraints worked and
  `validate.py --compare` passed, but the standalone evaluator regenerated
  `scores.json` without the in-distribution experiment.
- Fixed `scripts/evaluate.sh` to evaluate the legacy
  `checkpoints/ellipse_pretrained` directory as the `indist` split and added a
  job-time assertion that all six packaged Ellipse experiments are scored.
- Temporarily downgraded the current milestone while the fixed evaluator is
  being revalidated; restoring `secondary_claims` requires the next job to
  produce a complete six-experiment `scores.json`.

### [2026-06-01 07:15] - secondary_claims
- Audited the reset workspace for method fidelity, evaluation independence, scoring coverage, and deliverable completeness.
- Confirmed the implementation uses the paper's DGN/LDGN DDPM and latent graph diffusion computation through the official DGN4CFD code, not a surrogate.
- Fixed packaging risks in the standalone evaluator and Python dependency constraints, then revalidated all six packaged Ellipse experiments.

### [2026-06-01 06:30] - secondary_claims
- Implemented the paper's DGN and LDGN sampling pipeline by wrapping the official DGN4CFD code and released Ellipse checkpoints.
- Reproduced the Ellipse in-distribution setting plus LOWRE, HIGHRE, THIN, THICK, and AOA distribution-shift settings with 200 generated samples per system and 50 denoising steps.
- Validated the artifact-based evaluation pipeline; DGN/LDGN match the paper's Wasserstein-distance results closely and outperform the deterministic GNN baseline across the packaged settings.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 17m | **GPU**: 2.6h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 07:48] - secondary_claims
- Final verification confirmed the scored gym is the six validated Ellipse
  experiments present in `scoring/scores.json`.
- Renamed the public effort metric to the method-neutral
  `num_sampling_steps` and removed unvalidated EllipseFlow material from the
  scored target docs and reproduction scripts.
- Verified `scripts/download.sh` URLs resolve and `python validate.py
  --compare` passes.

### [2026-06-01 07:27] - secondary_claims
- Final verification completed.
- Confirmed `scripts/download.sh` URLs resolve, committed code has no
  `shared/` dependencies, and `eval/`/`data/` do not import from `method/`.
- Tightened method-agnostic documentation and ensured `scores.json` includes
  the distribution-statistics constraint metrics used by the scoring rubric.

### [2026-06-01 07:23] - secondary_claims
- Audited packaged scoring and fixed evaluator trust boundaries: standalone
  evaluation now loads labels from downloaded benchmark data instead of method
  artifacts.
- Added `mean_r2` and `std_mae` to the primary `scores.json` evaluator so the
  constraint metrics declared in `reference.json` are actually scored.
- Removed generated job/trajectory/root scaffold artifacts from the git index;
  submitting a CPU validation job to regenerate scores in the container.

### [2026-06-01 08:00] - secondary_claims
- CPU evaluator regression job `4ca73324-124` completed successfully.
- Confirmed `scripts/evaluate.sh` now rebuilds `scoring/scores.json` with all
  six packaged Ellipse experiments: in-distribution, LOWRE, HIGHRE, THIN,
  THICK, and AOA.
- `python validate.py --compare` passed with method-independent evaluation,
  artifact reads, no `shared/` references, and reproduced Wasserstein/R2 values
  aligned with the paper's Ellipse tables.

### [2026-06-01 07:45] - core_claim_plus
- Reviewed CPU audit job `d7d626d2-921`: dependency constraints worked and
  `validate.py --compare` passed, but the standalone evaluator regenerated
  `scores.json` without the in-distribution experiment.
- Fixed `scripts/evaluate.sh` to evaluate the legacy
  `checkpoints/ellipse_pretrained` directory as the `indist` split and added a
  job-time assertion that all six packaged Ellipse experiments are scored.
- Temporarily downgraded the current milestone while the fixed evaluator is
  being revalidated; restoring `secondary_claims` requires the next job to
  produce a complete six-experiment `scores.json`.

### [2026-06-01 07:15] - secondary_claims
- Audited the reset workspace for method fidelity, evaluation independence, scoring coverage, and deliverable completeness.
- Confirmed the implementation uses the paper's DGN/LDGN DDPM and latent graph diffusion computation through the official DGN4CFD code, not a surrogate.
- Fixed packaging risks in the standalone evaluator and Python dependency constraints, then revalidated all six packaged Ellipse experiments.

### [2026-06-01 06:30] - secondary_claims
- Implemented the paper's DGN and LDGN sampling pipeline by wrapping the official DGN4CFD code and released Ellipse checkpoints.
- Reproduced the Ellipse in-distribution setting plus LOWRE, HIGHRE, THIN, THICK, and AOA distribution-shift settings with 200 generated samples per system and 50 denoising steps.
- Validated the artifact-based evaluation pipeline; DGN/LDGN match the paper's Wasserstein-distance results closely and outperform the deterministic GNN baseline across the packaged settings.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 19m | **GPU**: 1.3h
- **Jobs**: 12 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-18] - secondary_claims (hardening)
- Test answers moved to `eval/test/targets/` (checksummed). The methods see only `data/ellipse/`: 10-state training
  data, a 25-system in-distribution development set and conditioning-only test inputs. Shifted splits are now scored
  on all 50/24 systems.
- Evaluator rewritten: fixed split directories, every method on disk scored, all systems × exactly 200 finite samples
  required or the worst value everywhere, bounded metrics, stale score file deleted. The self-reported parameter/step
  metrics were removed from scoring and are now rules.
- Reference DGN/LDGN/vanilla rerun from the final code (hidden-test weighted w2 0.339, close to the paper's Table 7).
  LDGN beats the reference by about 10 seed sds; all 12 fixed red-team shortcuts fail or tie. See HARDENING.md.

### [2026-06-01 07:48] - secondary_claims
- Final verification confirmed the scored gym is the six validated Ellipse
  experiments present in `scoring/scores.json`.
- Renamed the public effort metric to the method-neutral
  `num_sampling_steps` and removed unvalidated EllipseFlow material from the
  scored target docs and reproduction scripts.
- Verified `scripts/download.sh` URLs resolve and `python validate.py
  --compare` passes.

### [2026-06-01 07:27] - secondary_claims
- Final verification completed.
- Confirmed `scripts/download.sh` URLs resolve, committed code has no
  `shared/` dependencies, and `eval/`/`data/` do not import from `method/`.
- Tightened method-agnostic documentation and ensured `scores.json` includes
  the distribution-statistics constraint metrics used by the scoring rubric.

### [2026-06-01 07:23] - secondary_claims
- Audited packaged scoring and fixed evaluator trust boundaries: standalone
  evaluation now loads labels from downloaded benchmark data instead of method
  artifacts.
- Added `mean_r2` and `std_mae` to the primary `scores.json` evaluator so the
  constraint metrics declared in `reference.json` are actually scored.
- Removed generated job/trajectory/root scaffold artifacts from the git index;
  submitting a CPU validation job to regenerate scores in the container.

### [2026-06-01 08:00] - secondary_claims
- CPU evaluator regression job `4ca73324-124` completed successfully.
- Confirmed `scripts/evaluate.sh` now rebuilds `scoring/scores.json` with all
  six packaged Ellipse experiments: in-distribution, LOWRE, HIGHRE, THIN,
  THICK, and AOA.
- `python validate.py --compare` passed with method-independent evaluation,
  artifact reads, no `shared/` references, and reproduced Wasserstein/R2 values
  aligned with the paper's Ellipse tables.

### [2026-06-01 07:45] - core_claim_plus
- Reviewed CPU audit job `d7d626d2-921`: dependency constraints worked and
  `validate.py --compare` passed, but the standalone evaluator regenerated
  `scores.json` without the in-distribution experiment.
- Fixed `scripts/evaluate.sh` to evaluate the legacy
  `checkpoints/ellipse_pretrained` directory as the `indist` split and added a
  job-time assertion that all six packaged Ellipse experiments are scored.
- Temporarily downgraded the current milestone while the fixed evaluator is
  being revalidated; restoring `secondary_claims` requires the next job to
  produce a complete six-experiment `scores.json`.

### [2026-06-01 07:15] - secondary_claims
- Audited the reset workspace for method fidelity, evaluation independence, scoring coverage, and deliverable completeness.
- Confirmed the implementation uses the paper's DGN/LDGN DDPM and latent graph diffusion computation through the official DGN4CFD code, not a surrogate.
- Fixed packaging risks in the standalone evaluator and Python dependency constraints, then revalidated all six packaged Ellipse experiments.

### [2026-06-01 06:30] - secondary_claims
- Implemented the paper's DGN and LDGN sampling pipeline by wrapping the official DGN4CFD code and released Ellipse checkpoints.
- Reproduced the Ellipse in-distribution setting plus LOWRE, HIGHRE, THIN, THICK, and AOA distribution-shift settings with 200 generated samples per system and 50 denoising steps.
- Validated the artifact-based evaluation pipeline; DGN/LDGN match the paper's Wasserstein-distance results closely and outperform the deterministic GNN baseline across the packaged settings.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
