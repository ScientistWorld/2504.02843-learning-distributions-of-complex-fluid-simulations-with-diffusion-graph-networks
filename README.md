# Overview

This paper proposes Diffusion Graph Networks for learning distributions of
fluid simulation states on irregular meshes from short trajectories. The core
claim is that graph diffusion models recover full equilibrium distributions
better than deterministic or simple probabilistic GNN baselines.

The packaged reproduction targets the paper's Ellipse pressure benchmark using
the official implementation, released checkpoints, local Hugging Face data, and
a separate evaluator for sample accuracy and graph-wise Wasserstein distance.
It covers the full in-distribution split plus the LOWRE, HIGHRE, THIN, THICK,
and AOA shifted test splits.

---

# Problem

Learn the distribution of steady fluid simulation states on irregular mesh
graphs when only a short prefix of each training trajectory is available.

The first benchmark in this workspace is `pOnEllipse`: surface pressure on a
2D ellipse for different Reynolds numbers and ellipse heights. Each simulation
is represented as a graph whose nodes are boundary mesh points and whose target
is the pressure field over many time states. A valid solution receives the mesh
geometry and conditioning variables and must generate pressure-field samples
that match the full equilibrium distribution of held-out simulations.

The problem definition is method-agnostic. Future methods may use any model
family that consumes the same local files and writes the prediction artifact
format expected by `scripts/evaluate.sh`.

---

# Method

The reproduced method is the paper's Diffusion Graph Network (DGN). It uses a
DDPM-style reverse diffusion process on graph node fields. The denoising model
is a multi-scale U-Net-like graph neural network that conditions on mesh
geometry and flow parameters. For each reverse step it predicts both the noise
and the learned variance interpolation used by the improved DDPM objective.

For the Ellipse benchmark the graph node target is pressure, node conditioning
contains Reynolds number and distances to upper/lower walls, and edge
conditioning contains scaled relative positions plus the free-stream projection.
The released four-scale DGN checkpoint uses 10 observed states during training,
1000 training diffusion steps, and 50-spaced denoising steps for evaluation.

This workspace wraps the official `tum-pbs/dgn4cfd` implementation and released
checkpoints. The wrapper writes predictions to a method-neutral format so that
`eval/` never imports from `method/`.

---

# Evaluation

The evaluator reads artifacts in `checkpoints/ellipse_pretrained/` by default.
Runs may also point `PREDICTIONS_DIR` at split-specific directories such as
`checkpoints/ellipse_lowre_pretrained/` or `checkpoints/ellipse_aoa_pretrained/`.
Each `.npz` artifact contains:

- `prediction`: generated pressure samples with shape `(nodes, samples, fields)`.
- `target`: held-out trajectory states with shape `(nodes, timesteps, fields)`.
- `method`: method name matching `scoring/reference.json`.

Metrics:

- `sample_r2`: for each generated sample, the best coefficient of
  determination against any true held-out state, then averaged. Higher is
  better.
- `w2_graph`: graph-wise Wasserstein-2 distance between the generated sample
  distribution and the true trajectory-state distribution. Lower is better and
  is the primary distributional metric.
- `param_count_M`: trainable parameter count in millions, included as a
  resource constraint.
- `num_denoising_steps`: reverse diffusion steps used at sampling time, included
  as an inference-effort constraint.

Run `scripts/evaluate.sh` to write `scoring/scores.json`. Set
`MERGE_SCORES=1` when adding another split to an existing scores file.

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


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
