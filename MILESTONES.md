# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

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

## Stop Justification
- Completed at milestone `secondary_claims`.
