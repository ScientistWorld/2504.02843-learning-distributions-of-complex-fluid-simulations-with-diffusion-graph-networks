# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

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
- Completed at milestone `secondary_claims`. The environment faithfully
  reproduces the paper's DGN/LDGN Ellipse distribution-learning result across
  the in-distribution split and five shifted Ellipse settings. Extending beyond
  this would require implementing the paper's separate EllipseFlow and Wing
  task families rather than repairing or strengthening the packaged Ellipse
  gym.
