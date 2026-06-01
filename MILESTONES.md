# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-01 06:35] - secondary_claims
- Audited the inherited reproduction after the milestone reset.
- Confirmed the implementation wraps the paper authors' DGN4CFD graph diffusion and latent graph diffusion checkpoints rather than using a surrogate.
- Confirmed `eval/` reads saved prediction artifacts without importing from `method/`.
- Verified `python validate.py --compare` passes and compares six Ellipse experiments against the paper references: in-distribution, LOWRE, HIGHRE, THIN, THICK, and AOA.
- Restored the milestone to `secondary_claims`.

## Stop Justification
- Completed at milestone `secondary_claims`. The packaged reproduction covers the paper's Ellipse in-distribution and shifted-setting claims with official DGN/LDGN checkpoints and independent artifact-based evaluation. Extending further would require adding the separate EllipseFlow or Wing benchmarks.
