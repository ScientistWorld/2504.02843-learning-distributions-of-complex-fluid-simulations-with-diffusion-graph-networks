# Verification Report

## Initial Assessment

The workspace started at milestone `secondary_claims` with a working packaged
Ellipse reproduction: official method code under `method/`, artifact-based
evaluation, six scored Ellipse experiments, and train/test evaluator artifacts.
The claimed milestone was broadly justified. The remaining issues were
packaging and scoring-contract polish rather than a broken reproduction.

## Issues Found

- Minor: `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and scoring guide
  files contained a few method-specific terms in method-agnostic or
  high-level-only documentation.
- Minor: `scoring/scores.json` did not include the `mean_r2` and `std_mae`
  constraint metrics that were already present in the train/test score files
  and declared in `reference.json`.

## Fixes Applied

- Reworded method-agnostic documentation to describe the task, artifacts,
  metrics, constraints, and direction without exposing architecture or training
  details.
- Added `mean_r2` and `std_mae` to `scoring/scores.json` by averaging the
  already-computed train and test evaluator outputs for each experiment and
  method.
- Verified `scripts/download.sh` URLs with `git ls-remote` or
  `curl -I -L --max-time 15`; all resolved successfully.
- Re-ran `python validate.py --compare` and Python bytecode compilation for the
  evaluator files; both passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run
the reproduced method and compare against the packaged scores. From-scratch
agents can use the problem statement, data interface, evaluator, and scoring
documents without depending on or seeing the method implementation. The main
limitation is scope: the gym covers the paper's Ellipse in-distribution and
shifted-setting results, not the separate EllipseFlow or Wing tasks.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: Ellipse benchmark family only; broader paper tasks remain out
  of scope.
