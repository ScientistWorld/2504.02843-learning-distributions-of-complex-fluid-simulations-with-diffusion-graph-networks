# Verification Report

## Initial Assessment

The workspace started at milestone `secondary_claims`. The reproduced Ellipse
experiments were backed by method outputs, the evaluator was artifact-based,
and `validate.py --compare` already indicated a mostly usable gym. The claimed
milestone was justified, but several scoring-contract and packaging details
needed cleanup before final handoff.

## Issues Found

- Minor: the public scored constraint metric `num_denoising_steps` used
  method-specific wording in otherwise method-agnostic scoring documents.
- Minor: EllipseFlow material was referenced in targets, reference numbers, and
  scripts even though no corresponding reproduced scores were present in
  `scoring/scores.json`.
- Minor: transient generated artifacts (`core.*`, `__pycache__/`) were present
  during verification.
- Cosmetic: system-mounted root files (`README.md`, `manifest.json`, and
  trajectory logs) had local metadata differences that could not be restored in
  place; they are not part of the research-gym deliverables.

## Fixes Applied

- Renamed the public metric to the method-neutral `num_sampling_steps` across
  `reference.json`, `scores*.json`, evaluator outputs, scripts, and public
  documentation. The evaluator keeps a legacy manifest fallback for existing
  artifacts.
- Removed unvalidated EllipseFlow entries and scripts from scored deliverables,
  leaving the gym focused on the six reproduced Ellipse distribution
  experiments. Reference weights were renormalized across those six experiments.
- Reworded method-agnostic documentation and experiment descriptions so
  from-scratch agents see the problem, metrics, constraints, and direction
  without architecture, loss, or implementation details.
- Removed transient generated artifacts and added `core.*` to `.gitignore`.
- Verified `scripts/download.sh` URLs with `git ls-remote` or
  `curl -I -L --max-time 15`; all resolved successfully.
- Re-ran `python validate.py --compare`, shell syntax checks, and Python
  bytecode compilation for evaluator and method-runner files; all passed.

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
