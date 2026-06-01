# Reproduction Milestones

**Current: method_runs**

## Progress Log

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
