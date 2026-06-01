# Reproduction Milestones

**Current: secondary_claims**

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
