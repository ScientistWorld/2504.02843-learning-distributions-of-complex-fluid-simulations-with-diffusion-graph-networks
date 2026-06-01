# Design Notes

Checked the train/test split, shell wrappers, evaluator attachment to method artifacts, metric definitions, score-stub absence, cross-slice imports, and obvious copy-paste failures. `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` point at the correct slice-specific evaluators and write `scoring/scores_train.json` / `scoring/scores_test.json`; `bash -n` passes for both.

Changed both slice evaluators to score predictions against trusted targets loaded from `data/downloads/*.h5` plus the matching `TimeEllipse*.npy` file, instead of trusting the `target` array embedded in method-produced `.npz` artifacts. This closes a high-impact shortcut where a future method could alter stored targets and receive inflated scores. The evaluators now still read method outputs from disk, but the ground truth is external to the method artifact.

Added two distribution-triangulation metrics to both slices: `mean_r2` for ensemble central tendency and `std_mae` for ensemble spread. These complement `w2_graph` and `sample_r2`, making collapsed samples, over-dispersed samples, or one-good-sample shortcuts more visible. Updated `scoring/reference.json` so every active metric has `higher_is_better`, `coefficient`, and `description`; existing paper-result entries were left unchanged.

Runtime concerns for the runner iteration:

- The new trusted-target path depends on `h5py`; `environment/setup.sh` already installs it, but it is not available in the current login-node Python.
- The trusted-target reconstruction mirrors the paper wrapper's pOnEllipse target extraction and `ScaleAttr("target", vmin=-1.05, vmax=0.84)` scaling. The runner should verify one artifact against the previous embedded target to catch any dataset-format mismatch.
- `std_mae` may be near zero or small in magnitude relative to `w2_graph`; after running, inspect scale and adjust only if it is numerically drowned out.
- Test still uses the same even/odd system-index split style as train. This is a reasonable held-out split across all IID and OOD Ellipse experiment families, but it is not an additional domain shift beyond the paper's existing OOD experiment set.

Runner audit after job `99421073-2cc`:

- The CPU post-hoc evaluation completed successfully in the container and wrote `scoring/scores_train.json` and `scoring/scores_test.json`.
- Both files contain all six reference experiments with identical method sets (`dgn`, `ldgn`, `vanilla_gnn`) and no null or missing metric values.
- Train and test use distinct even/odd system-index slices. The existing method's primary `w2_graph` ratios are close across slices rather than byte-identical: DGN ranges from 0.98x to 1.06x, LDGN from 1.00x to 1.11x, and the deterministic baseline from 0.87x to 1.16x.
- The added `std_mae` metric is small for DGN/LDGN but not numerically useless: the baseline is consistently much worse, so it catches collapsed or under-dispersed distributions without dominating `w2_graph`.
- No scorer uses wall-clock speed or agreement-to-paper values; constraint metrics remain machine-independent parameter count and denoising-step count.
