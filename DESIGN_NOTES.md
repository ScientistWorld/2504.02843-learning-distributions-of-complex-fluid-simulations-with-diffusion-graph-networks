# Design Notes

Checked the train/test split, shell wrappers, evaluator attachment to method artifacts, metric definitions, score-stub absence, cross-slice imports, and obvious copy-paste failures. `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` point at the correct slice-specific evaluators and write `scoring/scores_train.json` / `scoring/scores_test.json`; `bash -n` passes for both.

Changed both slice evaluators to score predictions against trusted targets loaded from `data/downloads/*.h5` plus the matching `TimeEllipse*.npy` file, instead of trusting the `target` array embedded in method-produced `.npz` artifacts. This closes a high-impact shortcut where a future method could alter stored targets and receive inflated scores. The evaluators now still read method outputs from disk, but the ground truth is external to the method artifact.

Added two distribution-triangulation metrics to both slices: `mean_r2` for ensemble central tendency and `std_mae` for ensemble spread. These complement `w2_graph` and `sample_r2`, making collapsed samples, over-dispersed samples, or one-good-sample shortcuts more visible. Updated `scoring/reference.json` so every active metric has `higher_is_better`, `coefficient`, and `description`; existing paper-result entries were left unchanged.

Runtime concerns for the runner iteration:

- The new trusted-target path depends on `h5py`; `environment/setup.sh` already installs it, but it is not available in the current login-node Python.
- The trusted-target reconstruction mirrors the paper wrapper's pOnEllipse target extraction and `ScaleAttr("target", vmin=-1.05, vmax=0.84)` scaling. The runner should verify one artifact against the previous embedded target to catch any dataset-format mismatch.
- `std_mae` may be near zero or small in magnitude relative to `w2_graph`; after running, inspect scale and adjust only if it is numerically drowned out.
- Test still uses the same even/odd system-index split style as train. This is a reasonable held-out split across all IID and OOD Ellipse experiment families, but it is not an additional domain shift beyond the paper's existing OOD experiment set.
