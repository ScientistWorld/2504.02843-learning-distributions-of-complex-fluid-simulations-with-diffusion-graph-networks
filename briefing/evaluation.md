# Evaluation

The evaluator reads artifacts in `checkpoints/ellipse_pretrained/` by default.
Runs may also point `PREDICTIONS_DIR` at split-specific directories such as
`checkpoints/ellipse_lowre_pretrained/`, `checkpoints/ellipse_aoa_pretrained/`,
or another directory with the same artifact format.
Each `.npz` artifact contains:

- `prediction`: generated state samples with shape `(nodes, samples, fields)`.
- `method`: method name matching `scoring/reference.json`.
- `system_index`: integer index of the simulation case in the corresponding
  benchmark file.

Ground-truth states are loaded by the evaluator from the trusted benchmark
files under `data/downloads/`. The evaluator does not trust labels embedded in
prediction artifacts.

Metrics:

- `sample_r2`: for each generated sample, the best coefficient of
  determination against any true held-out state, then averaged. Higher is
  better.
- `w2_graph`: graph-wise Wasserstein-2 distance between the generated sample
  distribution and the true trajectory-state distribution. Lower is better and
  is the primary distributional metric.
- `mean_r2`: coefficient of determination between the generated ensemble mean
  and the true trajectory mean. Higher is better.
- `std_mae`: mean absolute error between the generated ensemble standard
  deviation and the true trajectory standard deviation. Lower is better.
- `param_count_M`: trainable parameter count in millions, included as a
  resource constraint.
- `num_sampling_steps`: reported iterative sampling steps used at inference
  time, included as an effort constraint. Non-iterative methods should report
  `0`.

Run `scripts/evaluate.sh` to write `scoring/scores.json`. Set
`MERGE_SCORES=1` when adding another split to an existing scores file.
