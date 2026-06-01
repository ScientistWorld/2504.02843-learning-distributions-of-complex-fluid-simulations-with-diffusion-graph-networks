# Evaluation

The evaluator reads artifacts in `checkpoints/ellipse_pretrained/` by default.
Each `.npz` artifact contains:

- `prediction`: generated pressure samples with shape `(nodes, samples, fields)`.
- `target`: held-out trajectory states with shape `(nodes, timesteps, fields)`.
- `method`: method name matching `scoring/reference.json`.

Metrics:

- `sample_r2`: for each generated sample, the best coefficient of
  determination against any true held-out state, then averaged. Higher is
  better.
- `w2_graph`: graph-wise Wasserstein-2 distance between the generated sample
  distribution and the true trajectory-state distribution. Lower is better and
  is the primary distributional metric.
- `param_count_M`: trainable parameter count in millions, included as a
  resource constraint.
- `num_denoising_steps`: reverse diffusion steps used at sampling time, included
  as an inference-effort constraint.

Run `scripts/evaluate.sh` to write `scoring/scores.json`.
