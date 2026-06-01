# Targets

## ellipse_indist_distribution

Optimize generated pressure-field distributions on the `pOnEllipseInDist`
benchmark.

Primary target:

- Minimize `w2_graph`.

Secondary targets and constraints:

- Maximize `sample_r2`.
- Maximize `mean_r2`.
- Minimize `std_mae`.
- Keep `param_count_M` at or below the paper-scale reproduced models unless the
  change is explicitly reported as a resource-scaled variant.
- Keep `num_denoising_steps` fixed when making direct comparisons to the
  paper's reference setting.

## ellipse_lowre_distribution

Optimize generated pressure-field distributions on the lower-Reynolds-number
Ellipse benchmark.

Primary target:

- Minimize `w2_graph`.

Secondary targets and constraints:

- Maximize `sample_r2`.
- Maximize `mean_r2`.
- Minimize `std_mae`.
- Keep `param_count_M` and `num_denoising_steps` reported for direct comparison
  with the in-distribution setting.

## ellipse_highre_distribution

Optimize generated pressure-field distributions on the higher-Reynolds-number
Ellipse benchmark.

Primary target:

- Minimize `w2_graph`.

Secondary targets and constraints:

- Maximize `sample_r2`.
- Maximize `mean_r2`.
- Minimize `std_mae`.
- Keep `param_count_M` and `num_denoising_steps` reported for direct comparison
  with the in-distribution setting.

## ellipse_thin_distribution

Optimize generated pressure-field distributions on the thinner-geometry Ellipse
benchmark.

Primary target:

- Minimize `w2_graph`.

Secondary targets and constraints:

- Maximize `sample_r2`.
- Maximize `mean_r2`.
- Minimize `std_mae`.
- Keep `param_count_M` and `num_denoising_steps` reported for direct comparison
  with the in-distribution setting.

## ellipse_thick_distribution

Optimize generated pressure-field distributions on the thicker-geometry Ellipse
benchmark.

Primary target:

- Minimize `w2_graph`.

Secondary targets and constraints:

- Maximize `sample_r2`.
- Maximize `mean_r2`.
- Minimize `std_mae`.
- Keep `param_count_M` and `num_denoising_steps` reported for direct comparison
  with the in-distribution setting.

## ellipse_aoa_distribution

Optimize generated pressure-field distributions on the 10-degree angle-of-attack
Ellipse benchmark.

Primary target:

- Minimize `w2_graph`.

Secondary targets and constraints:

- Maximize `sample_r2`.
- Maximize `mean_r2`.
- Minimize `std_mae`.
- Keep `param_count_M` and `num_denoising_steps` reported for direct comparison
  with the in-distribution setting.

## ellipseflow_indist_distribution

Optimize generated velocity-pressure field distributions on the
`uvpAroundEllipseInDist` benchmark.

Primary target:

- Minimize `w2_graph`.

Secondary targets and constraints:

- Maximize `sample_r2`.
- Maximize `mean_r2`.
- Minimize `std_mae`.
- Keep `param_count_M` at or below the paper-scale reproduced models unless the
  change is explicitly reported as a resource-scaled variant.
- Keep `num_denoising_steps` fixed when making direct comparisons to the
  paper's reference setting.
