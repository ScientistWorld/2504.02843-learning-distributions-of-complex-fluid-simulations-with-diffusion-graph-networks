# Experiments

## ellipse_indist_distribution

This experiment checks whether generated pressure fields for held-out Ellipse
simulations match the full distribution of simulated equilibrium states. It
compares deterministic single-field prediction against sample-generating
methods using best-sample accuracy, distribution distance, ensemble-mean
accuracy, and ensemble-spread error.

## ellipse_lowre_distribution

This experiment checks whether the same pressure-field distribution benchmark
continues to work when the test simulations have lower Reynolds numbers than
the in-distribution data.

## ellipse_highre_distribution

This experiment checks whether generated pressure-field distributions remain
accurate when the test simulations have higher Reynolds numbers than the
in-distribution data.

## ellipse_thin_distribution

This experiment checks whether the distributional predictor remains reliable
when the test ellipses are thinner than the training-domain geometries.

## ellipse_thick_distribution

This experiment checks whether the distributional predictor remains reliable
when the test ellipses are thicker than the training-domain geometries.

## ellipse_aoa_distribution

This experiment checks whether generated pressure-field distributions remain
reliable when the ellipse is rotated relative to the free-stream direction, a
shift not present in the training-domain trajectories.

## ellipseflow_indist_distribution

This experiment checks whether generated velocity-pressure fields around the
ellipse match the full distribution of simulated equilibrium states on a larger
interior flow graph. It uses the same artifact interface and compares
deterministic single-field prediction against sample-generating methods.
