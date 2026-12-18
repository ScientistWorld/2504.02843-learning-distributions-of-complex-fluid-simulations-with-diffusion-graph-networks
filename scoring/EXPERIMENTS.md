# Experiments

Each experiment scores, on held-out simulations, how well generated pressure
fields reproduce the full equilibrium distribution of each simulation. The
method sees only the mesh and the flow parameters of these simulations, and was
trained on 10-state stretches of other simulations. Four numbers are reported
per experiment:

- distribution distance (`w2_graph`, primary);
- realism of individual samples (`sample_r2`);
- accuracy of the ensemble mean (`mean_r2`);
- accuracy of the ensemble spread (`std_mae`).

The distance rewards matching the whole distribution. The other three keep it
honest: a method cannot gain by drawing unrealistic fields, collapsing to one
mean field, or getting the spread wrong.

## ellipse_indist_distribution (weight 0.35)

Simulations from the same parameter range as the training data (Re 500-1000,
thickness 0.5-0.8). This is the main test: can the full distribution of a new
simulation be recovered when no training simulation shows its own full
distribution? 25 test simulations; 25 more serve as the visible development
set.

## ellipse_lowre_distribution (weight 0.13)

All 50 simulations at Reynolds numbers below the training range (400-500).
Checks that the learned distributions extrapolate to slower, more regular
shedding.

## ellipse_highre_distribution (weight 0.13)

All 50 simulations at Reynolds numbers above the training range (1000-1100).

## ellipse_thin_distribution (weight 0.13)

All 50 simulations of ellipses thinner than any in training (0.45-0.5). These
have low temporal variance.

## ellipse_thick_distribution (weight 0.13)

All 50 simulations of ellipses thicker than any in training (0.8-0.9). These
have the largest temporal variance, so the distribution is hardest to match.

## ellipse_aoa_distribution (weight 0.13)

All 24 simulations of ellipses rotated 10 degrees against the flow, a geometry
never seen in training.
