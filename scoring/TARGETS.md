# Targets

Every experiment is scored on the hidden test with the same four metrics:

| metric | direction | coefficient | role |
|---|---|---|---|
| `w2_graph` | minimize | 1.0 | primary: distribution match |
| `sample_r2` | maximize | 0.45 | constraint: individual samples are realistic states |
| `mean_r2` | maximize | 0.35 | constraint: correct ensemble mean |
| `std_mae` | minimize | 0.35 | constraint: correct ensemble spread |

Experiments and weights: `ellipse_indist_distribution` 0.35, and
`ellipse_lowre_distribution`, `ellipse_highre_distribution`,
`ellipse_thin_distribution`, `ellipse_thick_distribution` and
`ellipse_aoa_distribution` 0.13 each.

Reference (hidden test, released DGN checkpoint, seed 0) and the measured
headroom are in `scoring/scores_test.json` and `HARDENING.md`. An ideal
sampler, drawing 200 of a simulation's own true states, reaches about half the
reference `w2_graph` (finite-sample floor), so every metric has room above the
reference.

A failed submission gets the worst value of every metric in every experiment
(see `briefing/evaluation.md`).
