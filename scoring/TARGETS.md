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

## Reference and headroom (hidden test)

The reference is the released DGN checkpoint with 50 denoising steps, 200
samples per system and seed 0 (`scoring/scores_test.json`, method `dgn`). The
"floor" column shows what an ideal sampler reaches: it draws 200 of each
simulation's own true states, so it marks the finite-sample limit, not a
method.

| experiment | w2_graph ref / floor | sample_r2 ref / floor | mean_r2 ref / floor | std_mae ref / floor |
|---|---|---|---|---|
| indist | 0.268 / 0.129 | 0.9951 / 1.0000 | 0.9974 / 0.9995 | 0.0067 / 0.0018 |
| lowre | 0.201 / 0.075 | 0.9969 / 1.0000 | 0.9986 / 0.9998 | 0.0065 / 0.0012 |
| highre | 0.417 / 0.190 | 0.9889 / 1.0000 | 0.9935 / 0.9995 | 0.0117 / 0.0029 |
| thin | 0.161 / 0.041 | 0.9945 / 1.0000 | 0.9969 / 0.9999 | 0.0034 / 0.0007 |
| thick | 0.516 / 0.279 | 0.9924 / 1.0000 | 0.9965 / 0.9987 | 0.0255 / 0.0044 |
| aoa | 0.589 / 0.163 | 0.9671 / 1.0000 | 0.9590 / 0.9989 | 0.0118 / 0.0025 |

Seed-to-seed noise of the reference (sd over 4 seeds) is about 0.006 in
`w2_graph` on `indist` and 0.002-0.012 on the other splits. The paper's latent
variant beats the reference beyond this noise on `lowre` and `thin` (see
`HARDENING.md`).

A failed submission gets the worst value of every metric in every experiment
(see `briefing/evaluation.md`).
