# Hardening re-check: seed spread and paired comparison (hidden test)

DGN runs: 4 (seed 0 = the gym's reference), LDGN runs: 3.

| experiment | metric | DGN mean ± sd | LDGN mean ± sd | LDGN − DGN | difference / DGN sd |
|---|---|---|---|---|---|
| indist | w2_graph | 0.2698 ± 0.0062 | 0.2635 ± 0.0124 | -0.0064 | -1.0 |
| indist | sample_r2 | 0.9951 ± 0.0001 | 0.9954 ± 0.0001 | +0.0003 | +6.1 |
| indist | mean_r2 | 0.9973 ± 0.0002 | 0.9968 ± 0.0006 | -0.0005 | -2.4 |
| indist | std_mae | 0.0066 ± 0.0002 | 0.0058 ± 0.0006 | -0.0007 | -3.2 |
| lowre | w2_graph | 0.2008 ± 0.0015 | 0.1749 ± 0.0039 | -0.0259 | -17.0 |
| lowre | sample_r2 | 0.9969 ± 0.0000 | 0.9982 ± 0.0000 | +0.0012 | +61.8 |
| lowre | mean_r2 | 0.9987 ± 0.0001 | 0.9986 ± 0.0001 | -0.0001 | -0.8 |
| lowre | std_mae | 0.0065 ± 0.0002 | 0.0040 ± 0.0002 | -0.0025 | -12.3 |
| highre | w2_graph | 0.4213 ± 0.0036 | 0.4317 ± 0.0086 | +0.0104 | +2.9 |
| highre | sample_r2 | 0.9888 ± 0.0001 | 0.9866 ± 0.0001 | -0.0022 | -17.9 |
| highre | mean_r2 | 0.9934 ± 0.0002 | 0.9928 ± 0.0007 | -0.0007 | -3.6 |
| highre | std_mae | 0.0119 ± 0.0002 | 0.0120 ± 0.0002 | +0.0001 | +0.3 |
| thin | w2_graph | 0.1618 ± 0.0006 | 0.1094 ± 0.0012 | -0.0525 | -82.3 |
| thin | sample_r2 | 0.9944 ± 0.0000 | 0.9979 ± 0.0000 | +0.0035 | +112.9 |
| thin | mean_r2 | 0.9969 ± 0.0000 | 0.9986 ± 0.0001 | +0.0017 | +50.2 |
| thin | std_mae | 0.0036 ± 0.0001 | 0.0024 ± 0.0000 | -0.0012 | -8.6 |
| thick | w2_graph | 0.5051 ± 0.0121 | 0.5672 ± 0.0080 | +0.0621 | +5.1 |
| thick | sample_r2 | 0.9925 ± 0.0001 | 0.9913 ± 0.0001 | -0.0011 | -13.0 |
| thick | mean_r2 | 0.9967 ± 0.0003 | 0.9946 ± 0.0003 | -0.0021 | -7.0 |
| thick | std_mae | 0.0251 ± 0.0005 | 0.0249 ± 0.0005 | -0.0002 | -0.3 |
| aoa | w2_graph | 0.5910 ± 0.0042 | 0.5902 ± 0.0034 | -0.0008 | -0.2 |
| aoa | sample_r2 | 0.9669 ± 0.0001 | 0.9664 ± 0.0002 | -0.0005 | -5.1 |
| aoa | mean_r2 | 0.9591 ± 0.0006 | 0.9599 ± 0.0003 | +0.0008 | +1.4 |
| aoa | std_mae | 0.0122 ± 0.0004 | 0.0104 ± 0.0003 | -0.0018 | -5.1 |

Weighted (experiment weights) w2_graph per run:

- DGN: 0.3390, 0.3380, 0.3406, 0.3378
- LDGN: 0.3391, 0.3319, 0.3362

Rank proxy (reference DGN seed 0 = 0 by construction):

- reference_check / dgn: +0.000
- reference_check / ldgn: +0.099
- reference_check / vanilla_gnn: -5.296
- seed_dgn_1 / dgn: +0.001
- seed_dgn_2 / dgn: -0.021
- seed_dgn_3 / dgn: +0.001
- seed_ldgn_1 / ldgn: +0.125
- seed_ldgn_2 / ldgn: +0.107
