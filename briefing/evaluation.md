# Evaluation

## Data (`data/ellipse/`)

Every file stores a `data` array of shape `(systems, max_nodes, columns)`.
Rows past a system's node count are NaN padding (`num_nodes` gives the count).
Columns 0-3 are x, y, Re and the channel height; columns 4 and up are pressure
states. This is the layout read by `dgn4cfd.datasets.pOnEllipse`.

| file | systems | pressure columns |
|---|---|---|
| `pOnEllipseTrain_nt10.h5` | 5701 training simulations | first 10 states |
| `pOnEllipseInDist_dev.h5` | 25 development simulations (even indices of the in-distribution split; `system_index`) | full trajectory (`num_states`, 60-98) |
| `pOnEllipse{InDist,LowRe,HighRe,Thin,Thick,AoA10}_inputs.h5` | every system of each split | one zero placeholder column, no information |

Pressure is scored in scaled units:
`p_scaled = 2 * (p + 1.05) / (0.84 + 1.05) - 1`.

## Prediction files

For each split `<split>` in `indist`, `lowre`, `highre`, `thin`, `thick` and
`aoa`, write one file per system:

```
checkpoints/ellipse_<split>_pretrained/<method>_system<idx>.npz
```

`<idx>` is the system's row in the split's `_inputs.h5` file, written as three
digits. The file holds an array `prediction` of shape `(nodes, 200)` or
`(nodes, 200, 1)`: 200 generated pressure fields in scaled units, with the nodes
in the order of the input file. The directory fixes the split. Manifests and
other fields in the file are not read.

Systems that are scored:

- **Development (`scripts/evaluate_train.sh`):** the even-index systems of
  `indist`.
- **Hidden test (`scripts/evaluate_test.sh`):** the odd-index systems of
  `indist` and every system of `lowre`, `highre`, `thin`, `thick` and `aoa`
  (50 each; 24 for `aoa`). The test answers are not in the workspace.

A method is scored only if, for every scored system of every split, there is
exactly one file for it, holding exactly 200 finite samples with
|value| <= 100. A method that breaks this anywhere, or that is listed in a
`manifest.json` without its files, counts as failed. A failed method gets the
worst value of every metric in every experiment: `sample_r2 = 0`,
`w2_graph = 3`, `mean_r2 = 0`, `std_mae = 1`. Valid scores are clipped to the
same ranges.

## Metrics

All metrics are computed per system on scaled pressure, then averaged over the
systems of a split.

- `w2_graph` (primary, lower is better): Wasserstein-2 distance between the
  200 generated fields and the simulation's equilibrium states, each field
  treated as one point in R^nodes, with uniform weights (exact optimal
  transport).
- `sample_r2` (higher is better): for each generated field, the best
  coefficient of determination against any true state, averaged over the
  samples. It measures whether individual samples are realistic states.
- `mean_r2` (higher is better): coefficient of determination between the
  generated ensemble mean and the true time-mean field.
- `std_mae` (lower is better): mean absolute error between the generated and
  the true per-node standard deviation.

Every number is recomputed from the prediction files. Nothing a method reports
about itself is read.

## Scripts

- `scripts/evaluate_train.sh` writes `scoring/scores_train.json`, the
  development score of every method on disk.
- `scripts/evaluate.sh` runs the same scorer and writes `scoring/scores.json`.
- `scripts/evaluate_test.sh` writes `scoring/scores_test.json`, the hidden
  test. Its answers are held by the grader. Any earlier file of that name is
  deleted first.

All three take no arguments and score every method found on disk.
