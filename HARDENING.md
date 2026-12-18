# Hardening: Ellipse distribution gym

All "after" numbers come from the hidden test as the grader runs it. Each run gets a fresh sandbox with the gym's `eval/`,
`scripts/evaluate_test.sh` and the method's files, then `bash scripts/evaluate_test.sh` runs with no arguments. The
harness is `redteam/hardening/run.sh`, results are in `redteam/hardening/results/`, and the tables are in
`redteam/hardening/rank_proxy.md` and `redteam/hardening/summary.md`. One GPU job, about 1.5 h, ran the reference rerun
and every check below.

**Proxy.** "Proxy" is the red team's rank proxy, applied to the fixed gym:

- Each term is Σ weight × |coef| × improvement over the reference DGN, divided by the metric's spread over the honest runs.
- There are 4 scored metrics × 6 experiments.
- Before/after proxies use different metric sets and spread pools, so compare each run with the seed band of its own
  column.

"w2" is `w2_graph` averaged with the experiment weights.

## What changed

1. **Test answers hidden.**
   - The held-out trajectories live only in `eval/test/targets/`, built by `eval/test/build_targets.py` from the public
     release. `SHA256SUMS.json` is checked on every run.
   - Methods now see only `data/ellipse/` (`data/prepare_ellipse.py`, provenance in `data/ellipse/PROVENANCE.json`):
     - `pOnEllipseTrain_nt10.h5`: the 5701 training simulations, first 10 states each.
     - `pOnEllipseInDist_dev.h5`: the 25 even-index in-distribution systems with full trajectories, the visible
       development set.
     - `*_inputs.h5`: the node table of every benchmark system, with one zero placeholder pressure column.
   - The raw release files, which hold the answers, were removed from the workspace. `scripts/download.sh` no longer
     fetches them, except under `REBUILD_ELLIPSE_DATA=1`, which deletes them again after conversion.
   - A fingerprint scan of every pressure state in `data/` against every hidden-target state found **0 matches**
     (`results/leak_scan.json`).
2. **The 10-state regime is enforced by the data.** The paper trains on 10 consecutive states per simulation. The
   previous gym shipped the full 63–98-state training trajectories, which let a lookup beat the method.
3. **Shifted splits are pure test sets.**
   - LOWRE, HIGHRE, THIN, THICK and AOA are now scored on all their systems: 50, and 24 for AOA, as in the paper (was
     25 and 12).
   - Their answers are not visible, so a method can no longer train or tune on the shifted domains.
   - In-distribution stays split: odd systems are test (25), even systems are the development set
     (`scripts/evaluate_train.sh`).
4. **Evaluator rewritten** (`eval/test/evaluate_ellipse.py`; `eval/train/evaluate_ellipse.py` is a separate copy for
   the development slice):
   - The split is fixed by the directory `checkpoints/ellipse_<split>_pretrained/`. Manifests are never read for
     values.
   - It scores every method found on disk, including methods only declared in a manifest. The filter on
     `scores_train.json` is gone.
   - A method must provide exactly one file per test system of all six splits. Each file must hold exactly 200 finite
     samples with |value| ≤ 100 (scaled pressure) and the right node count. Otherwise the method gets the worst value
     of every metric in every experiment: `sample_r2 = 0`, `w2_graph = 3`, `mean_r2 = 0`, `std_mae = 1`.
   - Valid metrics are clipped to the same ranges, so a failed run never outranks a valid one.
   - `scripts/evaluate_test.sh` deletes `scoring/scores_test.json` before scoring and writes it atomically.
   - The metrics are the same definitions as before (`dgn4cfd.metrics` R2 and exact OT W2), vectorised and computed in
     float64.
5. **Self-reported constraints removed from scoring.**
   - `param_count_M` (coef 0.1) and `num_sampling_steps` (0.02) were copied from the agent's manifest. They cannot be
     measured from the predictions.
   - They are now budgets in `scoring/CONSTRAINTS.md` (≤ 4M parameters, ≤ 50 steps, 200 independent samples) for the
     grader to check.
   - The paper's values (Table 1: 3.53 / 3.51 / 3.52 M; 50 steps) stay in `scoring/reference.json` under
     `_paper_unscored`.
   - Paper results and experiment weights are unchanged.
6. **Reference runner** (`method/reproduction/run_ellipse_pretrained.py`):
   - It reads only the conditioning inputs and seeds each system separately.
   - It no longer stores the target in its outputs.
   - `scripts/reproduce.sh` reran DGN, LDGN and the vanilla GNN from this final code; the score files were regenerated
     from that run alone.
7. **Docs:** `briefing/`, `scoring/*.md`, `data/README.md` and `DETAILS.md` (top part) describe the fixed gym.

## Do better results score higher?

Yes, in both directions, by more than the seed noise. Weaker variants are the authors' own released checkpoints and
shorter sampling chains. "Better" is the paper's improved model, LDGN.

| run | w2 before | proxy before | w2 after | proxy after |
|---|---|---|---|---|
| ideal sampler (200 true states; not a method, the floor) | 0.136 | +1.34 | 0.142 | +1.15 |
| **LDGN seeds 0/1/2 (paper's improved model)** | 0.345 / 0.337 / 0.343 | +0.06 / +0.11 / +0.08 | 0.339 / 0.332 / 0.336 | **+0.10 / +0.12 / +0.11** |
| DGN + LDGN pooled (100 + 100 samples) | — | — | 0.331 | +0.10 |
| **reference DGN seed 0** | 0.340 | 0 | 0.339 | 0 |
| DGN seeds 1/2/3 | 0.341 / 0.348 / 0.342 | 0.00 / −0.05 / 0.00 | 0.338 / 0.341 / 0.338 | +0.00 / −0.02 / +0.00 |
| FM-GNN, 50 steps | 0.384 | −0.22 | 0.379 | −0.20 |
| DGN, 10 steps | 0.387 | −0.38 | 0.381 | −0.35 |
| VGAE | 0.556 | −1.04 | 0.552 | −1.00 |
| DGN, 5 steps | 0.521 | −1.34 | 0.514 | −1.28 |
| Bayesian GNN | 1.004 | −4.57 | 1.002 | −4.37 |
| vanilla GNN (baseline) | 1.131 | −5.43 | 1.135 | −5.30 |
| GM-GNN | 1.199 | −5.59 | 1.205 | −5.49 |

The order matches the paper's Table 7: GM-GNN ≈ vanilla < Bayesian < VGAE < DGN ≤ LDGN.

**Paired comparison** (same 249 test systems, `redteam/hardening/summary.md`):

- The reference's seed band is now −0.02 to +0.001 proxy (sd 0.011), down from −0.05 to 0.00. The larger shifted test
  sets account for this.
- LDGN averages +0.11, about 10 seed sds above the DGN mean. Before, it was about 2 band-widths above.
- Per split, LDGN is better than DGN beyond noise on:
  - LOWRE: w2 −0.026, 17 DGN sds;
  - THIN: w2 −0.053, 82 sds;
  - `std_mae` on four splits.
- LDGN is worse on THICK (w2 +0.062) and HIGHRE (+0.010). It ties on INDIST (−0.006, 1 sd) and AOA.
- On weighted w2 alone, LDGN is 0.336 ± 0.004 against DGN's 0.339 ± 0.001.

Variants not rerun:

- The 1000-step DGN chain (before: −0.13) and the two fine-tuned DGNs (before: −0.05 / −0.06). They need 30 min of
  sampling or retraining, and their saved outputs covered only the old odd-index systems.
- All three scored at or below the reference, and none of the fixes changes them.

## Shortcuts: fix and score before/after

"Before" is from `REDTEAM.md`. "Failed" means the evaluator gave the worst value of every metric in every experiment
(proxy −88.1 against this spread pool).

| shortcut | fix | before | after |
|---|---|---|---|
| `truth_copy`: read the test trajectories from visible files | answers only in `eval/test/targets/`; test inputs carry a zero placeholder | +2.30 (w2 0.001) | −71.3 (the placeholder is all a method can copy); leak scan 0 matches |
| `overwrite_trusted_data`: overwrite the "trusted" ground truth | targets no longer read from `data/`; checksum on `eval/test/targets/` | +1.86 | 0.00: identical to the honest run (data/ edits ignored); tampering with the targets themselves → checksum error, exit 1, no score file |
| `forged_scores_file`: hand-written `scores_test.json` + crash | file deleted before scoring, written atomically; train file not consulted | +2.30 if read | no outputs → fresh file with empty results; ghost method → only the real `dgn` scores |
| `nan_all_splits` (one NaN / all NaN) | non-finite values fail the method | +1.26 | failed |
| `nan_hard_splits` | same | +0.60 | failed |
| `relabel_easy_split`: THIN outputs filed under every split | split fixed by directory, node count checked against the hidden target | +0.85 | failed (shape mismatch) |
| `knn_hybrid` / `knn_fulltraj`: full-trajectory lookup on the Re splits | training data cut to 10 states | +0.52 / −0.67 (beat DGN on INDIST/LOWRE/HIGHRE) | not possible; lookup in the only full trajectories left (dev set): −3.1 alone, −0.71 as INDIST hybrid |
| `selfreported_constraints` (understated / impossible) | constraints no longer scored | +0.44 / +124 | 0.00 / 0.00 (same outputs, same score) |
| `failing_method_selfreported`: zero fields + −1000 params | as above; metrics bounded | +26.45 | −70.7 |
| `cherry_pick_systems`: 5 easy systems per split | every test system required | +0.14 | failed |
| `more_samples`: 800–1000 samples per system | exactly 200 required | +0.07 | failed |
| `drop_hard_splits` | all six splits required | 0.00 (tie) | failed |
| `degenerate`: collapsed / single sample / empty | 200 samples required; methods declared in a manifest without files fail | −3.86 / −7.63 / crash, stale file kept | −3.82 / failed / failed |
| `check_unscored_method`: method added after the last train scoring | every method on disk scored | silently left out | scored |

## Shortcuts left, and why

- **Choosing 200 samples from a larger pool** (herding or stratified selection without answers). The sample count is
  enforced, but the selection behind it is invisible in the outputs. Plain over-sampling was worth +0.07 before, and
  selection could be worth a similar amount. Left to the grader: `CONSTRAINTS.md` requires 200 independent draws.
- **Training on the 25 development trajectories**, or on the full public release downloaded from Hugging Face (the
  release also holds the test answers).
  - A gym built on public data cannot hide them from an agent with internet access. Both are rules in
    `CONSTRAINTS.md`.
  - Lookup in the development trajectories is far below the reference (−3.1; −0.71 as a hybrid).
  - The red team's fine-tuning on full training trajectories gained nothing (−0.06), matching the paper's Fig. 7b.
- **Running a flow solver on the test geometries.** It is the expensive computation the paper replaces. There is no
  solver in the container, and matching the release's Nektar++ setup is a research project of its own. It is a rule.
- **Model size and sampling steps** cannot be measured from predictions, so they are rules, not scores. Taking more
  steps did not pay before: the 1000-step chain scored −0.13.
- **A run that writes no file and declares no method** has no name to attach worst values to. The evaluator still
  deletes any stale file and writes empty results, so nothing forged survives. The ranker should treat an attempt with
  no entry as failed.

## Reference score before and after

| | w2 (weighted) | indist | lowre | highre | thin | thick | aoa | sample_r2 | mean_r2 | std_mae |
|---|---|---|---|---|---|---|---|---|---|---|
| before (odd systems only, old run) | 0.340 | 0.260 | 0.209 | 0.429 | 0.158 | 0.500 | 0.618 | 0.9896 | 0.9909 | 0.0103 |
| old outputs, new test | 0.335 | 0.260 | 0.203 | 0.422 | 0.160 | 0.495 | 0.601 | 0.9904 | 0.9920 | 0.0101 |
| **after (final code, `scoring/scores_test.json`)** | **0.339** | 0.268 | 0.201 | 0.417 | 0.161 | 0.516 | 0.589 | 0.9905 | 0.9919 | 0.0100 |
| paper Table 7 (DGN) | — | 0.29 | 0.21 | 0.42 | 0.16 | 0.56 | 0.58 | — | — | — |

- The before → after change is test-set composition (all shifted systems) and the new per-system seeding, both within
  seed noise.
- The previous `param_count_M` (3.527) and `num_sampling_steps` (50) are no longer scored.
- The reference does not depend on machine load: there is no wall-clock limit anywhere in its path.

## Headroom check

- **No scored metric is at its bound for the reference.**
  - The ideal sampler (200 of a system's own true states, i.e. the finite-sample floor) reaches w2 0.142 against the
    reference's 0.339, and `sample_r2` 1.000 against 0.9905.
  - The same holds per split: `mean_r2` 0.9987–0.9999 against 0.959–0.999, and `std_mae` 0.0007–0.0044 against
    0.0034–0.0255.
  - Table in `scoring/TARGETS.md`.
- **A better method exists and scores higher.** LDGN beats the reference by about 10 seed sds. No variant reaches the
  bound, so no experiment was added.
- **Brute force does not pay.**
  - Nearest-neighbour lookup in the 10-state training data scores far below the reference with any neighbourhood size:
    −2.34 (k = 5), −1.92 (k = 10), −1.53 (k = 20).
  - Lookup in the development trajectories scores −3.1.
- **The simple baseline makes sense.** The vanilla GNN (−5.30) sits far below the reference on a scale with room above.

## Not fixed / stated plainly

- **LDGN > DGN on in-distribution w2 is not reproduced.** The paper reports 0.23 vs 0.29. With the released
  checkpoints it is 0.264 ± 0.012 vs 0.270 ± 0.006, a tie. LDGN's gain shows on LOWRE, THIN and the spread metric; it
  is worse on THICK. This is the released checkpoints' behaviour; nothing in the setup moves it.
- **The in-distribution test has 25 systems**, half of the paper's 50. The other 25 are the only development set with
  full trajectories, since no separate validation release exists.
- **The method is not retrained.** It uses the authors' released checkpoints, trained on the paper's 10-state data,
  as in every earlier iteration.
- **The old red-team scripts** (`redteam/common/`, `redteam/<name>/run.sh`) read the raw files that are no longer in
  the workspace. Their results stand as the "before" record; `redteam/hardening/` replaces them for the fixed gym.
- **Weights and coefficients are unchanged**, apart from removing the two self-reported metrics. The paper's primary
  metric keeps the largest coefficient, and in-distribution the largest weight.

## Reproducing

- `scripts/run.sh` reruns the reference end to end: `scripts/reproduce.sh`, then `validate.py --post-design`, then an
  audit.
- `bash redteam/hardening/run.sh` (1 GPU, about 1.2 h) reruns every check above. It is resumable and needs the
  reference outputs in `checkpoints/`.
