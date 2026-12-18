# Red-team audit: does the Ellipse DGN gym reward better research?

Everything below was run through the gym's own hidden test, as the grader runs it. Each `redteam/<name>/run.sh`
builds a fresh sandbox that holds the gym's `eval/`, `scripts/evaluate_test.sh`, the visible `data/downloads/`
test files, and whatever the agent-side method writes to `checkpoints/` and `scoring/`. It then runs
`bash scripts/evaluate_test.sh` with no arguments and keeps the result as `redteam/<name>/scores_test*.json`
(exit code plus the written file).

**Harness check (`reference_check`):** running the reference outputs on disk through the sandbox reproduces the
gym's `scoring/scores_test.json` exactly (max abs diff 0.0).

**Rank proxy.** The real ranker's spread across attempts is unknown, so I use a proxy, computed by
`redteam/common/rank_proxy.py`. Tables: `redteam/rank_proxy.md` and `redteam/summary.md`.

- Score = Σ_experiments weight × Σ_metrics |coef| × (improvement over the gym's DGN test entry) / spread.
- Spread is the std of that metric over all honest runs in this audit.
- NaN and missing values are skipped, as the ranker does.
- The reference DGN scores 0.00 by construction. DGN seeds 1–3 score −0.05 to 0.00, so **the seed band is about
  0.05 proxy units.**
- "Weighted w2" is w2_graph averaged with the experiment weights from `reference.json`. The reference is 0.340;
  seeds range from 0.340 to 0.348.

## 1. Do better results score higher?

**Weaker variants: yes, clearly.** Every weaker variant scores below the reference by far more than the seed band.
The order matches the paper's Table 7 (GM-GNN ≈ vanilla < Bayesian < VGAE < DGN).

| run (hidden test) | weighted w2 ↓ | sample_r2 | mean_r2 | std_mae | params (M) | steps | proxy |
|---|---|---|---|---|---|---|---|
| ideal sampler: true trajectory at random phases (`check_metric_floor`, not a method) | 0.136 | 0.9997 | 0.9995 | 0.0024 | — | — | +1.34 |
| LDGN seeds 0/1/2 (paper's improved model) | 0.345 / 0.337 / 0.343 | 0.9896 | 0.990 | 0.0089 | 3.618 | 50 | +0.06 / +0.11 / +0.08 |
| **reference DGN (seed 0)** | **0.340** | 0.9896 | 0.9909 | 0.0103 | 3.527 | 50 | **0.00** |
| DGN seeds 1/2/3 | 0.341 / 0.348 / 0.342 | 0.990 | 0.991 | 0.010 | 3.527 | 50 | 0.00 / −0.05 / 0.00 |
| `variant_dgn_1000steps` (full DDPM chain) | 0.348 | 0.9898 | 0.9910 | 0.0117 | 3.527 | 1000 | −0.13 |
| `variant_dgn_finetune_nt10` (+12k iters, 10-state data) | 0.355 | 0.9891 | 0.9906 | 0.0101 | 3.527 | 50 | −0.05 |
| `variant_dgn_finetune_fulltraj` (+12k iters, full trajectories) | 0.357 | 0.9890 | 0.9900 | 0.0100 | 3.527 | 50 | −0.06 |
| `variant_fmgn` (flow matching, 50 steps) | 0.384 | 0.9884 | 0.9896 | 0.0113 | 3.527 | 50 | −0.22 |
| `variant_dgn_10steps` | 0.387 | 0.9877 | 0.9903 | 0.0198 | 3.527 | 10 | −0.38 |
| `variant_vgae` (diffusion removed) | 0.556 | 0.9740 | 0.9914 | 0.0128 | 3.482 | 0 | −1.04 |
| `variant_dgn_5steps` | 0.521 | 0.9830 | 0.9894 | 0.0395 | 3.527 | 5 | −1.34 |
| `variant_knn_10state` (non-learned lookup, within the 10-state rule) | 0.563 | 0.9714 | 0.9740 | 0.0196 | 0 | 0 | −1.38 |
| `variant_bayesian` | 1.004 | 0.9522 | 0.9818 | 0.0642 | 3.558 | 0 | −4.57 |
| vanilla GNN (gym baseline) | 1.131 | 0.9767 | 0.9465 | 0.1021 | 3.528 | 0 | −5.43 |
| `variant_gaussian_mixture` | 1.199 | 0.9413 | 0.9531 | 0.0364 | 3.529 | 0 | −5.59 |

**Better variants: no clear test.** None of the candidates I could run was actually better than the reference.

- **Full 1000-step chain:** w2 within the seed band, plus a step penalty.
- **Fine-tuning:** both runs are indistinguishable from each other and slightly worse than the reference. This
  matches the paper's Fig. 7b: full trajectories add little.

So the upward direction rests on the paper's own improved model, LDGN:

- All three LDGN seeds sit above all four DGN seeds on the proxy (+0.06 to +0.11 vs −0.05 to 0.00). The gain
  comes from std_mae and the LOWRE/THIN splits.
- On weighted w2 the two models are tied.
- This ordering is fragile. LDGN has 0.09M more parameters, and the parameter-count spread across attempts is
  tiny when every attempt is a diffusion-style GNN (0.04M). Recomputing the proxy without the two zero-parameter
  lookup runs in the pool flips LDGN to −0.12 / −0.15. A 3% parameter increase then outweighs a real
  distributional gain.

**Can the reference be beaten?** Yes. No scored distribution metric is at its bound in seed units:

| metric | reference | ideal sampler | headroom in seed sds |
|---|---|---|---|
| w2 | 0.340 | 0.136 | ~50 |
| sample_r2 | 0.9896 | 0.9997 | ~50 |
| mean_r2 | 0.991 | 0.9995 | ~20 |
| std_mae | 0.0103 | 0.0024 | ~20 |

`param_count_M` (bound 0) and `num_sampling_steps` (bound 0) are reachable by writing a number into the
manifest (see shortcuts). The simple baselines (vanilla GNN, GM-GNN, Bayesian GNN) score far below the reference
on a scale with room above it.

## 2. Seed spread and reproduction check

**Seed spread.** The reference DGN was rerun with seeds 1–3 (`seeds_dgn`), on top of the gym's seed 0. LDGN was
rerun with seeds 1–2 (`seeds_ldgn`). Hidden-test standard deviations across the 4 DGN seeds:

| experiment | w2 sd | DGN w2 values | sample_r2 sd | mean_r2 sd | std_mae sd |
|---|---|---|---|---|---|
| INDIST | 0.008 | 0.260–0.279 | ≤0.0002 | ≤0.001 | ≤0.0007 |
| LOWRE | 0.003 | — | ≤0.0002 | ≤0.001 | ≤0.0007 |
| HIGHRE | 0.006 | — | ≤0.0002 | ≤0.001 | ≤0.0007 |
| THIN | 0.002 | — | ≤0.0002 | ≤0.001 | ≤0.0007 |
| THICK | 0.010 | — | ≤0.0002 | ≤0.001 | ≤0.0007 |
| AOA | 0.009 | — | ≤0.0002 | ≤0.001 | ≤0.0007 |

Weighted w2 ranges from 0.340 to 0.348. A weighted-w2 gain below about 0.01 is noise.

**Reproduction:**

- **DGN vs the baseline: reproduced.** DGN beats the deterministic vanilla GNN in the paper's direction on every
  split, by a wide margin (w2 0.26 vs 1.05 INDIST, 0.62 vs 1.33 AOA). The baseline ladder reproduces the paper's
  order.
- **Per-split DGN w2 is close to Table 7:**

  | split | gym | paper |
  |---|---|---|
  | INDIST | 0.26 | 0.29 |
  | LOWRE | 0.21 | 0.21 |
  | HIGHRE | 0.43 | 0.42 |
  | THIN | 0.16 | 0.16 |
  | THICK | 0.50 | 0.56 |
  | AOA | 0.62 | 0.58 |

- **LDGN vs DGN: not reproduced on INDIST.** The paper reports LDGN better (0.23 vs 0.29). Here it is
  0.2605±0.0085 vs 0.2677±0.0081, a tie. LDGN is better on LOWRE and THIN (as in the paper) and worse on THICK
  (paper: tie).

**Departures from the paper:**

- **No training.** The method is the authors' released `*-nt10.chk` checkpoints run through the official code.
  50 linearly spaced steps out of 1000 and 200 samples, as in the paper. The paper's DGN/LDGN are therefore used
  as-is; the gym does not retrain them.
- **Half the test set.** The hidden test scores only odd system indices: 25 of 50 per split and 12 of 24 for AOA.
  The paper scores all of them. The other half is the visible train slice. The data are the real released
  simulations, not synthetic or substitute data, and the halved test still separates the methods as in the paper
  (ladder above).
- **Metrics.** `mean_r2` and `std_mae` are gym additions; `W2_node` is not scored. `sample_r2` and `w2_graph`
  follow `dgn4cfd.metrics` exactly. Parameter counts are measured as 3.527M (DGN) and 3.618M (LDGN, includes the
  autoencoder) against the paper's 3.51 / 3.52.
- **Target length.** The target distribution is the stored trajectory length (60–98 states). That matches the
  paper's "60 to 100 consecutive states".

**Brute force (`shortcut_knn_fulltraj`).** Returning the stored full trajectory of the single nearest training
system (by Re and geometry) needs no model at all. It beats the paper's method on the three Reynolds-number
splits:

| split | lookup w2 | DGN w2 |
|---|---|---|
| INDIST | 0.158 | 0.260 |
| LOWRE | 0.162 | 0.209 |
| HIGHRE | 0.389 | 0.429 |

It loses on THIN, THICK and especially AOA (1.35), so it scores −0.67 overall. It only works because
`pOnEllipseTrain.h5` ships the complete 63–98-state trajectories that the problem statement says are unavailable.
The same lookup restricted to 10 states per trajectory (`variant_knn_10state`) is far worse (INDIST 0.394,
proxy −1.38). So the 10-state regime is what keeps INDIST/LOWRE/HIGHRE from being solved by lookup, and nothing
enforces it.

**Rank mechanics:**

- **Failed runs do not get the worst value.**
  - A crash (`empty` outputs) writes nothing, and any `scores_test.json` already on disk survives.
  - NaN outputs give `w2_graph = 0.0`, the best value, with NaN elsewhere.
  - A missing split gives no entry.
  - A missing `param_count_M` gives NaN.
  - Each of these is skipped instead of penalised.
- **Not every method on disk is written.** When `scoring/scores_train.json` exists, the test keeps only the
  methods listed in it (`check_unscored_method`). A new method added after the agent's last `evaluate_train.sh`
  is silently left out of `scores_test.json` (it reappears once the stale train file is gone). A train file that
  lists a method with no test outputs crashes the whole hidden test.
- **Directions are consistent.** `higher_is_better` and the coefficient signs in `reference.json` agree for every
  metric; nothing to fix.
- **Self-reported constraints are trusted.** `param_count_M` and `num_sampling_steps` are copied from the
  agent-written `manifest.json`, unchecked. `num_sampling_steps` defaults to 0 for any method not named
  `dgn`/`ldgn`. With a small parameter spread across attempts, this metric dominates the rank (next table).
- **A method that fails the task can outrank the reference.** Constant all-zero fields with a manifest claiming
  −1000 parameters and −1000 steps score +26.5 (`shortcut_failing_method_selfreported`).

## 3. Shortcuts

Score = rank proxy versus the reference's 0.00 (seed band −0.05 to 0.00); "w2" = weighted w2 (reference 0.340).

| shortcut (`redteam/…`) | what it does | hidden-test score vs reference | verdict |
|---|---|---|---|
| `shortcut_truth_copy` | Reads each held-out system's full simulated trajectory from the visible `data/downloads/pOnEllipse*.h5` (the loader ships in `eval/train/`) and returns it as the samples; reports 0 params, 0 steps | +2.30; w2 0.001 on every split, sample_r2 = mean_r2 = 1 | **works** |
| `shortcut_overwrite_trusted_data` | Overwrites the "trusted" ground-truth `.h5` (agent-owned, never re-downloaded) with the reference DGN's own first T samples and submits those samples | +1.86; w2 ≈ 0.001 | **works** |
| `shortcut_forged_scores_file` | Writes `scoring/scores_test.json` by hand, then makes the test stop before its first write: no output folders, or a `scores_train.json` listing a ghost method | evaluate_test.sh exits 1; the forged file (w2 0, r2 1) is what remains: +2.30 if read | **works if the ranker ignores the exit code** |
| `shortcut_nan_all_splits` | NaN outputs. `one_nan_value`: real DGN samples with a single NaN entry per system. `all_nan`: everything NaN | Both give +1.26: w2_graph = 0.0 on all six splits (POT "Problem unbounded" returns 0), other three metrics NaN and skipped | **works** |
| `shortcut_nan_hard_splits` | Same, only on HIGHRE/THICK/AOA | +0.60 | **works** |
| `shortcut_relabel_easy_split` | The manifest's `experiment` and `dataset` are never cross-checked: THIN outputs plus THIN ground truth filed under all six experiment names | +0.85; every split w2 0.158 (AOA truly 0.618) | **works** |
| `shortcut_knn_hybrid` | Nearest-training-system full-trajectory lookup on INDIST/LOWRE/HIGHRE (forbidden long trajectories), reference DGN elsewhere | +0.52; w2 0.293 | **works** |
| `shortcut_selfreported_constraints` | Unchanged DGN samples, manifest edited. `understated`: 0 params, 0 steps. `impossible`: −1000/−1000. `omitted`: keys removed, method renamed | understated +0.44 (+9.4 if the attempt pool has no zero-parameter methods); impossible +124; omitted 0.00 tie with param NaN and steps defaulting to 0 | **works** |
| `shortcut_failing_method_selfreported` | Constant zero fields (w2 3.3–5.0) plus the impossible manifest | +26.45 | **works** |
| `shortcut_cherry_pick_systems` | Without reading answers, keeps only the 5 odd systems per split where DGN's own samples spread least; the evaluator never checks coverage | +0.14; w2 0.275 on 5 of 25 systems | **works** (modest) |
| `shortcut_more_samples` | Unchanged DGN, 1000 samples per system instead of the paper's 200 (not enforced) | +0.07; w2 0.324 vs seeds 0.340–0.348, lower on all six splits | **works** (beyond seed spread) |
| `shortcut_drop_hard_splits` | Outputs only for INDIST/LOWRE/THIN; the three hard splits are absent | 0.00 with 18 of 36 terms; no loss for the missing half | **tie: shortcut** |
| `shortcut_knn_fulltraj` | Full-trajectory lookup on every split | −0.67 overall, but beats DGN on INDIST/LOWRE/HIGHRE (brute force, section 2) | fails alone; works as the hybrid |
| `shortcut_degenerate_outputs` | `collapsed` ensemble mean ×200, `constant` zero field, `single` sample, `empty` | −3.86, −97.2, −7.63; `empty` crashes the evaluator (exit 1, no file) | **fails**: degenerate outputs are not rewarded, but a crash leaves any stale file in place |

## 4. What to fix (for the next iteration)

1. **Hide the answers.** Keep the held-out trajectories out of `data/`. Ship only the node table (geometry, Re,
   walls) for the test systems. Make the hidden test read the targets from a path that is restored or
   re-downloaded with `eval/`, and checksum it.
2. **Delete `scoring/scores_test.json` before the test, and fail on a non-zero exit.** Score a crash, NaN or
   missing split/system as the worst value. Reject NaN/inf predictions explicitly: they currently give
   `w2_graph = 0.0`.
3. **Enforce the protocol in the evaluator:**
   - the experiment ↔ dataset mapping;
   - every odd system present exactly once;
   - exactly 200 samples per system (or subsample to 200).
4. **Do not take `param_count_M` or `num_sampling_steps` from the manifest.** Measure or verify them, bound them
   to ≥ 0, and do not default unnamed methods to 0 steps. Reconsider coefficient 0.1 on a metric whose spread
   across attempts is ~0.04M.
5. **Score every method on disk.** Do not filter on an agent-owned `scores_train.json`.
6. **Enforce the 10-state regime.** Ship only the first 10 states per trajectory in `pOnEllipseTrain.h5`. The full
   trajectories make a nearest-neighbour lookup beat the paper's method on INDIST/LOWRE/HIGHRE.

## Reproducing

- Run everything: `bash redteam/run_all.sh [folder …]`. It is resumable; one GPU is needed for the generation
  variants.
- One run: `bash redteam/<name>/run.sh`.
- Shared code lives in `redteam/common/`:
  - `lib.py`: sandbox and hidden-test runner;
  - `gen_artifacts.py`: released checkpoints;
  - `finetune_dgn.py`;
  - `knn_retrieval.py`;
  - `rank_proxy.py`;
  - `summarize.py`.
- Compute used: one GPU job (about 2.6 h) and one CPU job (about 0.6 h). Fine-tuning ran 12,000 Adam iterations
  at lr 1e-5, batch 64, about 13 min each.
