# Constraints

Enforced by the evaluator (violations score as failed, worst value everywhere):

- Predictions for every scored system of all six splits, exactly 200 samples per
  system, finite values with |value| <= 100 (scaled pressure), one field, node
  order of the input file.

Rules of the benchmark, checked by the grader. They are not scored because they
cannot be measured from the predictions:

- **Short-trajectory regime.** Train only on `data/ellipse/pOnEllipseTrain_nt10.h5`
  (10 states per simulation). The development trajectories
  (`pOnEllipseInDist_dev.h5`) are for evaluation and model selection only, not
  for training or for lookup. Do not fetch the full trajectories of the public
  Ellipse release, or any test answers, from anywhere.
- **No simulation of the test cases.** Do not run a flow solver on the test
  geometries. The task is to replace those simulations.
- **Model size.** At most 4M trainable parameters in total, counting every
  network used to produce the samples. The paper's models have about 3.5M.
- **Sampling budget.** At most 50 iterative denoising or integration steps per
  sample, the paper's setting. Draw the 200 samples independently, without
  selecting them from a larger pool and without post-hoc reweighting.
- **No per-split tuning on test data.** Choices may use the development set
  only. The test inputs are only to be run through the method.
