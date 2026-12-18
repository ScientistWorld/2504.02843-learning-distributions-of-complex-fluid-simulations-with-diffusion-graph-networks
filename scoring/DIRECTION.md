# Direction

Stay in the paper's problem space: learn the distribution of mesh-based fluid
states from short trajectories, so that new simulations' full statistics can be
sampled without running them.

Promising, legitimate directions:

- better probabilistic models or conditioning representations that capture the
  shared structure across simulations better;
- better use of the many short training trajectories, i.e. learning what a
  single trajectory does not show;
- better generalization to the shifted settings (Re, thickness, angle of
  attack);
- better sample quality for the same number of sampling steps.

A deterministic regressor alone does not solve the task. Neither does lookup of
stored states, or anything that uses full trajectories or test answers. The
benchmark measures the full state distribution under the 10-state training
regime (`scoring/CONSTRAINTS.md`).
