# Overview

The paper proposes Diffusion Graph Networks: graph-based diffusion models
(DGN, and LDGN, a latent-space variant) that learn the distribution of fluid
simulation states on irregular meshes from short trajectories. The core claim
is that these models recover full equilibrium distributions better than
deterministic or simple probabilistic GNN baselines, even when each training
trajectory is far too short to show its own distribution.

The gym targets the paper's Ellipse surface-pressure benchmark. It uses the
official implementation and released checkpoints, and the public Hugging Face
data reduced to the paper's protocol: training simulations carry 10 states,
and test simulations carry their conditioning inputs only. A hidden test scores
the in-distribution split plus the LOWRE, HIGHRE, THIN, THICK and AOA shifted
splits.
