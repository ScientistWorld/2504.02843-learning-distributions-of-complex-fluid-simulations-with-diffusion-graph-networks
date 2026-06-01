# Overview

This paper proposes Diffusion Graph Networks for learning distributions of
fluid simulation states on irregular meshes from short trajectories. The core
claim is that graph diffusion models recover full equilibrium distributions
better than deterministic or simple probabilistic GNN baselines.

The packaged reproduction targets the paper's Ellipse pressure benchmark and
adds an EllipseFlow in-distribution path using the official implementation,
released checkpoints, local Hugging Face data, and a separate evaluator for
sample accuracy and graph-wise Wasserstein distance. The validated Ellipse
scope covers the full in-distribution split plus the LOWRE, HIGHRE, THIN,
THICK, and AOA shifted test splits.
