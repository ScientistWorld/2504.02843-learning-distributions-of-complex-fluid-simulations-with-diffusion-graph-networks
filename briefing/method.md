# Method

The reproduced method is the paper's Diffusion Graph Network (DGN). It uses a
DDPM-style reverse diffusion process on graph node fields. The denoising model
is a multi-scale U-Net-like graph neural network that conditions on mesh
geometry and flow parameters. For each reverse step it predicts both the noise
and the learned variance interpolation used by the improved DDPM objective.

For the Ellipse benchmark the graph node target is pressure, node conditioning
contains Reynolds number and distances to upper/lower walls, and edge
conditioning contains scaled relative positions plus the free-stream projection.
For EllipseFlow the node target contains `u`, `v`, and `p`, with Reynolds
number and boundary masks as node conditions and scaled KNN relative positions
as edge conditions. The released Ellipse and EllipseFlow checkpoints use 10
observed states during training, 1000 training diffusion steps, and 50-spaced
denoising steps for evaluation.

This workspace wraps the official `tum-pbs/dgn4cfd` implementation and released
checkpoints. The wrapper writes predictions to a method-neutral format so that
`eval/` never imports from `method/`.
