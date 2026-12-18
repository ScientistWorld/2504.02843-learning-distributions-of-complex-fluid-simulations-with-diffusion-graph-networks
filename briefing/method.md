# Method

The reproduced method is the paper's Diffusion Graph Network (DGN). It uses a
DDPM-style reverse diffusion process on graph node fields. The denoising model
is a multi-scale, U-Net-like graph neural network that conditions on mesh
geometry and flow parameters. For each reverse step it predicts both the noise
and the learned variance interpolation used by the improved DDPM objective. The
paper's latent variant (LDGN) runs the same diffusion in the latent space of a
graph variational autoencoder and is scored alongside it.

For the Ellipse benchmark the graph node target is pressure. Node conditioning
holds the Reynolds number and the distances to the upper and lower walls. Edge
conditioning holds scaled relative positions plus the free-stream projection.
The released Ellipse checkpoints were trained on 10 observed states per
simulation with 1000 diffusion steps. Evaluation uses 50 evenly spaced
denoising steps and 200 samples per system.

This workspace wraps the official `tum-pbs/dgn4cfd` implementation and its
released checkpoints (`method/reproduction/run_ellipse_pretrained.py`,
`scripts/reproduce.sh`). The wrapper reads only the conditioning inputs in
`data/ellipse/*_inputs.h5`. It writes predictions in the method-neutral format
of `briefing/evaluation.md`, so `eval/` never imports from `method/`.
