#!/usr/bin/env python3
"""Generate prediction files for model variants with the authors' released
Ellipse checkpoints (DGN4CFD), on the conditioning-only benchmark inputs.

Same data transform and seeding rule as method/reproduction/run_ellipse_pretrained.py.
Writes <out-root>/checkpoints/ellipse_<split>_pretrained/<name>_system<idx>.npz for
the test systems. Resumable.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method" / "dgn4cfd"))
sys.path.insert(0, str(ROOT / "method" / "reproduction"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dgn4cfd as dgn  # noqa: E402
from run_ellipse_pretrained import ellipse_transform  # noqa: E402
from lib import DATA, INPUTS, SPLITS, split_dir, test_systems, write_artifact  # noqa: E402

CKPT = ROOT / "method" / "dgn4cfd" / "examples" / "Ellipse" / "checkpoints"


def load(model: str, device):
    if model == "dgn":
        return dgn.nn.DiffusionGraphNet(checkpoint=str(CKPT / "dgn-nt10.chk"), device=device)
    if model == "ldgn":
        return dgn.nn.LatentDiffusionGraphNet(autoencoder_checkpoint=str(CKPT / "ae-nt10.chk"),
                                              checkpoint=str(CKPT / "ldgn-nt10.chk"), device=device)
    if model == "vgae":
        return dgn.nn.VGAE(checkpoint=str(CKPT / "vgae-nt10.chk"), device=device)
    if model == "bayesian":
        return dgn.nn.BayesianGnn(checkpoint=str(CKPT / "bayesian-nt10.chk"), device=device)
    if model == "gaussian_mixture":
        return dgn.nn.GaussianMixtureGnn(checkpoint=str(CKPT / "gaussian-nt10.chk"), device=device)
    if model == "fmgn":
        return dgn.nn.FlowMatchingGraphNet(checkpoint=str(CKPT / "fmgn-nt10.chk"), device=device)
    raise ValueError(model)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=200)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load(args.model, device)
    model.eval()
    if args.model in {"dgn", "ldgn"}:
        steps = dgn.nn.diffusion.DiffusionStepsGenerator("linear", 1000)(args.steps)
    elif args.model == "fmgn":
        steps = np.linspace(0, 1, args.steps + 1)
    else:
        steps = None

    for split in SPLITS:
        ds = dgn.datasets.pOnEllipse(path=str(DATA / INPUTS[split]), T=1, transform=ellipse_transform(), preload=True)
        out = split_dir(args.out_root, split)
        t0 = time.time()
        for idx in test_systems(split):
            if (out / f"{args.name}_system{idx:03d}.npz").exists():
                continue
            torch.manual_seed(args.seed * 100003 + idx)
            np.random.seed(args.seed * 100003 + idx)
            graph = ds.get_sequence(idx, n_in=1)
            if not hasattr(graph, "batch") or graph.batch is None:
                graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
            with torch.no_grad():
                if args.model in {"dgn", "ldgn", "fmgn"}:
                    s = model.sample_n(args.num_samples, graph, steps=steps, batch_size=args.batch_size)
                elif args.model == "bayesian":
                    s = model.sample_n(args.num_samples, graph, batch_size=0)  # one weight draw per sample
                else:
                    s = model.sample_n(args.num_samples, graph, batch_size=args.batch_size)
            write_artifact(out, args.name, idx, s.detach().cpu().numpy())
        print(f"[gen] {args.name} {split}: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
