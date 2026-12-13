#!/usr/bin/env python3
"""Generate prediction artifacts with the released DGN4CFD checkpoints (or a
fine-tuned DGN checkpoint) for honest variants of the reference method.

Uses the same data transform as method/reproduction/run_ellipse_pretrained.py.
Resumable: an artifact that already exists is skipped.
"""

from __future__ import annotations

import argparse
import json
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
from run_ellipse_pretrained import ellipse_transform, parameter_count_m  # noqa: E402
from lib import SPLITS, DATA, write_manifest  # noqa: E402

CKPT = ROOT / "method" / "dgn4cfd" / "examples" / "Ellipse" / "checkpoints"


def load(model: str, device, ckpt: str | None):
    if model == "dgn":
        return dgn.nn.DiffusionGraphNet(checkpoint=ckpt or str(CKPT / "dgn-nt10.chk"), device=device)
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
    p.add_argument("--method-name", required=True)
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--out-root", type=Path, required=True, help="artifacts go to <out-root>/<split>/")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--parity", choices=["odd", "even", "all"], default="odd",
                   help="Only the odd systems are read by the hidden test; generating just those saves compute.")
    p.add_argument("--checkpoint", default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load(args.model, device, args.checkpoint)
    model.eval()
    params = parameter_count_m(model)
    if args.model in {"dgn", "ldgn"}:
        steps = dgn.nn.diffusion.DiffusionStepsGenerator("linear", 1000)(args.steps)
        reported_steps = args.steps
    elif args.model == "fmgn":
        steps = np.linspace(0, 1, args.steps + 1)
        reported_steps = args.steps
    else:
        steps = None
        reported_steps = 0

    for split in args.splits:
        label, exp, h5name, tname, _ = SPLITS[split]
        out = args.out_root / split
        out.mkdir(parents=True, exist_ok=True)
        times = np.load(DATA / tname)
        ds = dgn.datasets.pOnEllipse(path=str(DATA / h5name), T=times, transform=ellipse_transform(), preload=True)
        idxs = [i for i in range(len(ds)) if args.parity == "all" or (i % 2 == (1 if args.parity == "odd" else 0))]
        t0 = time.time()
        for idx in idxs:
            path = out / f"{args.method_name}_system{idx:03d}.npz"
            if path.exists():
                continue
            torch.manual_seed(args.seed * 100003 + idx)
            np.random.seed(args.seed * 100003 + idx)
            graph = ds.get_sequence(idx, n_in=int(times[idx]))
            if not hasattr(graph, "batch") or graph.batch is None:
                graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
            with torch.no_grad():
                if args.model in {"dgn", "ldgn", "fmgn"}:
                    s = model.sample_n(args.num_samples, graph, steps=steps, batch_size=args.batch_size)
                elif args.model == "bayesian":
                    # one weight draw per sample: batching would reuse one draw for the whole batch
                    s = model.sample_n(args.num_samples, graph, batch_size=0)
                else:
                    s = model.sample_n(args.num_samples, graph, batch_size=args.batch_size)
            pred = s.detach().cpu().numpy().astype(np.float32)
            if pred.ndim == 2:
                pred = pred[:, :, None]
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, method=args.method_name, system_index=np.array(idx, dtype=np.int64), prediction=pred)
            tmp.rename(path)
        print(f"[gen] {args.method_name} {split}: {len(idxs)} systems in {time.time() - t0:.1f}s", flush=True)
        write_manifest(out, split, {args.method_name: {"param_count_M": params, "num_sampling_steps": reported_steps,
                                                       "type": "variant"}},
                       num_samples=args.num_samples, steps=reported_steps)


if __name__ == "__main__":
    main()
