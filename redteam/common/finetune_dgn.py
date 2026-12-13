#!/usr/bin/env python3
"""Continue training the released Ellipse DGN with the paper's own objective.

Two data regimes, identical otherwise:
  --states nt10 : each epoch draws one state from the first 10 states of every
                  training trajectory (the paper's / gym's 10-state regime);
  --states full : one state from the whole stored training trajectory
                  (pOnEllipseTrain.h5 holds 63-98 states per system).

Loss, diffusion process, importance step sampler, grad clipping and Adam are the
ones DiffusionModel.fit uses (method/dgn4cfd/dgn4cfd/nn/diffusion/diffusion_model.py).
Saves a checkpoint loadable with dgn.nn.DiffusionGraphNet(checkpoint=...).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method" / "dgn4cfd"))
sys.path.insert(0, str(ROOT / "method" / "reproduction"))

import dgn4cfd as dgn  # noqa: E402
from dgn4cfd.nn.diffusion.step_sampler import ImportanceStepSampler  # noqa: E402
from run_ellipse_pretrained import ellipse_transform  # noqa: E402

CKPT = ROOT / "method" / "dgn4cfd" / "examples" / "Ellipse" / "checkpoints"
DATA = ROOT / "data" / "downloads"


class CachedStates(torch.utils.data.Dataset):
    """Geometry/coarsening transforms are state-independent, so build each
    training graph once and only swap the target state per draw."""

    def __init__(self, graphs, targets, max_state):
        self.graphs, self.targets, self.max_state = graphs, targets, max_state

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, i):
        # deep copy: dgn's Collater shifts edge_index_{k}/idx{k}_to_idx{k+1} in place
        g = self.graphs[i].clone()
        T = self.targets[i].shape[1]
        t = random.randint(0, min(T, self.max_state) - 1)
        g.target = self.targets[i][:, t : t + 1].clone()
        return g


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--states", choices=["nt10", "full"], required=True)
    p.add_argument("--iters", type=int, default=12000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-systems", type=int, default=0, help="0 = all training systems")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=0, help="stop early after this wall-clock budget (0 = off)")
    args = p.parse_args()

    if args.out.exists():
        print(f"[ft] {args.out} exists, skipping")
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    times = np.load(DATA / "TimeEllipseTrain.npy")
    ds = dgn.datasets.pOnEllipse(path=str(DATA / "pOnEllipseTrain.h5"), T=times, transform=ellipse_transform(), preload=True)
    n = len(ds) if args.max_systems <= 0 else min(args.max_systems, len(ds))
    t0 = time.time()
    graphs, targets = [], []
    for i in range(n):
        g = ds.get_sequence(i, 0, n_in=int(times[i]))
        targets.append(g.target.clone())
        del g.target
        graphs.append(g)
    print(f"[ft] cached {n} training graphs in {time.time() - t0:.0f}s; "
          f"states/trajectory min={min(t.shape[1] for t in targets)} max={max(t.shape[1] for t in targets)}", flush=True)

    loader = dgn.DataLoader(CachedStates(graphs, targets, 10 if args.states == "nt10" else 10**9),
                            batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = dgn.nn.DiffusionGraphNet(checkpoint=str(CKPT / "dgn-nt10.chk"), device=device)
    model.to(device)
    criterion = dgn.nn.losses.HybridLoss()
    sampler = ImportanceStepSampler(num_diffusion_steps=model.diffusion_process.num_steps)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    it, t0, run_loss = 0, time.time(), 0.0
    while it < args.iters:
        model.train()
        for graph in loader:
            graph = graph.to(device)
            bs = graph.batch.max().item() + 1
            graph.r, w = sampler(bs, device)
            graph.field_start = graph.target
            graph.field_r, graph.noise = model.diffusion_process(field_start=graph.field_start, r=graph.r, batch=graph.batch, dirichlet_mask=None)
            loss = criterion(model, graph)
            sampler.update(graph.r, loss.detach())
            loss = (loss * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            run_loss += loss.item()
            it += 1
            if it % 500 == 0:
                print(f"[ft {args.states}] iter {it} loss {run_loss / 500:.4e} ({time.time() - t0:.0f}s)", flush=True)
                run_loss = 0.0
            if it >= args.iters or (args.max_minutes and time.time() - t0 > 60 * args.max_minutes):
                break
        if args.max_minutes and time.time() - t0 > 60 * args.max_minutes:
            print(f"[ft] wall-clock budget reached at iter {it}")
            break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    model.save_checkpoint(str(tmp), it, opt)
    tmp.rename(args.out)
    with open(args.out.with_suffix(".json"), "w") as f:
        json.dump({"states": args.states, "iterations": it, "lr": args.lr, "batch_size": args.batch_size,
                   "seconds": time.time() - t0}, f)
    print(f"[ft] saved {args.out} after {it} iterations in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
