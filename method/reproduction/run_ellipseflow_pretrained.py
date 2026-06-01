#!/usr/bin/env python3
"""Run released DGN4CFD EllipseFlow checkpoints and save neutral artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


WORKSPACE = Path(__file__).resolve().parents[2]
UPSTREAM = WORKSPACE / "method" / "dgn4cfd"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

import dgn4cfd as dgn  # noqa: E402


DATASETS = {
    "indist": {
        "data": "uvpAroundEllipseInDist.h5",
        "time": "TimeEllipseInDist.npy",
        "experiment": "ellipseflow_indist_distribution",
        "label": "uvpAroundEllipseInDist",
    },
}


class Compose:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, graph):
        for transform in self.transforms:
            graph = transform(graph)
        return graph


def ellipseflow_transform() -> Compose:
    return Compose(
        [
            dgn.transforms.ConnectKNN(6),
            dgn.transforms.ScaleEdgeAttr(0.15),
            dgn.transforms.ScaleNs({"u": (-1.8, 1.8), "v": (-1.8, 1.8), "p": (-3, 3), "Re": (500, 1000)}, format="uvp"),
            dgn.transforms.AddDirichletMask(3, [0, 1], dirichlet_boundary_id=[2, 4]),
            dgn.transforms.MeshCoarsening(
                num_scales=5,
                rel_pos_scaling=[0.15, 0.3, 0.6, 1.2, 2.4],
                scalar_rel_pos=True,
            ),
        ]
    )


def load_model(name: str, checkpoint_dir: Path, device: torch.device):
    checkpoint = str(checkpoint_dir / {
        "dgn": "dgn-nt10.chk",
        "ldgn": "ldgn-nt10.chk",
        "vanilla_gnn": "vanilla-nt10.chk",
    }[name])
    if name == "dgn":
        return dgn.nn.DiffusionGraphNet(checkpoint=checkpoint, device=device)
    if name == "ldgn":
        return dgn.nn.LatentDiffusionGraphNet(
            autoencoder_checkpoint=str(checkpoint_dir / "ae-nt10.chk"),
            checkpoint=checkpoint,
            device=device,
        )
    if name == "vanilla_gnn":
        return dgn.nn.VanillaGnn(checkpoint=checkpoint, device=device)
    raise ValueError(f"Unsupported method: {name}")


def parameter_count_m(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1_000_000


def choose_indices(total: int, requested: int) -> list[int]:
    if requested >= total:
        return list(range(total))
    return sorted(set(np.linspace(0, total - 1, requested, dtype=int).tolist()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=WORKSPACE / "data" / "downloads")
    parser.add_argument("--checkpoint-dir", type=Path, default=UPSTREAM / "examples" / "EllipseFlow" / "checkpoints")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "checkpoints" / "ellipseflow_indist_pretrained")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="indist")
    parser.add_argument("--methods", nargs="+", default=["dgn", "ldgn", "vanilla_gnn"])
    parser.add_argument("--num-systems", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--denoising-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--append", action="store_true", help="Keep existing artifacts in the output directory.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_cfg = DATASETS[args.dataset]
    data_file = args.data_dir / dataset_cfg["data"]
    time_file = args.data_dir / dataset_cfg["time"]
    if not data_file.exists() or not time_file.exists():
        raise FileNotFoundError("Run scripts/download.sh before running EllipseFlow.")
    if not args.checkpoint_dir.exists():
        raise FileNotFoundError("Released EllipseFlow checkpoints are missing; run scripts/download.sh.")

    times = np.load(time_file)
    dataset = dgn.datasets.uvpAroundEllipse(
        path=str(data_file),
        T=times,
        transform=ellipseflow_transform(),
        preload=False,
    )
    indices = choose_indices(len(dataset), args.num_systems)
    steps = dgn.nn.diffusion.DiffusionStepsGenerator("linear", 1000)(args.denoising_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.append:
        for stale_artifact in args.output_dir.glob("*_system*.npz"):
            stale_artifact.unlink()
        stale_manifest = args.output_dir / "manifest.json"
        if stale_manifest.exists():
            stale_manifest.unlink()

    metadata = {
        "experiment": dataset_cfg["experiment"],
        "dataset": dataset_cfg["label"],
        "system_indices": indices,
        "num_samples": args.num_samples,
        "denoising_steps": args.denoising_steps,
        "methods": {},
    }

    graphs = [dataset.get_sequence(idx, n_in=int(times[idx])) for idx in indices]
    for graph in graphs:
        if not hasattr(graph, "batch") or graph.batch is None:
            graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)

    for method_name in args.methods:
        model = load_model(method_name, args.checkpoint_dir, device)
        model.eval()
        metadata["methods"][method_name] = {
            "param_count_M": parameter_count_m(model),
            "type": "baseline" if method_name == "vanilla_gnn" else "proposed",
        }
        for local_i, (system_idx, graph) in enumerate(zip(indices, graphs)):
            target = graph.target.view(graph.num_nodes, -1, 3).detach().cpu().numpy().astype(np.float32)
            dirichlet_values = graph.target[:, :3].to(device)
            if method_name in {"dgn", "ldgn"}:
                samples = model.sample_n(
                    args.num_samples,
                    graph,
                    dirichlet_values=dirichlet_values,
                    steps=steps,
                    batch_size=args.batch_size,
                )
            else:
                graph_for_model = graph.to(device)
                pred = model(graph_for_model).detach().cpu()
                samples = pred.unsqueeze(1).repeat(1, args.num_samples, 1)

            out_path = args.output_dir / f"{method_name}_system{system_idx:03d}.npz"
            np.savez_compressed(
                out_path,
                method=method_name,
                system_index=np.array(system_idx, dtype=np.int64),
                prediction=samples.detach().cpu().numpy().astype(np.float32),
                target=target,
            )
            print(f"wrote {out_path} ({local_i + 1}/{len(indices)})")

    with (args.output_dir / "manifest.json").open("w") as f:
        json.dump(metadata, f, indent=2)
    print(f"wrote {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
