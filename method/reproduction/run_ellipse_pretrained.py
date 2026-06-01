#!/usr/bin/env python3
"""Run released DGN4CFD Ellipse checkpoints and save method-agnostic artifacts.

This is a thin wrapper around the paper authors' implementation. It keeps the
paper method in method/dgn4cfd and writes arrays that eval/ can score without
importing method code.
"""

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
        "data": "pOnEllipseInDist.h5",
        "time": "TimeEllipseInDist.npy",
        "experiment": "ellipse_indist_distribution",
        "label": "pOnEllipseInDist",
    },
    "lowre": {
        "data": "pOnEllipseLowRe.h5",
        "time": "TimeEllipseLowRe.npy",
        "experiment": "ellipse_lowre_distribution",
        "label": "pOnEllipseLowRe",
    },
    "highre": {
        "data": "pOnEllipseHighRe.h5",
        "time": "TimeEllipseHighRe.npy",
        "experiment": "ellipse_highre_distribution",
        "label": "pOnEllipseHighRe",
    },
    "thin": {
        "data": "pOnEllipseThin.h5",
        "time": "TimeEllipseThin.npy",
        "experiment": "ellipse_thin_distribution",
        "label": "pOnEllipseThin",
    },
    "thick": {
        "data": "pOnEllipseThick.h5",
        "time": "TimeEllipseThick.npy",
        "experiment": "ellipse_thick_distribution",
        "label": "pOnEllipseThick",
    },
    "aoa": {
        "data": "pOnEllipseAoA10.h5",
        "time": "TimeEllipseAoA10.npy",
        "experiment": "ellipse_aoa_distribution",
        "label": "pOnEllipseAoA10",
    },
}


class Compose:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, graph):
        for transform in self.transforms:
            graph = transform(graph)
        return graph


def ellipse_transform() -> Compose:
    return Compose(
        [
            dgn.transforms.MeshEllipse(),
            dgn.transforms.ScaleEdgeAttr(0.02),
            dgn.transforms.EdgeCondFreeStreamProjection(),
            dgn.transforms.ScaleAttr("target", vmin=-1.05, vmax=0.84),
            dgn.transforms.ScaleAttr("glob", vmin=500, vmax=1000),
            dgn.transforms.ScaleAttr("loc", vmin=2, vmax=3.5),
            dgn.transforms.MeshCoarsening(
                num_scales=4,
                rel_pos_scaling=[0.02, 0.06, 0.15, 0.3],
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
    parser.add_argument("--checkpoint-dir", type=Path, default=UPSTREAM / "examples" / "Ellipse" / "checkpoints")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "checkpoints" / "ellipse_pretrained")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="indist")
    parser.add_argument("--methods", nargs="+", default=["dgn", "vanilla_gnn"])
    parser.add_argument("--num-systems", type=int, default=1)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--denoising-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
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
        raise FileNotFoundError("Run scripts/download.sh before running the method.")
    if not args.checkpoint_dir.exists():
        raise FileNotFoundError("Released checkpoints are missing; run scripts/download.sh.")

    times = np.load(time_file)
    dataset = dgn.datasets.pOnEllipse(
        path=str(data_file),
        T=times,
        transform=ellipse_transform(),
        preload=True,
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
        "sampling_steps": args.denoising_steps,
        "denoising_steps": args.denoising_steps,
        "methods": {},
    }

    graphs = [
        dataset.get_sequence(idx, n_in=int(times[idx]))
        for idx in indices
    ]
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
            target = graph.target.detach().cpu().numpy().astype(np.float32)
            if method_name in {"dgn", "ldgn"}:
                samples = model.sample_n(
                    args.num_samples,
                    graph,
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
