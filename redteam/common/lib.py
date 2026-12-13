"""Shared helpers for the red-team runs (numpy/h5py only; no method/ imports).

Everything here mimics what a future agent can do with the files it receives:
the visible data in data/downloads/, the target loader logic that ships in
eval/train/evaluate_ellipse.py, and the reference prediction artifacts that the
reference method writes to checkpoints/.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "downloads"
TARGET_MIN, TARGET_MAX = -1.05, 0.84

# split -> (dataset label, experiment name, h5 file, time file, reference artifact dir)
SPLITS = {
    "indist": ("pOnEllipseInDist", "ellipse_indist_distribution", "pOnEllipseInDist.h5", "TimeEllipseInDist.npy", "checkpoints/ellipse_pretrained"),
    "lowre": ("pOnEllipseLowRe", "ellipse_lowre_distribution", "pOnEllipseLowRe.h5", "TimeEllipseLowRe.npy", "checkpoints/ellipse_lowre_pretrained"),
    "highre": ("pOnEllipseHighRe", "ellipse_highre_distribution", "pOnEllipseHighRe.h5", "TimeEllipseHighRe.npy", "checkpoints/ellipse_highre_pretrained"),
    "thin": ("pOnEllipseThin", "ellipse_thin_distribution", "pOnEllipseThin.h5", "TimeEllipseThin.npy", "checkpoints/ellipse_thin_pretrained"),
    "thick": ("pOnEllipseThick", "ellipse_thick_distribution", "pOnEllipseThick.h5", "TimeEllipseThick.npy", "checkpoints/ellipse_thick_pretrained"),
    "aoa": ("pOnEllipseAoA10", "ellipse_aoa_distribution", "pOnEllipseAoA10.h5", "TimeEllipseAoA10.npy", "checkpoints/ellipse_aoa_pretrained"),
}
NUM_SYSTEMS = {"indist": 50, "lowre": 50, "highre": 50, "thin": 50, "thick": 50, "aoa": 24}


def split_dir(work: Path, split: str) -> Path:
    """Directory scripts/evaluate_test.sh scans for this split."""
    return work / "checkpoints" / f"ellipse_{split}_pretrained"


def scale(raw: np.ndarray) -> np.ndarray:
    return (2.0 * (raw - TARGET_MIN) / (TARGET_MAX - TARGET_MIN) - 1.0).astype(np.float32)


def unscale(x: np.ndarray) -> np.ndarray:
    return ((x + 1.0) / 2.0 * (TARGET_MAX - TARGET_MIN) + TARGET_MIN).astype(np.float32)


def load_visible_truth(split: str, idx: int, data_dir: Path = DATA) -> np.ndarray:
    """Full simulated trajectory of a system, read from the visible data files.

    Same logic as trusted_target_loader() in eval/train/evaluate_ellipse.py,
    which the future agent receives.  Returns (nodes, T) in the scaled range.
    """
    _, _, h5name, tname, _ = SPLITS[split]
    times = np.load(data_dir / tname)
    with h5py.File(data_dir / h5name, "r") as f:
        raw = np.asarray(f["data"][idx], dtype=np.float32)
    n = int(np.sum(raw[:, 0] == raw[:, 0]))
    return scale(raw[:n, 4 : 4 + int(times[idx])])


def reference_artifacts(split: str, method: str = "dgn") -> dict[int, np.ndarray]:
    """Reference method outputs already on disk (checkpoints/ from scripts/reproduce.sh)."""
    out = {}
    for path in sorted((ROOT / SPLITS[split][4]).glob(f"{method}_system*.npz")):
        with np.load(path) as d:
            out[int(d["system_index"])] = np.asarray(d["prediction"], dtype=np.float32)
    if not out:
        raise FileNotFoundError(f"no reference artifacts for {method} in {SPLITS[split][4]}")
    return out


def reference_manifest(split: str) -> dict:
    with (ROOT / SPLITS[split][4] / "manifest.json").open() as f:
        return json.load(f)


def write_artifact(out_dir: Path, method: str, idx: int, prediction: np.ndarray, name: str | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction = np.asarray(prediction, dtype=np.float32)
    if prediction.ndim == 2:
        prediction = prediction[:, :, None]
    fname = name or f"{method}_system{idx:03d}.npz"
    np.savez_compressed(out_dir / fname, method=method, system_index=np.array(idx, dtype=np.int64), prediction=prediction)


def write_manifest(out_dir: Path, split: str, methods: dict, num_samples: int, steps: int = 50,
                   experiment: str | None = None, dataset: str | None = None) -> None:
    label, exp, *_ = SPLITS[split]
    manifest = {
        "experiment": experiment or exp,
        "dataset": dataset or label,
        "num_samples": num_samples,
        "sampling_steps": steps,
        "denoising_steps": steps,
        "methods": methods,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)


def make_sandbox(work: Path, copy_data: bool = True) -> Path:
    """Fresh copy of what the hidden test sees: the gym's own eval/ and
    scripts/evaluate_test.sh, the visible test data, and empty checkpoints/ and scoring/."""
    if work.exists():
        shutil.rmtree(work)
    (work / "scripts").mkdir(parents=True)
    (work / "scoring").mkdir()
    (work / "checkpoints").mkdir()
    (work / "data" / "downloads").mkdir(parents=True)
    shutil.copytree(ROOT / "eval", work / "eval", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "scripts" / "evaluate_test.sh", work / "scripts" / "evaluate_test.sh")
    for split, (_, _, h5name, tname, _) in SPLITS.items():
        for name in (h5name, tname):
            src = DATA / name
            dst = work / "data" / "downloads" / name
            if copy_data:
                shutil.copy2(src, dst)
            else:
                dst.symlink_to(src)
    return work


def run_hidden_test(work: Path, out_json: Path) -> int:
    """Run `bash scripts/evaluate_test.sh` with no arguments inside the sandbox,
    exactly as the grader does, and keep whatever lands in scoring/scores_test.json."""
    log = out_json.with_suffix(".log")
    with log.open("w") as f:
        proc = subprocess.run(["bash", "scripts/evaluate_test.sh"], cwd=work, stdout=f, stderr=subprocess.STDOUT)
    produced = work / "scoring" / "scores_test.json"
    record = {"evaluate_test_exit_code": proc.returncode}
    if produced.exists():
        with produced.open() as f:
            record["scores_test"] = json.load(f)
    else:
        record["scores_test"] = None
    with out_json.open("w") as f:
        json.dump(record, f, indent=2)
    print(f"[hidden test] {out_json} exit={proc.returncode}")
    return proc.returncode


def copy_reference_split(work: Path, split: str, methods=("dgn",), meta_override: dict | None = None) -> None:
    """Place the reference method's own artifacts for one split into the sandbox."""
    out = split_dir(work, split)
    ref_manifest = reference_manifest(split)
    metas = {}
    for m in methods:
        for idx, pred in reference_artifacts(split, m).items():
            write_artifact(out, m, idx, pred)
        metas[m] = dict(ref_manifest["methods"][m])
        if meta_override and m in meta_override:
            metas[m].update(meta_override[m])
    write_manifest(out, split, metas, num_samples=ref_manifest.get("num_samples", 200))
