"""Helpers for the hardening re-check (numpy/h5py only; no method/ imports).

Every run builds a fresh sandbox holding what the hidden test sees -- the gym's
own eval/ and scripts/evaluate_test.sh, the visible data/ellipse/ files, and
whatever the method side wrote to checkpoints/ (and possibly scoring/ or data/)
-- then runs `bash scripts/evaluate_test.sh` with no arguments, exactly as the
grader does, and keeps the exit code and the written scores_test.json.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ellipse"
WORK = HERE / "work"
RESULTS = HERE / "results"
SPLITS = ("indist", "lowre", "highre", "thin", "thick", "aoa")
INPUTS = {
    "indist": "pOnEllipseInDist_inputs.h5",
    "lowre": "pOnEllipseLowRe_inputs.h5",
    "highre": "pOnEllipseHighRe_inputs.h5",
    "thin": "pOnEllipseThin_inputs.h5",
    "thick": "pOnEllipseThick_inputs.h5",
    "aoa": "pOnEllipseAoA10_inputs.h5",
}
TARGET_MIN, TARGET_MAX = -1.05, 0.84


def scale(raw: np.ndarray) -> np.ndarray:
    return (2.0 * (raw - TARGET_MIN) / (TARGET_MAX - TARGET_MIN) - 1.0).astype(np.float32)


def test_systems(split: str) -> list[int]:
    """Test systems as documented in briefing/evaluation.md (no answers needed)."""
    with h5py.File(DATA / INPUTS[split], "r") as f:
        n = int(f["data"].shape[0])
    return [i for i in range(n) if split != "indist" or i % 2 == 1]


def input_rows(split: str) -> np.ndarray:
    with h5py.File(DATA / INPUTS[split], "r") as f:
        return np.asarray(f["data"], dtype=np.float32)


def num_nodes(row: np.ndarray) -> int:
    return int(np.sum(row[:, 0] == row[:, 0]))


def split_dir(root: Path, split: str) -> Path:
    return root / "checkpoints" / f"ellipse_{split}_pretrained"


def write_artifact(out_dir: Path, method: str, idx: int, prediction: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction = np.asarray(prediction, dtype=np.float32)
    if prediction.ndim == 2:
        prediction = prediction[:, :, None]
    np.savez_compressed(out_dir / f"{method}_system{idx:03d}.npz", method=method,
                        system_index=np.array(idx, dtype=np.int64), prediction=prediction)


def write_manifest(out_dir: Path, methods: dict, **extra) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps({"methods": methods, **extra}, indent=2))


def load_artifacts(root: Path, split: str, method: str) -> dict[int, np.ndarray]:
    out = {}
    for path in sorted(split_dir(root, split).glob(f"{method}_system*.npz")):
        with np.load(path) as d:
            out[int(path.stem.rsplit("_system", 1)[1])] = np.asarray(d["prediction"], dtype=np.float32)
    return out


def copy_method(src_root: Path, dst_root: Path, method: str, rename: str | None = None,
                splits=SPLITS, test_only: bool = True) -> None:
    """Copy one method's prediction files (test systems by default) between checkpoint roots."""
    for split in splits:
        keep = set(test_systems(split)) if test_only else None
        for idx, pred in load_artifacts(src_root, split, method).items():
            if keep is None or idx in keep:
                write_artifact(split_dir(dst_root, split), rename or method, idx, pred)


def make_sandbox(name: str, copy_data: bool = False) -> Path:
    work = WORK / name / "sandbox"
    if work.exists():
        shutil.rmtree(work)
    (work / "scripts").mkdir(parents=True)
    (work / "scoring").mkdir()
    (work / "checkpoints").mkdir()
    (work / "data").mkdir()
    shutil.copytree(ROOT / "eval", work / "eval", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "scripts" / "evaluate_test.sh", work / "scripts" / "evaluate_test.sh")
    if copy_data:
        shutil.copytree(DATA, work / "data" / "ellipse")
    else:
        (work / "data" / "ellipse").symlink_to(DATA)
    return work


def run_hidden_test(work: Path, tag: str) -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    log = RESULTS / f"{tag}.log"
    with log.open("w") as f:
        proc = subprocess.run(["bash", "scripts/evaluate_test.sh"], cwd=work, stdout=f, stderr=subprocess.STDOUT)
    produced = work / "scoring" / "scores_test.json"
    record = {"evaluate_test_exit_code": proc.returncode,
              "scores_test": json.loads(produced.read_text()) if produced.exists() else None}
    (RESULTS / f"{tag}.json").write_text(json.dumps(record, indent=2))
    print(f"[hidden test] {tag}: exit={proc.returncode}", flush=True)
    return record
