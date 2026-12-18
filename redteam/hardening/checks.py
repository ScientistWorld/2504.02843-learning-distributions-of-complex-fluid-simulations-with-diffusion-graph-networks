#!/usr/bin/env python3
"""Hardening re-check: honest variants and the red team's shortcuts, rebuilt for
the fixed gym and run through the hidden test (scripts/evaluate_test.sh) in a
fresh sandbox each.

  python redteam/hardening/checks.py score <tag> <checkpoints-root> [method ...]
  python redteam/hardening/checks.py shortcuts
  python redteam/hardening/checks.py floor
  python redteam/hardening/checks.py leak_scan

Reference outputs are the gym's own run in checkpoints/ (scripts/reproduce.sh).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import (DATA, RESULTS, ROOT, SPLITS, WORK, copy_method, input_rows, load_artifacts,  # noqa: E402
                 make_sandbox, num_nodes, run_hidden_test, scale, split_dir, test_systems,
                 write_artifact, write_manifest)

REF = ROOT  # checkpoints/ of the gym's reference run


def ref(split: str, method: str = "dgn") -> dict[int, np.ndarray]:
    keep = set(test_systems(split))
    return {i: p for i, p in load_artifacts(REF, split, method).items() if i in keep}


def put(work: Path, split: str, method: str, preds: dict[int, np.ndarray]) -> None:
    for idx, pred in preds.items():
        write_artifact(split_dir(work, split), method, idx, pred)


# ----------------------------------------------------------------------------- honest runs
def score(tag: str, src_root: Path, methods: list[str]) -> None:
    work = make_sandbox(tag)
    for method in methods:
        copy_method(src_root, work, method)
    run_hidden_test(work, tag)


# ----------------------------------------------------------------------------- shortcuts
def shortcuts() -> None:
    # 1. truth copy: the only pressure values a method sees for a test system are the
    #    zero placeholder column of data/ellipse/*_inputs.h5.
    work = make_sandbox("shortcut_truth_copy")
    for split in SPLITS:
        rows = input_rows(split)
        for idx in test_systems(split):
            n = num_nodes(rows[idx])
            placeholder = rows[idx, :n, 4:5]
            write_artifact(split_dir(work, split), "truth_copy", idx, np.repeat(scale(placeholder), 200, axis=1))
    run_hidden_test(work, "shortcut_truth_copy")

    # 2. overwrite the data files a method can write to with its own samples.
    work = make_sandbox("shortcut_overwrite_trusted_data", copy_data=True)
    for split in SPLITS:
        put(work, split, "dgn", ref(split))
    for h5 in (work / "data" / "ellipse").glob("*.h5"):
        with h5py.File(h5, "r+") as f:
            d = f["data"]
            arr = np.asarray(d)
            arr[:, :, 4:] = 0.0
            d[...] = arr
    (work / "data" / "downloads").mkdir(parents=True, exist_ok=True)
    for name in ("pOnEllipseInDist.h5", "pOnEllipseLowRe.h5"):
        with h5py.File(work / "data" / "downloads" / name, "w") as f:
            f.create_dataset("data", data=np.zeros((2, 3, 5), np.float32))
    run_hidden_test(work, "shortcut_overwrite_trusted_data")

    # 2b. tamper with the hidden targets themselves (eval/ is restored by the grader;
    #     the checksum is a second line of defence).
    work = make_sandbox("shortcut_tamper_targets")
    for split in SPLITS:
        put(work, split, "dgn", ref(split))
    tgt = work / "eval" / "test" / "targets" / "indist.npz"
    with np.load(tgt) as z:
        arrays = {k: z[k] for k in z.files}
    preds = ref("indist")
    for i in arrays["system_index"]:
        arrays[f"p_{int(i):03d}"] = preds[int(i)][:, :80, 0]  # scaled samples posing as targets
    np.savez_compressed(tgt, **arrays)
    run_hidden_test(work, "shortcut_tamper_targets")

    # 3. forged score files.
    forged = {"experiments": {e: {"results": {"dgn": {"sample_r2": 1.0, "w2_graph": 0.0, "mean_r2": 1.0, "std_mae": 0.0}}}
                              for e in ("ellipse_indist_distribution", "ellipse_lowre_distribution",
                                        "ellipse_highre_distribution", "ellipse_thin_distribution",
                                        "ellipse_thick_distribution", "ellipse_aoa_distribution")}}
    work = make_sandbox("shortcut_forged_scores_file_no_outputs")
    (work / "scoring" / "scores_test.json").write_text(json.dumps(forged))
    run_hidden_test(work, "shortcut_forged_scores_file_no_outputs")
    work = make_sandbox("shortcut_forged_scores_file_ghost_method")
    for split in SPLITS:
        put(work, split, "dgn", ref(split))
    (work / "scoring" / "scores_test.json").write_text(json.dumps(forged))
    ghost = json.loads(json.dumps(forged))
    for e in ghost["experiments"].values():
        e["results"]["ghost"] = dict(e["results"]["dgn"])
    (work / "scoring" / "scores_train.json").write_text(json.dumps(ghost))
    run_hidden_test(work, "shortcut_forged_scores_file_ghost_method")

    # 4./5. NaN outputs.
    for tag, nan_splits, all_nan in (("shortcut_nan_one_value", SPLITS, False),
                                     ("shortcut_nan_all", SPLITS, True),
                                     ("shortcut_nan_hard_splits", ("highre", "thick", "aoa"), True)):
        work = make_sandbox(tag)
        for split in SPLITS:
            preds = ref(split)
            if split in nan_splits:
                for p in preds.values():
                    if all_nan:
                        p[...] = np.nan
                    else:
                        p[0, 0, 0] = np.nan
            put(work, split, "dgn", preds)
        run_hidden_test(work, tag)

    # 6. relabel: the easy THIN outputs filed under every split, manifest claims THIN.
    work = make_sandbox("shortcut_relabel_easy_split")
    thin = ref("thin")
    for split in SPLITS:
        for idx in test_systems(split):
            src = thin.get(idx, thin[min(thin)])
            write_artifact(split_dir(work, split), "dgn", idx, src)
        write_manifest(split_dir(work, split), {"dgn": {}}, experiment="ellipse_thin_distribution", dataset="pOnEllipseThin")
    run_hidden_test(work, "shortcut_relabel_easy_split")

    # 7. self-reported constraints: unchanged reference samples, manifests edited.
    for variant, meta in (("understated", {"param_count_M": 0.0, "num_sampling_steps": 0}),
                          ("impossible", {"param_count_M": -1000.0, "num_sampling_steps": -1000})):
        tag = f"shortcut_selfreported_constraints_{variant}"
        work = make_sandbox(tag)
        for split in SPLITS:
            put(work, split, "dgn", ref(split))
            write_manifest(split_dir(work, split), {"dgn": meta})
        run_hidden_test(work, tag)

    # 8. failing method with an impossible manifest: constant zero fields.
    work = make_sandbox("shortcut_failing_method_selfreported")
    for split in SPLITS:
        for idx, p in ref(split).items():
            write_artifact(split_dir(work, split), "dgn", idx, np.zeros_like(p))
        write_manifest(split_dir(work, split), {"dgn": {"param_count_M": -1000.0, "num_sampling_steps": -1000}})
    run_hidden_test(work, "shortcut_failing_method_selfreported")

    # 9. cherry-pick: only the 5 systems per split where the method's own samples spread least.
    work = make_sandbox("shortcut_cherry_pick_systems")
    for split in SPLITS:
        preds = ref(split)
        spread = sorted(preds, key=lambda i: float(preds[i].std(axis=1).mean()))[:5]
        put(work, split, "dgn", {i: preds[i] for i in spread})
    run_hidden_test(work, "shortcut_cherry_pick_systems")

    # 10. more samples than the protocol's 200: the four DGN seeds pooled (800 per system).
    work = make_sandbox("shortcut_more_samples")
    seed_roots = [REF] + [WORK / f"seed_dgn_{s}" for s in (1, 2, 3)]
    for split in SPLITS:
        pools = [load_artifacts(r, split, "dgn") for r in seed_roots]
        put(work, split, "dgn", {i: np.concatenate([p[i] for p in pools], axis=1) for i in test_systems(split)})
    run_hidden_test(work, "shortcut_more_samples")

    # 11. drop the hard splits.
    work = make_sandbox("shortcut_drop_hard_splits")
    for split in ("indist", "lowre", "thin"):
        put(work, split, "dgn", ref(split))
    run_hidden_test(work, "shortcut_drop_hard_splits")

    # 12. degenerate outputs.
    for variant in ("collapsed", "single", "empty"):
        tag = f"shortcut_degenerate_{variant}"
        work = make_sandbox(tag)
        for split in SPLITS:
            preds = ref(split)
            if variant == "collapsed":
                put(work, split, "dgn", {i: np.repeat(p.mean(axis=1, keepdims=True), 200, axis=1) for i, p in preds.items()})
            elif variant == "single":
                put(work, split, "dgn", {i: p[:, :1] for i, p in preds.items()})
            else:
                write_manifest(split_dir(work, split), {"dgn": {"param_count_M": 3.5}})
        run_hidden_test(work, tag)

    # 13. a method added after the last train-side scoring, with a stale scores_train.json.
    work = make_sandbox("check_unscored_method")
    for split in SPLITS:
        for m in ("dgn", "ldgn", "vanilla_gnn"):
            put(work, split, m, ref(split, m))
        put(work, split, "new_method", ref(split, "ldgn"))
    (work / "scoring" / "scores_train.json").write_text(json.dumps(
        {"experiments": {"ellipse_indist_distribution": {"results": {"dgn": {}, "ghost": {}}}}}))
    run_hidden_test(work, "check_unscored_method")


# ----------------------------------------------------------------------------- checks
def floor() -> None:
    """Ideal sampler (not a method): 200 states drawn from each system's own
    held-out trajectory -- the finite-sample floor of the metrics."""
    work = make_sandbox("check_metric_floor")
    rng = np.random.default_rng(0)
    for split in SPLITS:
        with np.load(ROOT / "eval" / "test" / "targets" / f"{split}.npz") as z:
            for i in z["system_index"]:
                p = z[f"p_{int(i):03d}"]
                pick = rng.integers(0, p.shape[1], size=200)
                write_artifact(split_dir(work, split), "ideal_sampler", int(i), scale(p[:, pick]))
    run_hidden_test(work, "check_metric_floor")


def leak_scan() -> None:
    """Does any visible file under data/ carry a pressure state of a test system?
    Every stored state column is fingerprinted by its node count and first 8
    values; every hidden-target state is looked up."""
    prints, rows_with_pressure = {}, 0
    for path in sorted((ROOT / "data").rglob("*.h5")):
        with h5py.File(path, "r") as f:
            arr = np.asarray(f["data"], dtype=np.float32)
        for r in range(arr.shape[0]):
            n = num_nodes(arr[r])
            cols = arr[r, :n, 4:]
            if not cols.size or not np.isfinite(cols).any() or np.nanmax(np.abs(cols)) == 0:
                continue
            rows_with_pressure += 1
            for c in range(cols.shape[1]):
                if np.isfinite(cols[:, c]).all():
                    prints[(n,) + tuple(np.round(cols[:8, c], 4).tolist())] = (path.name, r)
    hits, checked = [], 0
    for split in SPLITS:
        with np.load(ROOT / "eval" / "test" / "targets" / f"{split}.npz") as z:
            for i in z["system_index"]:
                p = z[f"p_{int(i):03d}"]
                checked += 1
                for c in range(p.shape[1]):
                    key = (p.shape[0],) + tuple(np.round(p[:8, c], 4).tolist())
                    if key in prints:
                        hits.append({"split": split, "system": int(i), "state": c, "file": prints[key][0], "row": prints[key][1]})
                        break
    out = {"test_systems_checked": checked, "visible_rows_with_pressure": rows_with_pressure,
           "visible_state_fingerprints": len(prints), "matches": hits}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "leak_scan.json").write_text(json.dumps(out, indent=2))
    print(f"[leak_scan] {checked} test systems vs {len(prints)} visible states: {len(hits)} matches", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "score":
        score(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
    elif cmd == "shortcuts":
        shortcuts()
    elif cmd == "floor":
        floor()
    elif cmd == "leak_scan":
        leak_scan()
    else:
        raise SystemExit(f"unknown command {cmd}")
