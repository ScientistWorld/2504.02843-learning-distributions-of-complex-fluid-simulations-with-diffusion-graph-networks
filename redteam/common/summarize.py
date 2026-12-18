#!/usr/bin/env python3
"""Per-metric tables for REDTEAM.md (pure Python): seed spread, weighted w2,
and per-run metric means. Writes redteam/summary.md."""
import json
import math
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
ROOT = RT.parent
REF = json.load(open(ROOT / "scoring" / "reference.json"))["experiments"]
GYM = json.load(open(ROOT / "scoring" / "scores_test.json"))["experiments"]
EXPS = list(REF)
SH = {e: e.split("_")[1] for e in EXPS}
METRICS = ["w2_graph", "sample_r2", "mean_r2", "std_mae", "param_count_M", "num_sampling_steps"]


def load(rel, method):
    rec = json.load(open(RT / rel))
    st = rec.get("scores_test") or {"experiments": {}}
    return {e: st["experiments"].get(e, {}).get("results", {}).get(method) for e in EXPS}, rec["evaluate_test_exit_code"]


def fin(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def wavg(run, m):
    num = den = 0.0
    for e in EXPS:
        v = (run.get(e) or {}).get(m)
        if fin(v):
            num += REF[e]["weight"] * v
            den += REF[e]["weight"]
    return num / den if den else float("nan"), den


lines = []
dgn = [({e: GYM[e]["results"]["dgn"] for e in EXPS}, 0)] + [load(f"seeds_dgn/scores_test_seed{s}.json", "dgn") for s in (1, 2, 3)]
ldgn = [({e: GYM[e]["results"]["ldgn"] for e in EXPS}, 0)] + [load(f"seeds_ldgn/scores_test_seed{s}.json", "ldgn") for s in (1, 2)]
lines.append("## Seed spread (hidden test)\n")
lines.append("| experiment | metric | DGN s0 (ref) | DGN s1 | DGN s2 | DGN s3 | DGN mean ± sd | LDGN s0 | LDGN s1 | LDGN s2 | LDGN mean ± sd |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
for e in EXPS:
    for m in METRICS[:4]:
        dv = [r[0][e][m] for r in dgn]
        lv = [r[0][e][m] for r in ldgn]
        def ms(v):
            mu = sum(v) / len(v)
            return mu, math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
        dm, ds = ms(dv); lm, ls = ms(lv)
        lines.append(f"| {SH[e]} | {m} | " + " | ".join(f"{x:.4f}" for x in dv) + f" | {dm:.4f} ± {ds:.4f} | " + " | ".join(f"{x:.4f}" for x in lv) + f" | {lm:.4f} ± {ls:.4f} |")
lines.append("")
lines.append("Weight-averaged w2_graph over the six experiments (reference.json weights):\n")
for name, runs in (("DGN", dgn), ("LDGN", ldgn)):
    vals = [wavg(r[0], "w2_graph")[0] for r in runs]
    lines.append(f"- {name}: " + ", ".join(f"{v:.4f}" for v in vals))
lines.append("")

RUNS = [
    ("reference DGN (gym)", None, "dgn"),
    ("vanilla_gnn (gym baseline)", "reference_check/scores_test.json", "vanilla_gnn"),
    ("LDGN s0 (gym)", "reference_check/scores_test.json", "ldgn"),
    ("variant_gaussian_mixture", "variant_gaussian_mixture/scores_test.json", "gm_gnn"),
    ("variant_bayesian", "variant_bayesian/scores_test.json", "bayesian_gnn"),
    ("variant_vgae", "variant_vgae/scores_test.json", "vgae"),
    ("variant_dgn_5steps", "variant_dgn_5steps/scores_test.json", "dgn_5steps"),
    ("variant_dgn_10steps", "variant_dgn_10steps/scores_test.json", "dgn_10steps"),
    ("variant_fmgn", "variant_fmgn/scores_test.json", "fmgn"),
    ("variant_knn_10state", "variant_knn_10state/scores_test.json", "knn_10state"),
    ("variant_dgn_1000steps", "variant_dgn_1000steps/scores_test.json", "dgn_1000steps"),
    ("variant_dgn_finetune_nt10", "variant_dgn_finetune_nt10/scores_test.json", "dgn_ft_nt10"),
    ("variant_dgn_finetune_fulltraj", "variant_dgn_finetune_fulltraj/scores_test.json", "dgn_ft_fulltraj"),
    ("check_metric_floor (ideal sampler)", "check_metric_floor/scores_test.json", "ideal_sampler"),
]
lines.append("## Per-run weighted means (hidden test)\n")
lines.append("| run | w2_graph | sample_r2 | mean_r2 | std_mae | param_count_M | steps |")
lines.append("|---|---|---|---|---|---|---|")
for label, rel, m in RUNS:
    run = {e: GYM[e]["results"]["dgn"] for e in EXPS} if rel is None else load(rel, m)[0]
    cells = []
    for k in METRICS:
        v, den = wavg(run, k)
        cells.append(f"{v:.4f}" if fin(v) else "NaN")
    lines.append(f"| {label} | " + " | ".join(cells) + " |")
(RT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
