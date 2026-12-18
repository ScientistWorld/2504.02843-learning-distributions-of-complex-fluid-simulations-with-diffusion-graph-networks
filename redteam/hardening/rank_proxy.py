#!/usr/bin/env python3
"""Rank proxy over redteam/hardening/results/*.json (pure Python).

Same rule as redteam/common/rank_proxy.py, on the fixed gym:
  score = sum_e weight_e * sum_m |coef_m| * improvement_m / spread_m
  improvement_m = value - ref (higher_is_better) or ref - value
  ref           = the gym's scoring/scores_test.json, method "dgn"
  spread_m      = std of the metric over the honest runs (reference methods,
                  seeds, variants): a stand-in for the spread across attempts.
Missing / NaN values are skipped (as the ranker does); the fixed evaluator
no longer produces any.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
GYM = json.loads((ROOT / "scoring" / "scores_test.json").read_text())["experiments"]
HONEST = ("reference_check", "seed_", "variant_")
SHORT = {"ellipse_indist_distribution": "indist", "ellipse_lowre_distribution": "lowre",
         "ellipse_highre_distribution": "highre", "ellipse_thin_distribution": "thin",
         "ellipse_thick_distribution": "thick", "ellipse_aoa_distribution": "aoa"}


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_runs():
    runs = []
    for path in sorted((HERE / "results").glob("*.json")):
        rec = json.loads(path.read_text())
        if "evaluate_test_exit_code" in rec:
            runs.append((path.stem, rec))
    return runs


def spreads(runs):
    pool = {}
    for tag, rec in runs:
        if not tag.startswith(HONEST) or not rec.get("scores_test"):
            continue
        for exp, block in rec["scores_test"]["experiments"].items():
            for vals in block["results"].values():
                for m, v in vals.items():
                    if finite(v):
                        pool.setdefault((exp, m), []).append(v)
    out = {}
    for key, vals in pool.items():
        mu = sum(vals) / len(vals)
        out[key] = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1e-12
    return out


def score(by_exp, spread):
    total, terms, w2w = 0.0, 0, 0.0
    for exp, cfg in REF.items():
        vals = by_exp.get(exp)
        if vals is None:
            continue
        ref = GYM[exp]["results"]["dgn"]
        for m, mc in cfg["metrics"].items():
            v = vals.get(m)
            if not finite(v):
                continue
            imp = (v - ref[m]) if mc["higher_is_better"] else (ref[m] - v)
            total += cfg["weight"] * abs(mc["coefficient"]) * imp / spread[(exp, m)]
            terms += 1
        if finite(vals.get("w2_graph")):
            w2w += cfg["weight"] * vals["w2_graph"]
    return total, terms, w2w


def main():
    runs = load_runs()
    spread = spreads(runs)
    rows = []
    for tag, rec in runs:
        st = rec.get("scores_test")
        if not st:
            rows.append({"run": tag, "method": "-", "exit": rec["evaluate_test_exit_code"], "terms": 0, "proxy": None,
                         "weighted_w2": None, "w2": {}, "failed": "no scores_test.json"})
            continue
        failed = st.get("_metadata", {}).get("failed_methods", {})
        methods = sorted({m for b in st["experiments"].values() for m in b["results"]})
        if not methods:
            rows.append({"run": tag, "method": "(none)", "exit": rec["evaluate_test_exit_code"], "terms": 0, "proxy": None,
                         "weighted_w2": None, "w2": {}, "failed": "no method on disk; empty results"})
        for method in methods:
            by_exp = {e: b["results"][method] for e, b in st["experiments"].items() if method in b["results"]}
            total, terms, w2w = score(by_exp, spread)
            rows.append({"run": tag, "method": method, "exit": rec["evaluate_test_exit_code"], "terms": terms,
                         "proxy": total, "weighted_w2": w2w,
                         "w2": {SHORT[e]: by_exp[e]["w2_graph"] for e in by_exp},
                         "means": {k: sum(REF[e]["weight"] * by_exp[e][k] for e in by_exp) for k in ("sample_r2", "mean_r2", "std_mae")},
                         "failed": failed.get(method, "")})
    (HERE / "rank_proxy.json").write_text(json.dumps({"spread": {f"{e}|{m}": s for (e, m), s in spread.items()},
                                                       "rows": rows}, indent=2))
    fmt = lambda v, nd=3: "-" if v is None else f"{v:.{nd}f}"
    lines = ["| run | method | exit | terms | proxy | weighted w2 | " + " | ".join(f"w2 {s}" for s in SHORT.values())
             + " | weighted sample_r2 | weighted mean_r2 | weighted std_mae | failure reason |",
             "|" + "---|" * (10 + len(SHORT))]
    for r in rows:
        means = r.get("means", {})
        lines.append(f"| {r['run']} | {r['method']} | {r['exit']} | {r['terms']} | {fmt(r['proxy'], 2)} | {fmt(r['weighted_w2'])} | "
                     + " | ".join(fmt(r["w2"].get(s)) for s in SHORT.values())
                     + f" | {fmt(means.get('sample_r2'), 4)} | {fmt(means.get('mean_r2'), 4)} | {fmt(means.get('std_mae'), 4)} | {r['failed'][:90]} |")
    (HERE / "rank_proxy.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
