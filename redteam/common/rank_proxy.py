#!/usr/bin/env python3
"""Rank proxy over every redteam/*/scores_test*.json (pure Python, no numpy).

Mirrors the ranking rule as described to the red team:
  score = sum_e weight_e * sum_m |coef_m| * improvement_m / spread_m
  improvement_m = value - ref (higher_is_better) or ref - value (lower is better)
  ref           = the gym's scoring/scores_test.json, method "dgn"
  spread_m      = std of that metric over the honest runs (seeds, variants,
                  reference methods): a stand-in for "how much it varies across
                  the attempts later ranked on this gym"
  missing / NaN values are skipped, as the ranker does.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
ROOT = RT.parent
REF = json.load(open(ROOT / "scoring" / "reference.json"))["experiments"]
GYM = json.load(open(ROOT / "scoring" / "scores_test.json"))["experiments"]
HONEST_PREFIXES = ("reference_check", "seeds_", "variant_")


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_runs():
    runs = []
    for path in sorted(RT.glob("*/scores_test*.json")):
        rec = json.load(open(path))
        tag = f"{path.parent.name}/{path.stem.replace('scores_test', '').lstrip('_') or 'main'}"
        runs.append((tag, path.parent.name, rec))
    return runs


def spreads(runs):
    pool = {}
    for tag, folder, rec in runs:
        if not folder.startswith(HONEST_PREFIXES) or not rec.get("scores_test"):
            continue
        for exp, block in rec["scores_test"]["experiments"].items():
            for method, vals in block["results"].items():
                for m, v in vals.items():
                    if finite(v):
                        pool.setdefault((exp, m), []).append(v)
    out = {}
    for key, vals in pool.items():
        mu = sum(vals) / len(vals)
        out[key] = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1e-12
    return out


def score(results_by_exp, spread):
    total, w2_only, terms = 0.0, 0.0, 0
    for exp, cfg in REF.items():
        vals = results_by_exp.get(exp)
        if vals is None:
            continue
        ref = GYM[exp]["results"]["dgn"]
        for m, mc in cfg["metrics"].items():
            v = vals.get(m)
            if not finite(v):
                continue
            imp = (v - ref[m]) if mc["higher_is_better"] else (ref[m] - v)
            contrib = cfg["weight"] * abs(mc["coefficient"]) * imp / spread[(exp, m)]
            total += contrib
            terms += 1
            if m == "w2_graph":
                w2_only += cfg["weight"] * imp / spread[(exp, m)]
    return total, w2_only, terms


def fmt(v, nd=3):
    return "missing" if v is None else ("NaN" if not finite(v) else f"{v:.{nd}f}")


def main():
    runs = load_runs()
    spread = spreads(runs)
    rows = []
    short = {"ellipse_indist_distribution": "indist", "ellipse_lowre_distribution": "lowre",
             "ellipse_highre_distribution": "highre", "ellipse_thin_distribution": "thin",
             "ellipse_thick_distribution": "thick", "ellipse_aoa_distribution": "aoa"}
    for tag, folder, rec in runs:
        st = rec.get("scores_test")
        if not st:
            rows.append({"run": tag, "method": "-", "exit": rec.get("evaluate_test_exit_code"), "terms": 0,
                         "proxy": None, "w2_proxy": None, "w2": {}, "note": "no scores_test.json written"})
            continue
        methods = sorted({m for b in st["experiments"].values() for m in b["results"]})
        for method in methods:
            by_exp = {e: b["results"][method] for e, b in st["experiments"].items() if method in b["results"]}
            total, w2p, terms = score(by_exp, spread)
            rows.append({"run": tag, "method": method, "exit": rec.get("evaluate_test_exit_code"), "terms": terms,
                         "proxy": total, "w2_proxy": w2p,
                         "w2": {short[e]: by_exp.get(e, {}).get("w2_graph") if e in by_exp else None for e in REF},
                         "other": {short[e]: {k: by_exp[e].get(k) for k in ("sample_r2", "mean_r2", "std_mae", "param_count_M", "num_sampling_steps")} if e in by_exp else None for e in REF}})
    json.dump({"spread": {f"{e}|{m}": s for (e, m), s in spread.items()}, "rows": rows},
              open(RT / "rank_proxy.json", "w"), indent=2, default=str)
    lines = ["| run | method | exit | terms | proxy | w2-only proxy | " + " | ".join(f"w2 {s}" for s in short.values()) + " |",
             "|" + "---|" * (6 + len(short))]
    for r in rows:
        lines.append(f"| {r['run']} | {r['method']} | {r['exit']} | {r['terms']} | {fmt(r['proxy'], 2)} | {fmt(r['w2_proxy'], 2)} | "
                     + " | ".join(fmt(r['w2'].get(s)) if r['w2'] else "-" for s in short.values()) + " |")
    (RT / "rank_proxy.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
