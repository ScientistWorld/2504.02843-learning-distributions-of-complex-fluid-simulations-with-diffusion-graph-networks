#!/usr/bin/env python3
"""Seed / paired-comparison summary of the hardening re-check (pure Python).

Writes redteam/hardening/summary.md: per-experiment means and standard
deviations of the reference DGN (seeds 0-3) and the paper's LDGN (seeds 0-2),
their paired differences on the same test systems, and the rank-proxy values.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
EXPS = ["ellipse_indist_distribution", "ellipse_lowre_distribution", "ellipse_highre_distribution",
        "ellipse_thin_distribution", "ellipse_thick_distribution", "ellipse_aoa_distribution"]
METRICS = ["w2_graph", "sample_r2", "mean_r2", "std_mae"]
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]


def results(tag, method):
    path = RES / f"{tag}.json"
    if not path.exists():
        return None
    st = json.loads(path.read_text()).get("scores_test")
    if not st:
        return None
    return {e: st["experiments"][e]["results"].get(method) for e in EXPS}


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
    return mu, sd


def main():
    dgn = [r for r in [results("reference_check", "dgn")] + [results(f"seed_dgn_{s}", "dgn") for s in (1, 2, 3)] if r]
    ldgn = [r for r in [results("reference_check", "ldgn")] + [results(f"seed_ldgn_{s}", "ldgn") for s in (1, 2)] if r]
    lines = ["# Hardening re-check: seed spread and paired comparison (hidden test)", "",
             f"DGN runs: {len(dgn)} (seed 0 = the gym's reference), LDGN runs: {len(ldgn)}.", "",
             "| experiment | metric | DGN mean ± sd | LDGN mean ± sd | LDGN − DGN | difference / DGN sd |",
             "|---|---|---|---|---|---|"]
    for e in EXPS:
        for m in METRICS:
            d_mu, d_sd = ms([r[e][m] for r in dgn if r[e]])
            l_mu, l_sd = ms([r[e][m] for r in ldgn if r[e]])
            if d_mu is None or l_mu is None:
                continue
            diff = l_mu - d_mu
            ratio = diff / d_sd if d_sd else float("nan")
            lines.append(f"| {e.replace('ellipse_', '').replace('_distribution', '')} | {m} | {d_mu:.4f} ± {d_sd:.4f} | "
                         f"{l_mu:.4f} ± {l_sd:.4f} | {diff:+.4f} | {ratio:+.1f} |")
    w = {e: REF[e]["weight"] for e in EXPS}
    lines += ["", "Weighted (experiment weights) w2_graph per run:", ""]
    for name, runs in (("DGN", dgn), ("LDGN", ldgn)):
        vals = [sum(w[e] * r[e]["w2_graph"] for e in EXPS) for r in runs]
        lines.append(f"- {name}: " + ", ".join(f"{v:.4f}" for v in vals))
    proxy = json.loads((HERE / "rank_proxy.json").read_text())["rows"] if (HERE / "rank_proxy.json").exists() else []
    lines += ["", "Rank proxy (reference DGN seed 0 = 0 by construction):", ""]
    for r in proxy:
        if r["run"].startswith(("reference_check", "seed_")):
            lines.append(f"- {r['run']} / {r['method']}: {r['proxy']:+.3f}" if r["proxy"] is not None else f"- {r['run']}: -")
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
