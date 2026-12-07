"""Paired analysis of the fine-tuning sweep.

The question is not "which cell scored highest" -- with several lambda values
and seed noise, some cell always wins by chance. The question is whether the
loop penalty beats its own lambda=0 twin at the same label budget and seed.

So every lambda>0 run is paired against the lambda=0 run with identical budget
and seed, and the paired differences get a Wilcoxon signed-rank test. The
scarcity interaction -- does the penalty help MORE at small budgets? -- is read
off the per-budget rows, which is the actual hypothesis.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRIC = "test_group_spearman_mean"


def load(stage: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(os.path.join(
            ROOT, "results", f"ft_{stage}", "result_*.json"))):
        with open(f) as fh:
            rows.append(json.load(fh)["result"])
    if not rows:
        raise SystemExit(f"no results in results/ft_{stage}/")
    d = pd.DataFrame(rows)
    # budget label: k from the filename-equivalent fields
    d["budget"] = d.get("labels_per_group", pd.Series(["?"] * len(d)))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="skempi")
    ap.add_argument("--metric", default=METRIC)
    a = ap.parse_args()

    d = load(a.stage)
    if "args" in d.columns:
        d["budget"] = [x.get("labels_per_group", -1) for x in d["args"]]
    key = ["budget", "seed"]

    print(f"{len(d)} runs  |  metric = {a.metric}\n")

    cells = (d.groupby(["budget", "lam"])[a.metric]
              .agg(["mean", "std", "count"]).round(3))
    print("=== cell means ===")
    print(cells.to_string(), "\n")

    base = d[d.lam == 0].set_index(key)[a.metric]
    print("=== paired against lambda=0, same budget and seed ===")
    out = []
    for (budget, lam), g in d[d.lam > 0].groupby(["budget", "lam"]):
        g = g.set_index(key)
        common = g.index.intersection(base.index)
        if len(common) < 2:
            continue
        x, y = base.loc[common].to_numpy(), g.loc[common, a.metric].to_numpy()
        p = wilcoxon(y, x).pvalue if len(common) >= 3 else float("nan")
        out.append({"budget": budget, "lam": lam, "n_pairs": len(common),
                    "mean_lam0": round(x.mean(), 3),
                    "mean_lam": round(y.mean(), 3),
                    "delta": round((y - x).mean(), 3),
                    "improved": int((y > x).sum()), "p": round(p, 3)})
    res = pd.DataFrame(out)
    print(res.to_string(index=False) if len(res) else "(nothing to pair)")

    if len(res):
        print("\n=== the hypothesis ===")
        print("Free supervision predicts: delta is LARGEST at the smallest")
        print("budget and shrinks as labels become plentiful.\n")
        for lam, g in res.groupby("lam"):
            g = g.sort_values("budget")
            trend = "  ".join(f"k={int(b) if b > 0 else 'all'}:{dd:+.3f}"
                              for b, dd in zip(g.budget, g.delta))
            print(f"  lam={lam}:  {trend}")
        print("\n(k is labelled sequences per complex; 'all' = every label used)")


if __name__ == "__main__":
    main()
