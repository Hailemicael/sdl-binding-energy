"""Paired analysis of the meta-learning sweep.

Four arms per cell, all on identical support sets and query pairs:

    meta       Reptile-learned head init -> adapt on k support labels
    ft         stage-1 fine-tuned init   -> adapt on the same k labels
    meta_noad  Reptile init, no adaptation
    ft_noad    fine-tuned init, no adaptation

Two questions, and they are different:

    does ADAPTING help?        ft      vs ft_noad      (and meta vs meta_noad)
    does META-LEARNING help?   meta    vs ft           (both adapted)

The second is the meta-learning claim. The first is the more basic one, and if
it fails there is nothing for meta-learning to exploit.

Both are tested per task with a Wilcoxon signed-rank test on the per-complex
Spearman values, which are paired by construction: the same complex, the same
support draw, the same query pairs. Cells are also aggregated per budget so
the scarcity interaction is visible -- the hypothesis is that adaptation helps
MORE when k is small.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(target):
    cells = []
    for f in sorted(glob.glob(os.path.join(
            ROOT, "results", f"meta_{target}", "result_*.json"))):
        with open(f) as fh:
            d = json.load(fh)
        a, r = d["args"], d["result"]
        if a.get("eval_split") != "test":
            continue                      # tuning runs never enter the table
        cells.append({"k": a["labels_per_group"], "seed": a["seed"],
                      "file": os.path.basename(f), "res": r})
    return cells


def paired(cells, arm_a, arm_b):
    """Concatenate per-task values across cells, keeping the pairing."""
    xa, xb = [], []
    for c in cells:
        r = c["res"]
        if arm_a not in r or arm_b not in r:
            continue
        pa, pb = r[arm_a]["pooled"], r[arm_b]["pooled"]
        if len(pa) != len(pb) or not pa:
            continue
        xa.extend(pa)
        xb.extend(pb)
    return np.array(xa), np.array(xb)


def line(label, xa, xb):
    if len(xa) < 3:
        print(f"  {label:<30} (too few paired tasks: {len(xa)})")
        return
    d = xa - xb
    try:
        p = wilcoxon(xa, xb).pvalue
    except ValueError:
        p = float("nan")
    star = " *" if p < 0.05 else ""
    print(f"  {label:<30} n={len(d):4d}  mean {xa.mean():+.3f} vs "
          f"{xb.mean():+.3f}   delta {d.mean():+.3f}   "
          f"improved {int((d > 0).sum())}/{len(d)}   p={p:.4f}{star}")


def cell_level(cells, arm_a, arm_b, label):
    """Paired test with the CELL as the unit, not the task.

    The task-level test treats 134 per-complex correlations as independent.
    They are not: the same complex recurs across budgets, the per-cell test
    splits overlap, and all tasks within a cell share one trained model. The
    honest unit of replication is the (budget, seed) cell, of which there are
    six, so this is the test we report as primary and the task-level one as
    descriptive.
    """
    xa, xb = [], []
    for c in cells:
        r = c["res"]
        if arm_a in r and arm_b in r:
            a_, b_ = r[arm_a]["pooled_mean"], r[arm_b]["pooled_mean"]
            if a_ == a_ and b_ == b_:
                xa.append(a_)
                xb.append(b_)
    xa, xb = np.array(xa), np.array(xb)
    if len(xa) < 3:
        print(f"  {label:<30} (only {len(xa)} cells)")
        return
    d = xa - xb
    try:
        p = wilcoxon(xa, xb).pvalue
    except ValueError:
        p = float("nan")
    print(f"  {label:<30} cells={len(d)}  mean {xa.mean():+.3f} vs "
          f"{xb.mean():+.3f}   delta {d.mean():+.3f}   "
          f"improved {int((d > 0).sum())}/{len(d)}   p={p:.4f}"
          f"{' *' if p < 0.05 else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="skempi", choices=["skempi", "hbd2"])
    a = ap.parse_args()

    cells = load(a.target)
    if not cells:
        raise SystemExit(f"no test-split results in results/meta_{a.target}/")
    print(f"target = {a.target}   {len(cells)} test cells "
          f"(k, seed): {sorted((c['k'], c['seed']) for c in cells)}\n")

    print("=== cell means (pooled rho per task, averaged) ===")
    print(f"  {'k':>4} {'seed':>5}  " +
          "".join(f"{x:>12}" for x in
                  ("meta", "ft", "meta_noad", "ft_noad")))
    for c in sorted(cells, key=lambda c: (c["k"], c["seed"])):
        r = c["res"]
        vals = []
        for arm in ("meta", "ft", "meta_noad", "ft_noad"):
            m = r.get(arm, {}).get("pooled_mean", float("nan"))
            vals.append(f"{m:>+12.3f}" if m == m else f"{'--':>12}")
        print(f"  {c['k']:>4} {c['seed']:>5}  " + "".join(vals))

    for tag, subset in (("ALL CELLS", cells),
                        *[(f"k = {k}", [c for c in cells if c["k"] == k])
                          for k in sorted({c["k"] for c in cells})]):
        if not subset:
            continue
        print(f"\n=== {tag} ===")
        print(" PRIMARY -- cell as the unit of replication")
        cell_level(subset, "ft", "ft_noad", "adapting: ft vs ft_noad")
        cell_level(subset, "meta", "meta_noad", "adapting: meta vs meta_noad")
        cell_level(subset, "meta", "ft", "meta vs ft (both adapted)")
        cell_level(subset, "meta_noad", "ft_noad", "meta vs ft (neither)")
        print(" descriptive -- task as the unit (not independent)")
        line("ft vs ft_noad", *paired(subset, "ft", "ft_noad"))
        line("meta vs meta_noad", *paired(subset, "meta", "meta_noad"))
        line("meta vs ft (both adapted)", *paired(subset, "meta", "ft"))
        line("meta_noad vs ft_noad", *paired(subset, "meta_noad", "ft_noad"))

    # support-loss sanity: an inner loop that does not fit the support set
    # makes every number above uninterpretable, so it is printed, not assumed.
    print("\n=== inner-loop sanity (support loss, first -> last) ===")
    for c in sorted(cells, key=lambda c: (c["k"], c["seed"])):
        for arm in ("meta", "ft"):
            s = c["res"].get(arm, {}).get("support_loss")
            if s:
                print(f"  k={c['k']} seed={c['seed']} {arm:<5} "
                      f"{s['first']:.2f} -> {s['last']:.2f}")


if __name__ == "__main__":
    main()
