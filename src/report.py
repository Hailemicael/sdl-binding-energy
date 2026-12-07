"""Turn a sweep CSV into the tables and figures the proposal promises."""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["pair_spearman", "seq_spearman", "pair_rmse", "seq_rmse",
           "pair_mae", "test_loop_violation", "anchor_sd"]


def agg(df, by):
    g = df.groupby(by, observed=True)[METRICS].agg(["mean", "std", "count"])
    g.columns = [f"{m}_{s}" for m, s in g.columns]
    return g.reset_index()


def label_str(n, n_train):
    return "all" if n >= n_train else str(n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=os.path.join(ROOT, "results", "sweep_main.csv"))
    p.add_argument("--outdir", default=os.path.join(ROOT, "results"))
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    os.makedirs(a.outdir, exist_ok=True)

    # Group on the *requested* budget. Older CSVs lack the column: there,
    # anything outside the requested grid is an "all labels" run, whose actual
    # n_labels varies with the per-seed training-set size.
    if "budget" not in df.columns:
        grid = {16, 32, 64, 128, 256}
        df["budget"] = [str(n) if n in grid else "all" for n in df.n_labels]
    df["budget"] = df["budget"].astype(str)
    order = sorted([b for b in df.budget.unique() if b != "all"], key=int)
    budgets = order + (["all"] if "all" in set(df.budget) else [])
    df["budget"] = pd.Categorical(df.budget, categories=budgets, ordered=True)

    # ---- Table 1: penalty weight x label budget, antisymmetric model -------
    t1 = agg(df[df.arch == "antisym"], ["budget", "lam"])
    t1.to_csv(os.path.join(a.outdir, "table1_lambda_sweep.csv"), index=False)

    # ---- Table 2: all methods at each budget ------------------------------
    best_lam = (df[df.arch == "antisym"]
                .groupby(["budget", "lam"], observed=True).seq_spearman.mean()
                .reset_index()
                .sort_values("seq_spearman", ascending=False)
                .groupby("budget", observed=True).head(1)
                .set_index("budget").lam.to_dict())
    rows = []
    for n in budgets:
        sub = df[df.budget == n]
        for name, sel in [
            ("antisym (lam=0)", (sub.arch == "antisym") & (sub.lam == 0)),
            (f"antisym (lam*={best_lam.get(n)})",
             (sub.arch == "antisym") & (sub.lam == best_lam.get(n))),
            ("siamese (fully constrained)", sub.arch == "siamese"),
            ("freeform (no symmetry)", sub.arch == "freeform"),
            ("ridge on ESM-2", sub.arch == "ridge"),
            ("zero-shot ESM-2 LLR", sub.arch == "zeroshot_esm_llr"),
            ("train mean", sub.arch == "mean"),
        ]:
            s = sub[sel]
            if not len(s):
                continue
            rows.append({"budget": n, "method": name, "n_runs": len(s),
                         **{m: s[m].mean() for m in METRICS},
                         **{f"{m}_sd": s[m].std() for m in METRICS}})
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(a.outdir, "table2_methods.csv"), index=False)

    # ---- Figure 1: does the penalty help more as labels shrink? -----------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    anti = df[df.arch == "antisym"]
    lams = sorted(anti.lam.unique())
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(lams)))

    for c, lam in zip(cmap, lams):
        g = anti[anti.lam == lam].groupby("budget", observed=True)
        m, s = g.seq_spearman.mean(), g.seq_spearman.std()
        x = np.arange(len(m))
        axes[0].errorbar(x, m.values, yerr=s.values, marker="o", capsize=3,
                         color=c, label=f"$\\lambda$={lam:g}")
    axes[0].set_xticks(np.arange(len(budgets)))
    axes[0].set_xticklabels(budgets)
    axes[0].set_xlabel("labelled training sequences")
    axes[0].set_ylabel("Spearman $\\rho$ (held-out sequences)")
    axes[0].set_title("Penalty weight vs. label budget")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # gain over lam=0, per budget
    base = anti[anti.lam == 0].groupby("budget", observed=True).seq_spearman.mean()
    for c, lam in zip(cmap, lams):
        if lam == 0:
            continue
        g = anti[anti.lam == lam].groupby("budget", observed=True).seq_spearman.mean()
        axes[1].plot(np.arange(len(g)), (g - base).values, marker="o", color=c,
                     label=f"$\\lambda$={lam:g}")
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_xticks(np.arange(len(budgets)))
    axes[1].set_xticklabels(budgets)
    axes[1].set_xlabel("labelled training sequences")
    axes[1].set_ylabel("$\\Delta\\rho$ vs. $\\lambda$=0")
    axes[1].set_title("Gain from the consistency penalty")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # accuracy vs. consistency: the expressiveness trade-off
    for c, lam in zip(cmap, lams):
        s = anti[anti.lam == lam]
        axes[2].scatter(s.test_loop_violation, s.seq_spearman, color=c, s=22,
                        alpha=0.75, label=f"$\\lambda$={lam:g}")
    sm = df[df.arch == "siamese"]
    axes[2].scatter(sm.test_loop_violation, sm.seq_spearman, marker="x",
                    color="crimson", s=40, label="siamese (exact)")
    axes[2].set_xlabel("loop violation on held-out triples (RMS, kcal/mol)")
    axes[2].set_ylabel("Spearman $\\rho$")
    axes[2].set_title("Consistency vs. accuracy")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "fig1_penalty.png"), dpi=160)

    # ---- Figure 2: method comparison across budgets -----------------------
    fig2, ax = plt.subplots(figsize=(7.5, 4.5))
    for name in t2.method.unique():
        s = t2[t2.method == name]
        ax.errorbar(np.arange(len(s)), s.seq_spearman,
                    yerr=s.seq_spearman_sd, marker="o", capsize=3, label=name)
    ax.set_xticks(np.arange(len(budgets)))
    ax.set_xticklabels(budgets)
    ax.set_xlabel("labelled training sequences")
    ax.set_ylabel("Spearman $\\rho$ (held-out sequences)")
    ax.set_title("Low-label regime: all methods")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(a.outdir, "fig2_methods.png"), dpi=160)

    # ---- console summary ---------------------------------------------------
    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("\n=== Table 2: methods x label budget (mean over seeds) ===")
    show = t2[["budget", "method", "seq_spearman", "seq_spearman_sd",
               "seq_rmse", "pair_spearman", "test_loop_violation"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print("\n=== Table 1: lambda sweep (antisymmetric model) ===")
    print(t1[["budget", "lam", "seq_spearman_mean", "seq_spearman_std",
              "test_loop_violation_mean"]]
          .to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print(f"\nwrote tables + figures to {a.outdir}")


if __name__ == "__main__":
    main()
