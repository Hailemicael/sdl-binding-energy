"""Figures for the final report (spot_to_block split).

Usage:
  python -I scripts/report_figs.py --datag datag/combined.xlsx \
      --sweep results/sweep_real_spot_to_block.csv --out report/fig
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PLT = {"figure.dpi": 160, "font.size": 9, "axes.grid": True,
       "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False}


def replicate_table(xlsx):
    d = pd.read_excel(xlsx, sheet_name="Combined_Delta_G")
    d = d[d["Delta_G"] != 0]
    d = d[d["Sequence"].str.len() == 13]
    runs = (d.groupby(["Sequence", "File", "Sheet"])["Delta_G"]
              .agg(["mean", "std", "count"]).reset_index())
    runs = runs.dropna(subset=["mean"])
    # drop runs whose mean sits at ~0: these are placeholder cells, not energies
    runs = runs[runs["mean"].abs() > 1.0]
    # collapse byte-identical duplicates of the same trajectory
    runs["key"] = runs["mean"].round(6).astype(str) + "_" + runs["count"].astype(str)
    runs = runs.drop_duplicates(["Sequence", "key"])
    rep = runs.groupby("Sequence").filter(lambda g: len(g) > 1)
    return runs, rep


def fig_labels(runs, rep, out):
    with plt.rc_context(PLT):
        fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9),
                               gridspec_kw={"width_ratios": [1.5, 1]})

        # panel A: per-run means for replicated sequences
        order = rep.groupby("Sequence")["mean"].mean().sort_values().index
        for i, s in enumerate(order):
            v = rep.loc[rep["Sequence"] == s, "mean"].to_numpy()
            ax[0].plot([v.min(), v.max()], [i, i], color="0.75", lw=1.2, zorder=1)
            ax[0].scatter(v, [i] * len(v), s=18, color="#2b6cb0", zorder=2)
        ax[0].set_yticks(range(len(order)))
        ax[0].set_yticklabels(order, fontsize=6.5, family="monospace")
        ax[0].set_xlabel(r"per-run mean $\Delta G$ (kcal/mol)")
        ax[0].set_title("A  Independent runs of the same peptide", loc="left", fontsize=9)

        # panel B: variance comparison
        g = [v.to_numpy() for _, v in rep.groupby("Sequence")["mean"]]
        within = np.sqrt(sum((len(v) - 1) * v.var(ddof=1) for v in g)
                         / sum(len(v) - 1 for v in g))
        between = runs.groupby("Sequence")["mean"].mean().std(ddof=1)
        ax[1].bar(["between-run\n(same peptide)", "between-peptide"],
                  [within, between], color=["#c05621", "#2b6cb0"], width=0.55)
        for i, v in enumerate([within, between]):
            ax[1].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
        ax[1].set_ylabel("SD of $\\Delta G$ (kcal/mol)")
        ax[1].set_title("B  Noise vs. signal", loc="left", fontsize=9)
        fig.tight_layout()
        fig.savefig(out + "_labels.png", bbox_inches="tight")
        print("between-run SD", within, "between-seq SD", between,
              "reliability", (between**2 - within**2) / between**2)


BUD = ["16", "32", "64", "128", "all"]


def _x(df):
    return [BUD.index(str(b)) for b in df["budget"]]


def fig_methods(sw, out):
    sw = sw.copy()
    sw["budget"] = sw["budget"].astype(str)
    series = {
        "antisym, $\\lambda=0$": (sw.arch.eq("antisym") & sw.lam.eq(0.0), "#2b6cb0"),
        "antisym, $\\lambda=1$": (sw.arch.eq("antisym") & sw.lam.eq(1.0), "#2f855a"),
        "siamese (exact loops)": (sw.arch.eq("siamese"), "#718096"),
        "free-form": (sw.arch.eq("freeform"), "#c05621"),
        "ridge on ESM-2": (sw.arch.eq("ridge"), "#805ad5"),
        "zero-shot LLR": (sw.arch.eq("zeroshot_esm_llr"), "#a0aec0"),
    }
    with plt.rc_context(PLT):
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        for name, (mask, c) in series.items():
            d = sw[mask]
            if not len(d):
                continue
            m = d.groupby("budget", observed=True)["seq_spearman"].agg(["mean", "std"])
            m = m.reindex(BUD).dropna(subset=["mean"])
            xs = [BUD.index(b) for b in m.index]
            ax.errorbar(xs, m["mean"], yerr=m["std"], marker="o", ms=3.5, lw=1.3,
                        capsize=2, color=c, label=name, alpha=0.9)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(BUD)))
        ax.set_xticklabels(BUD)
        ax.set_xlabel("labelled training sequences")
        ax.set_ylabel(r"Spearman $\rho$ on the 33 held-out block mutants")
        ax.legend(fontsize=6.5, frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(out + "_methods.png", bbox_inches="tight")


def fig_lambda(sw, out):
    d = sw[sw.arch.eq("antisym")].copy()
    d["budget"] = d["budget"].astype(str)
    lams = sorted(d.lam.unique())
    cols = plt.cm.viridis(np.linspace(0.1, 0.9, len(lams)))
    with plt.rc_context(PLT):
        fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
        for lam, c in zip(lams, cols):
            m = (d[d.lam.eq(lam)].groupby("budget", observed=True)
                 [["seq_spearman", "test_loop_violation"]].mean().reindex(BUD))
            xs = range(len(BUD))
            ax[0].plot(xs, m["seq_spearman"], marker="o", ms=3.5, color=c,
                       label=f"$\\lambda={lam:g}$")
            ax[1].plot(xs, m["test_loop_violation"], marker="o", ms=3.5, color=c)
        for a in ax:
            a.set_xticks(range(len(BUD)))
            a.set_xticklabels(BUD)
            a.set_xlabel("labelled training sequences")
        ax[0].axhline(0, color="k", lw=0.8)
        ax[0].set_ylabel(r"Spearman $\rho$")
        ax[0].set_title("A  Accuracy is flat in $\\lambda$", loc="left", fontsize=9)
        ax[0].legend(fontsize=6.5, frameon=False, loc="lower right")
        ax[1].set_ylabel("loop violation, RMS (kcal/mol)")
        ax[1].set_title("B  Inconsistency falls with $\\lambda$", loc="left", fontsize=9)
        fig.tight_layout()
        fig.savefig(out + "_lambda.png", bbox_inches="tight")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datag", default="datag/combined.xlsx")
    p.add_argument("--sweep", default="results/sweep_real_spot_to_block.csv")
    p.add_argument("--out", default="report/fig")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sw = pd.read_csv(a.sweep)
    fig_methods(sw, a.out)
    fig_lambda(sw, a.out)
    runs, rep = replicate_table(a.datag)
    fig_labels(runs, rep, a.out)
    print("wrote", a.out + "_{methods,lambda,labels}.png")


if __name__ == "__main__":
    main()
