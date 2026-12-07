"""Gaussian-process regression on frozen ESM-2 embeddings.

Why a GP for this problem
-------------------------
A GP is built for small, noisy data: the kernel carries the similarity
structure, the noise term is part of the model rather than something the
optimiser has to fight, and every prediction comes with an uncertainty.

Three noise treatments are compared, because label noise is the suspected
problem:

    gp_white        noise variance learned from the data (WhiteKernel)
    gp_known        noise FIXED from the replicate analysis: single-run
                    variance sigma_w^2 = 8.45^2 kcal^2/mol^2, divided by the
                    number of runs behind each label (n_runs column)
    gp_known_hi     the same with the conservative sigma_w = 10.79

hBD-2   features = frozen ESM-2 embedding of the 13-mer.
SKEMPI  features = z(mutant) - z(wild type) of the same complex, because a
        ddG only exists relative to its own complex. Used as the CONTROL:
        the same GP on clean labels, at the full size and cut down to the
        hBD-2 label count, which separates "too few labels" from "bad labels".

Evaluation matches src/finetune.py: the same splits (split_within for hBD-2,
split_groups for SKEMPI), the same pooled pair Spearman over test pairs.

    python src/gp.py --target hbd2
    python src/gp.py --target skempi
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (ConstantKernel as C, Matern,
                                              WhiteKernel)
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed import embeddings  # noqa: E402
from finetune import (load_hbd2, load_skempi, sample_pairs,  # noqa: E402
                      split_groups, split_within)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SIGMA_W = 8.45        # single-run SD, pooled replicate estimate
SIGMA_W_HI = 10.79    # conservative estimate (all 16 replicated sequences)


# --------------------------------------------------------------------------- #


def fit_predict(kind, Xtr, ytr, Xte, n_runs=None, restarts=2, seed=0):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    d = A.shape[1]
    if kind == "ridge":
        return Ridge(alpha=float(d)).fit(A, ytr).predict(B), None
    if kind == "mean":
        return np.full(len(B), ytr.mean()), None
    k = C(1.0, (1e-2, 1e2)) * Matern(length_scale=np.sqrt(d),
                                      length_scale_bounds=(1.0, 1e3), nu=2.5)
    if kind == "gp_white":
        gp = GaussianProcessRegressor(
            k + WhiteKernel(0.5, (1e-3, 5.0)), normalize_y=True,
            n_restarts_optimizer=restarts, random_state=seed)
    else:
        sw = SIGMA_W if kind == "gp_known" else SIGMA_W_HI
        nr = np.ones(len(ytr)) if n_runs is None else np.maximum(n_runs, 1)
        gp = GaussianProcessRegressor(
            k, alpha=(sw ** 2 / nr) / max(ytr.var(), 1e-9),
            normalize_y=True, n_restarts_optimizer=restarts, random_state=seed)
    gp.fit(A, ytr)
    mu, sd = gp.predict(B, return_std=True)
    return mu, sd


def pair_rho(df, score, mask, rng, n=8000):
    pairs = sample_pairs(df, mask, rng, n)
    if len(pairs) < 6:
        return float("nan")
    y = df.y.to_numpy()
    r = spearmanr(score[pairs[:, 1]] - score[pairs[:, 0]],
                  y[pairs[:, 1]] - y[pairs[:, 0]]).statistic
    return float(r)


def summarize(rows):
    out = {}
    for k in rows[0]:
        if k in ("seed", "n_train"):
            continue
        v = np.array([r[k] for r in rows], float)
        out[k] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v)),
                  "per_seed": [float(x) for x in v]}
    return out


# --------------------------------------------------------------------------- #


def run_hbd2(a):
    d = pd.read_csv(os.path.join(ROOT, "data", "hbd2.csv"))
    df = load_hbd2(os.path.join(ROOT, "data", "hbd2.csv")).reset_index(drop=True)
    n_runs = d.n_runs.to_numpy(float)
    y = df.y.to_numpy()
    kinds = ["mean", "ridge", "gp_white", "gp_known", "gp_known_hi"]
    result = {}
    for esm in a.esm:
        X = embeddings(df.sequence.tolist(), esm, device="cuda")
        print(f"\n=== hBD-2   {esm.split('/')[-1]}   X={X.shape}", flush=True)
        for kind in kinds:
            rows = []
            for seed in range(a.seeds):
                sp = split_within(df, seed)
                tr, te = sp == "train", sp == "test"
                mu, _ = fit_predict(kind, X[tr], y[tr], X[te],
                                    n_runs[tr], seed=seed)
                score = np.zeros(len(df))
                score[te] = mu
                rho_seq = (spearmanr(mu, y[te]).statistic
                           if kind != "mean" else float("nan"))
                rows.append({"seed": seed, "n_train": int(tr.sum()),
                             "pair_spearman": (pair_rho(df, score, te,
                                                        np.random.default_rng(seed))
                                               if kind != "mean" else float("nan")),
                             "seq_spearman": float(rho_seq),
                             "rmse": float(np.sqrt(np.mean((mu - y[te]) ** 2)))})
            s = summarize(rows)
            result[f"{esm.split('/')[-1]}|{kind}"] = s
            print(f"  {kind:<12} pair_rho {s['pair_spearman']['mean']:+.3f} "
                  f"+- {s['pair_spearman']['sd']:.3f}   seq_rho "
                  f"{s['seq_spearman']['mean']:+.3f}   rmse "
                  f"{s['rmse']['mean']:.2f}", flush=True)

        # repeated K-fold out-of-fold: the most stable single number we have
        for kind in ("ridge", "gp_white", "gp_known"):
            oofs = []
            for rep in range(a.cv_repeats):
                oof = np.zeros(len(df))
                for tri, tei in KFold(5, shuffle=True,
                                      random_state=rep).split(X):
                    mu, _ = fit_predict(kind, X[tri], y[tri], X[tei],
                                        n_runs[tri], seed=rep)
                    oof[tei] = mu
                oofs.append(oof)
            rhos = [spearmanr(o, y).statistic for o in oofs]
            boot = []
            rng = np.random.default_rng(0)
            m = np.mean(oofs, 0)
            for _ in range(2000):
                ix = rng.integers(0, len(y), len(y))
                boot.append(spearmanr(m[ix], y[ix]).statistic)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            result[f"{esm.split('/')[-1]}|{kind}|cv"] = {
                "rho_per_repeat": [float(r) for r in rhos],
                "rho_mean": float(np.mean(rhos)), "boot_ci95": [lo, hi]}
            print(f"  5-fold OOF {kind:<9} rho {np.mean(rhos):+.3f}  "
                  f"95% CI [{lo:+.3f}, {hi:+.3f}]", flush=True)
    return result


def run_skempi(a):
    df = load_skempi(os.path.join(ROOT, "data", "skempi.csv"), 300, 6
                     ).reset_index(drop=True)
    X = embeddings(df.sequence.tolist(), a.esm[0], device="cuda")
    wt = df[df.is_wt == 1].set_index("group").index
    wt_row = {g: i for i, g in zip(df.index[df.is_wt == 1],
                                   df.group[df.is_wt == 1])}
    Z = X - np.stack([X[wt_row[g]] for g in df.group])      # z(mut) - z(wt)
    y = df.y.to_numpy()
    mut = df.is_wt.to_numpy() == 0
    result = {}
    for budget in a.skempi_budgets:
        for kind in ("ridge", "gp_white"):
            rows = []
            for seed in range(a.seeds):
                tr_g, va_g, te_g = split_groups(df, seed)
                tr = df.group.isin(tr_g).to_numpy() & mut
                te_all = df.group.isin(te_g).to_numpy()
                te = te_all & mut
                ti = np.flatnonzero(tr)
                if budget > 0 and budget < len(ti):
                    ti = np.random.default_rng(seed).choice(ti, budget,
                                                            replace=False)
                t0 = time.time()
                mu, _ = fit_predict(kind, Z[ti], y[ti], Z[te],
                                    restarts=0 if len(ti) > 1000 else 2,
                                    seed=seed)
                score = np.zeros(len(df))      # wild type scores 0 by definition
                score[te] = mu
                rows.append({"seed": seed, "n_train": int(len(ti)),
                             "pair_spearman": pair_rho(
                                 df, score, te_all, np.random.default_rng(seed)),
                             "seconds": time.time() - t0})
            s = summarize(rows)
            name = f"budget{budget if budget > 0 else 'all'}|{kind}"
            result[name] = s
            print(f"  SKEMPI n_train={rows[0]['n_train']:>5} {kind:<9} "
                  f"pair_rho {s['pair_spearman']['mean']:+.3f} +- "
                  f"{s['pair_spearman']['sd']:.3f}   per seed "
                  f"{[round(x, 3) for x in s['pair_spearman']['per_seed']]}",
                  flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["hbd2", "skempi"], required=True)
    p.add_argument("--esm", nargs="+",
                   default=["facebook/esm2_t12_35M_UR50D",
                            "facebook/esm2_t33_650M_UR50D"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--cv-repeats", type=int, default=5)
    p.add_argument("--skempi-budgets", type=int, nargs="+", default=[183, 0])
    p.add_argument("--out", default=os.path.join(ROOT, "results", "gp"))
    a = p.parse_args()
    if a.target == "skempi":
        a.esm = a.esm[:1]
    t0 = time.time()
    res = run_hbd2(a) if a.target == "hbd2" else run_skempi(a)
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.out, f"{a.target}.json")
    with open(f, "w") as fh:
        json.dump({"args": vars(a), "result": res,
                   "seconds": round(time.time() - t0, 1)}, fh, indent=2)
    print(f"\nwrote {f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
