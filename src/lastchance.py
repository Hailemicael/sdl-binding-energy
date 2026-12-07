"""Last attempt on hBD-2: noise-aware learning, multi-fidelity, active learning.

All three use frozen ESM-2 embeddings + Gaussian process / ridge, evaluated
on exactly the splits used elsewhere (split_within, 10 seeds, pooled pair
Spearman over test pairs) plus repeated 5-fold out-of-fold Spearman.

  noise   heteroscedastic noise models. Diagnostic on the 19 replicated
          peptides: run-to-run SD rises with |energy| (rho 0.84) and weakly
          with frame_sd (rho 0.42), so noise is NOT constant.
  mf      multi-fidelity: a cheap sequence-derived physics score (charge,
          hydrophobicity, BLOSUM62 to wild type, ...) as the low-fidelity model,
          a GP on ESM-2 for the residual (Kennedy-O'Hagan delta model).
  al      retrospective active learning: label-efficiency curves for random vs
          GP-uncertainty vs diversity selection, plus the ranked list of
          peptides worth re-simulating.

    python src/lastchance.py --part noise|mf|al
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (ConstantKernel as C, Matern,
                                              WhiteKernel)
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed import embeddings  # noqa: E402
from finetune import load_hbd2, split_within  # noqa: E402
from gp import pair_rho  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ESM = {"35M": "facebook/esm2_t12_35M_UR50D", "650M": "facebook/esm2_t33_650M_UR50D"}
WT = "VFCPRRYKQIGTC"

# ------------------------------ physics features ---------------------------- #
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2,
          I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9,
          Y=-1.3, V=4.2)
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1,
           H=153.2, I=166.7, L=166.7, K=168.6, M=162.9, F=189.9, P=112.7,
           S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
_B62 = ("A R N D C Q E G H I L K M F P S T W Y V".split())
_M = """4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
-1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
-2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
-2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
-1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
-2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"""
B62 = {(a, b): int(v) for a, row in zip(_B62, _M.split("\n"))
       for b, v in zip(_B62, row.split())}


def physics(seq: str) -> list[float]:
    n = len(seq)
    pos = sum(c in "KR" for c in seq) + 0.1 * seq.count("H")
    neg = sum(c in "DE" for c in seq)
    w = WT[:n].ljust(n, "-")
    return [pos - neg, pos, neg,
            np.mean([KD[c] for c in seq]),
            np.mean([VOL[c] for c in seq]) / 100.0,
            sum(c in "FWY" for c in seq),
            seq.count("C"),
            sum(c in "GP" for c in seq),
            sum(B62.get((a, b), -4) for a, b in zip(seq, w)) / n]


PHYS_NAMES = ["net_charge", "n_pos", "n_neg", "hydrophobicity", "volume",
              "n_aromatic", "n_cys", "n_gly_pro", "blosum_to_wt"]


# ------------------------------- models ------------------------------------- #


def gp_fit(A, y, noise=None, white=True, restarts=1, seed=0):
    """noise: per-sample relative noise weights (mean 1) -> fixed alpha"""
    d = A.shape[1]
    k = C(1.0, (1e-2, 1e2)) * Matern(length_scale=np.sqrt(d),
                                      length_scale_bounds=(1.0, 1e3), nu=2.5)
    if noise is None:
        return GaussianProcessRegressor(
            k + WhiteKernel(0.5, (1e-3, 5.0)), normalize_y=True,
            n_restarts_optimizer=restarts, random_state=seed).fit(A, y)
    return GaussianProcessRegressor(
        k, alpha=noise, normalize_y=True, n_restarts_optimizer=restarts,
        random_state=seed).fit(A, y)


def make_noise(kind, y, fsd, nruns, frac=0.5, c=5.0):
    """Relative noise variance per label, as a fraction of Var(y) (normalised)."""
    if kind == "const":
        w = np.ones(len(y))
    elif kind == "frame":
        w = fsd ** 2
    elif kind == "mag":
        w = (np.abs(y) + c) ** 2
    elif kind == "mag_runs":
        w = (np.abs(y) + c) ** 2 / nruns
    elif kind == "frame_runs":
        w = fsd ** 2 / nruns
    else:
        raise ValueError(kind)
    return frac * w / w.mean()


def predict(method, X, y, tr, te, fsd, nruns, P, seed):
    sc = StandardScaler().fit(X[tr])
    A, B = sc.transform(X[tr]), sc.transform(X[te])
    d = A.shape[1]
    ytr = y[tr]
    if method == "ridge":
        return Ridge(alpha=d).fit(A, ytr).predict(B)
    if method == "huber":
        h = HuberRegressor(epsilon=1.35, alpha=float(d), max_iter=500)
        return h.fit(A, ytr).predict(B)
    if method == "wridge_mag":                     # weighted ridge, w = 1/noise
        w = 1.0 / make_noise("mag", ytr, fsd[tr], nruns[tr])
        return Ridge(alpha=d).fit(A, ytr, sample_weight=w).predict(B)
    if method == "wridge_frame":
        w = 1.0 / make_noise("frame", ytr, fsd[tr], nruns[tr])
        return Ridge(alpha=d).fit(A, ytr, sample_weight=w).predict(B)
    if method == "gp_white":
        return gp_fit(A, ytr, seed=seed).predict(B)
    if method.startswith("gp_"):
        kind = method[3:]
        nz = make_noise(kind, ytr, fsd[tr], nruns[tr])
        return gp_fit(A, ytr, noise=nz, seed=seed).predict(B)
    if method == "phys_ridge":
        ps = StandardScaler().fit(P[tr])
        return Ridge(alpha=5.0).fit(ps.transform(P[tr]), ytr).predict(ps.transform(P[te]))
    if method in ("mf_delta", "mf_delta_mag", "concat_ridge", "concat_gp"):
        ps = StandardScaler().fit(P[tr])
        pa, pb = ps.transform(P[tr]), ps.transform(P[te])
        if method.startswith("mf_delta"):
            # low fidelity fit with out-of-fold residuals so the GP does not see
            # an over-fitted low-fidelity model
            low_tr = np.zeros(len(ytr))
            for a, b in KFold(5, shuffle=True, random_state=seed).split(pa):
                low_tr[b] = Ridge(alpha=5.0).fit(pa[a], ytr[a]).predict(pa[b])
            low_te = Ridge(alpha=5.0).fit(pa, ytr).predict(pb)
            res = ytr - low_tr
            if method == "mf_delta_mag":
                g = gp_fit(A, res, noise=make_noise("mag", ytr, fsd[tr], nruns[tr]),
                           seed=seed)
            else:
                g = gp_fit(A, res, seed=seed)
            return low_te + g.predict(B)
        # concat: ESM + weighted physics block
        Wt = np.sqrt(d / pa.shape[1]) * 0.5
        A2, B2 = np.hstack([A, pa * Wt]), np.hstack([B, pb * Wt])
        if method == "concat_ridge":
            return Ridge(alpha=d).fit(A2, ytr).predict(B2)
        return gp_fit(A2, ytr, seed=seed).predict(B2)
    raise ValueError(method)


# ------------------------------- evaluation --------------------------------- #


def evaluate(methods, X, y, df, fsd, nruns, P, seeds=10, cv_repeats=3):
    out = {}
    for m in methods:
        pr, sr = [], []
        for s in range(seeds):
            sp = split_within(df, s)
            tr, te = sp == "train", sp == "test"
            mu = predict(m, X, y, tr, te, fsd, nruns, P, s)
            score = np.zeros(len(df)); score[te] = mu
            pr.append(pair_rho(df, score, te, np.random.default_rng(s)))
            sr.append(spearmanr(mu, y[te]).statistic)
        oof_r = []
        for rep in range(cv_repeats):
            oof = np.zeros(len(df))
            for a, b in KFold(5, shuffle=True, random_state=rep).split(X):
                tr = np.zeros(len(df), bool); tr[a] = True
                te = np.zeros(len(df), bool); te[b] = True
                oof[b] = predict(m, X, y, tr, te, fsd, nruns, P, rep)
            oof_r.append(spearmanr(oof, y).statistic)
        out[m] = {"pair_mean": float(np.mean(pr)), "pair_sd": float(np.std(pr)),
                  "pair_per_seed": [float(v) for v in pr],
                  "seq_mean": float(np.mean(sr)), "oof_mean": float(np.mean(oof_r)),
                  "oof_sd": float(np.std(oof_r))}
        print(f"  {m:<14} pair {np.mean(pr):+.3f} ± {np.std(pr):.3f}   "
              f"seq {np.mean(sr):+.3f}   5-fold OOF {np.mean(oof_r):+.3f} ± "
              f"{np.std(oof_r):.3f}", flush=True)
    return out


def load():
    d = pd.read_csv(os.path.join(ROOT, "data", "hbd2.csv"))
    df = load_hbd2(os.path.join(ROOT, "data", "hbd2.csv")).reset_index(drop=True)
    y = df.y.to_numpy()
    P = np.array([physics(s) for s in df.sequence])
    return df, y, d.frame_sd.to_numpy(float), d.n_runs.to_numpy(float), P


# --------------------------------- parts ------------------------------------ #


def part_noise(a):
    df, y, fsd, nruns, P = load()
    res = {}
    methods = ["ridge", "huber", "wridge_frame", "wridge_mag", "gp_white",
               "gp_const", "gp_frame", "gp_mag", "gp_mag_runs", "gp_frame_runs"]
    for tag, name in ESM.items():
        X = embeddings(df.sequence.tolist(), name, device="cuda")
        print(f"\n=== NOISE-AWARE   ESM-2 {tag}", flush=True)
        res[tag] = evaluate(methods, X, y, df, fsd, nruns, P, a.seeds)
    return res


def part_mf(a):
    df, y, fsd, nruns, P = load()
    print("\nphysics feature vs energy (Spearman, all 281):")
    corr = {}
    for j, nme in enumerate(PHYS_NAMES):
        r = spearmanr(P[:, j], y).statistic
        corr[nme] = float(r)
        print(f"  {nme:<16} {r:+.3f}")
    res = {"feature_corr": corr}
    methods = ["phys_ridge", "ridge", "concat_ridge", "gp_white", "concat_gp",
               "mf_delta", "mf_delta_mag"]
    for tag, name in ESM.items():
        X = embeddings(df.sequence.tolist(), name, device="cuda")
        print(f"\n=== MULTI-FIDELITY   ESM-2 {tag}", flush=True)
        res[tag] = evaluate(methods, X, y, df, fsd, nruns, P, a.seeds)
    return res


def part_al(a):
    df, y, fsd, nruns, P = load()
    X = embeddings(df.sequence.tolist(), ESM["35M"], device="cuda")
    sizes = list(range(20, 181, 20))
    strategies = ["random", "gp_uncertainty", "diversity", "extreme_magnitude"]
    curves = {s: {n: [] for n in sizes} for s in strategies}
    for seed in range(a.seeds):
        sp = split_within(df, seed)
        te = np.flatnonzero(sp == "test")
        pool = np.flatnonzero(sp != "test")
        rng = np.random.default_rng(100 + seed)
        init = rng.choice(pool, 20, replace=False)
        sc = StandardScaler().fit(X[pool])
        Z = sc.transform(X)
        for strat in strategies:
            lab = list(init)
            while True:
                if len(lab) in sizes:
                    tr = np.zeros(len(df), bool); tr[lab] = True
                    tt = np.zeros(len(df), bool); tt[te] = True
                    mu = predict("gp_white", X, y, tr, tt, fsd, nruns, P, seed)
                    sc_ = np.zeros(len(df)); sc_[te] = mu
                    curves[strat][len(lab)].append(
                        pair_rho(df, sc_, tt, np.random.default_rng(seed)))
                if len(lab) >= sizes[-1]:
                    break
                rest = np.array([i for i in pool if i not in set(lab)])
                k = 20
                if strat == "random":
                    pick = rng.choice(rest, k, replace=False)
                elif strat == "gp_uncertainty":
                    g = gp_fit(Z[lab], y[lab], restarts=0, seed=seed)
                    _, sd = g.predict(Z[rest], return_std=True)
                    pick = rest[np.argsort(-sd)[:k]]
                elif strat == "diversity":                      # k-center greedy
                    pick = []
                    cur = list(lab)
                    for _ in range(k):
                        dmin = np.min(((Z[rest][:, None, :] - Z[cur][None]) ** 2).sum(-1), 1)
                        j = rest[int(np.argmax(dmin))]
                        pick.append(j); cur.append(j)
                        rest = rest[rest != j]
                    pick = np.array(pick)
                else:                                          # oracle-ish control
                    pick = rest[np.argsort(-np.abs(y[rest]))[:k]]
                lab += list(pick)
        print(f"  seed {seed} done", flush=True)
    res = {"sizes": sizes, "curves": {}}
    print("\nlabel-efficiency (pair rho, mean ± sd over seeds)")
    print("  n      " + "  ".join(f"{s:>20}" for s in strategies))
    for n in sizes:
        row = []
        for s in strategies:
            v = np.array(curves[s][n]); res["curves"].setdefault(s, {})[n] = [float(x) for x in v]
            row.append(f"{v.mean():+.3f} ± {v.std():.3f}".rjust(20))
        print(f"  {n:<6} " + "  ".join(row))

    # ---- which peptides to re-simulate ----
    reps = []
    oofs = []
    for rep in range(5):
        oof = np.zeros(len(df))
        for tri, tei in KFold(5, shuffle=True, random_state=rep).split(X):
            tr = np.zeros(len(df), bool); tr[tri] = True
            te_ = np.zeros(len(df), bool); te_[tei] = True
            oof[tei] = predict("gp_white", X, y, tr, te_, fsd, nruns, P, rep)
        oofs.append(oof)
    oofs = np.array(oofs); mu = oofs.mean(0); instab = oofs.std(0)
    resid = (y - mu) / y.std()
    # expected noise of the current label (heteroscedastic model)
    exp_noise = (np.abs(y) + 5) / (np.abs(y) + 5).mean()
    score = (np.abs(resid) * exp_noise * (1.0 / nruns))
    rank = np.argsort(-score)
    d = pd.read_csv(os.path.join(ROOT, "data", "hbd2.csv"))
    tab = pd.DataFrame({"id": d.id, "sequence": d.sequence, "energy": y,
                        "oof_pred": mu, "residual_sd": resid, "n_runs": nruns,
                        "frame_sd": fsd, "priority": score})
    tab = tab.iloc[rank].reset_index(drop=True)
    tab.to_csv(os.path.join(ROOT, "results", "resimulate_priority.csv"), index=False)
    print("\ntop 15 to re-simulate (large unexplained residual × expected noise, single-run):")
    print(tab.head(15).round(2).to_string(index=False))
    # sanity: does the flag predict replicate disagreement?
    rr = json.load(open(os.path.join(ROOT, "results", "replicate_runs.json")))
    seqs = df.sequence.tolist()
    pairs = [(np.std([x[0] for x in v], ddof=1), score[seqs.index(s)])
             for s, v in rr.items() if s in seqs]
    r = spearmanr([p[0] for p in pairs], [p[1] for p in pairs])
    print(f"\nflag vs real replicate disagreement (19 replicated peptides): "
          f"rho {r.statistic:+.2f} p={r.pvalue:.2f}")
    res["flag_vs_replicate_rho"] = [float(r.statistic), float(r.pvalue)]
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["noise", "mf", "al"], required=True)
    p.add_argument("--seeds", type=int, default=10)
    a = p.parse_args()
    res = {"noise": part_noise, "mf": part_mf, "al": part_al}[a.part](a)
    os.makedirs(os.path.join(ROOT, "results", "lastchance"), exist_ok=True)
    f = os.path.join(ROOT, "results", "lastchance", f"{a.part}.json")
    json.dump(res, open(f, "w"), indent=1)
    print("wrote", f)


if __name__ == "__main__":
    main()
