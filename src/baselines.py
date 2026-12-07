"""Non-pairwise baselines, scored on exactly the same splits and budgets.

  ridge      -- ridge regression on frozen mean-pooled ESM-2 embeddings
  zeroshot   -- ESM-2 masked-marginal log-likelihood ratio, no labels at all
  mean       -- predict the training mean (floor)

Each is also evaluated on *pairs*, by differencing its per-sequence predictions,
so its numbers sit in the same table as the pairwise models. Note that a
per-sequence predictor is loop-consistent by construction: its loop violation is
identically zero, which is the point of comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D                                      # noqa: E402
from embed import embeddings, zero_shot_llr           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _metrics(pred_seq, y, te, te_pairs, name, extra=None):
    d_pred = pred_seq[te_pairs[:, 1]] - pred_seq[te_pairs[:, 0]]
    d_true = y[te_pairs[:, 1]] - y[te_pairs[:, 0]]
    out = {
        "arch": name,
        "seq_spearman": float(spearmanr(pred_seq[te], y[te]).statistic),
        "seq_rmse": float(np.sqrt(np.mean((pred_seq[te] - y[te]) ** 2))),
        "seq_mae": float(np.mean(np.abs(pred_seq[te] - y[te]))),
        "pair_spearman": float(spearmanr(d_pred, d_true).statistic),
        "pair_rmse": float(np.sqrt(np.mean((d_pred - d_true) ** 2))),
        "pair_mae": float(np.mean(np.abs(d_pred - d_true))),
        "test_loop_violation": 0.0,      # exact: differences of a scalar field
        "test_antisym_violation": 0.0,
        "anchor_sd": 0.0,
    }
    out.update(extra or {})
    return out


def run(cfg):
    rng = np.random.default_rng(cfg.seed)
    df = D.load(cfg.data)
    wt = D.wildtype(df)
    split, _ = D.make_split(df, wt, cfg.seed, getattr(cfg, "split", "position"))
    y = df["energy"].to_numpy()

    tr_all = np.where(split == "train")[0]
    te = np.where(split == "test")[0]
    n_lab = len(tr_all) if cfg.n_labels <= 0 else min(cfg.n_labels, len(tr_all))
    labelled = rng.choice(tr_all, n_lab, replace=False)
    te_pairs = D.all_pairs(te, rng, 20000)

    emb = embeddings(df["sequence"].tolist(), cfg.esm, device=cfg.device)
    results = []

    # ridge on frozen embeddings
    alphas = np.logspace(-2, 5, 30)
    ridge = RidgeCV(alphas=alphas).fit(emb[labelled], y[labelled])
    results.append(_metrics(ridge.predict(emb), y, te, te_pairs, "ridge",
                            {"alpha": float(ridge.alpha_)}))

    # zero-shot ESM-2 LLR (uses no labels; sign fitted on the labelled set only
    # to orient the scale, as is standard for zero-shot regression reporting)
    llr = zero_shot_llr(df["sequence"].tolist(), wt, cfg.esm, device=cfg.device)
    s = np.sign(spearmanr(llr[labelled], y[labelled]).statistic) or 1.0
    scaled = s * llr * (y[labelled].std() / (llr[labelled].std() + 1e-9))
    scaled = scaled - scaled[labelled].mean() + y[labelled].mean()
    results.append(_metrics(scaled, y, te, te_pairs, "zeroshot_esm_llr"))

    # training-mean floor
    results.append(_metrics(np.full(len(y), y[labelled].mean()), y, te,
                            te_pairs, "mean"))

    for r in results:
        r.update({"lam": 0.0, "n_labels": n_lab, "seed": cfg.seed,
                  "budget": "all" if cfg.n_labels <= 0 else str(cfg.n_labels),
                  "n_train": len(tr_all), "n_test": len(te)})
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(ROOT, "data", "hbd2.csv"))
    p.add_argument("--esm", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--n-labels", type=int, default=-1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--split", default="position",
                   choices=["position", "random", "spot_to_block"])
    cfg = p.parse_args()
    print(json.dumps(run(cfg), indent=2))
