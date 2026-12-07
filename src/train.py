"""Train one model: a (architecture, lambda, label budget, seed) cell."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D                                    # noqa: E402
from embed import embeddings                        # noqa: E402
from model import ARCHITECTURES                     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #
def loop_penalty(model, Z, triples, chunk=4096):
    """Mean squared deviation of f(i,j) + f(j,k) + f(k,i) from zero.

    Needs no labels -- any three sequences give a constraint. This is the
    "free supervision" the proposal tests.
    """
    if len(triples) == 0:
        return torch.zeros((), device=Z.device)
    tot, n = torch.zeros((), device=Z.device), 0
    for s in range(0, len(triples), chunk):
        t = triples[s:s + chunk]
        i, j, k = Z[t[:, 0]], Z[t[:, 1]], Z[t[:, 2]]
        r = model(i, j) + model(j, k) + model(k, i)
        tot = tot + (r ** 2).sum()
        n += len(t)
    return tot / max(n, 1)


def antisym_violation(model, Z, pairs):
    """Diagnostic only. Zero by construction for 'antisym' and 'siamese'."""
    with torch.no_grad():
        a, b = Z[pairs[:, 0]], Z[pairs[:, 1]]
        return float((model(a, b) + model(b, a)).pow(2).mean().sqrt())


def loop_violation(model, Z, triples):
    with torch.no_grad():
        return float(loop_penalty(model, Z, triples).sqrt())


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def eval_pairs(model, Z, pairs, y):
    """Metrics on held-out pairwise differences."""
    with torch.no_grad():
        pred = model(Z[pairs[:, 0]], Z[pairs[:, 1]]).cpu().numpy()
    true = y[pairs[:, 1]] - y[pairs[:, 0]]
    return {
        "pair_spearman": float(spearmanr(pred, true).statistic),
        "pair_rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
        "pair_mae": float(np.mean(np.abs(pred - true))),
    }


def eval_sequences(model, Z, test_idx, anchor_idx, y, n_anchor=32, rng=None):
    """Recover an absolute score per test sequence and score it.

    u_hat(x) = mean over labelled anchors a of [ y(a) + f(a, x) ].
    If the model were perfectly loop-consistent this would be independent of
    which anchors are used; the spread across anchors is reported as
    `anchor_sd` and is another read on inconsistency.
    """
    rng = rng or np.random.default_rng(0)
    anchors = anchor_idx if len(anchor_idx) <= n_anchor else \
        rng.choice(anchor_idx, n_anchor, replace=False)
    with torch.no_grad():
        est = []
        for t in test_idx:
            za = Z[anchors]
            zb = Z[t].unsqueeze(0).expand(len(anchors), -1)
            d = model(za, zb).cpu().numpy()
            est.append(y[anchors] + d)
        est = np.stack(est)                       # (n_test, n_anchor)
    uhat = est.mean(1)
    true = y[test_idx]
    return {
        "seq_spearman": float(spearmanr(uhat, true).statistic),
        "seq_rmse": float(np.sqrt(np.mean((uhat - true) ** 2))),
        "seq_mae": float(np.mean(np.abs(uhat - true))),
        "anchor_sd": float(est.std(1).mean()),
    }


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run(cfg) -> dict:
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = cfg.device if torch.cuda.is_available() else "cpu"

    df = D.load(cfg.data)
    wt = D.wildtype(df)
    split, split_info = D.make_split(df, wt, cfg.seed, cfg.split)
    y = df["energy"].to_numpy()

    emb = embeddings(df["sequence"].tolist(), cfg.esm, device=dev)
    Z = torch.tensor(emb, dtype=torch.float32, device=dev)
    Z = (Z - Z.mean(0, keepdim=True)) / (Z.std(0, keepdim=True) + 1e-6)

    tr_all = np.where(split == "train")[0]
    va = np.where(split == "val")[0]
    te = np.where(split == "test")[0]

    # label budget: how many training sequences actually carry a label
    n_lab = len(tr_all) if cfg.n_labels <= 0 else min(cfg.n_labels, len(tr_all))
    labelled = rng.choice(tr_all, n_lab, replace=False)
    unlabelled = np.setdiff1d(tr_all, labelled)

    tr_pairs = D.all_pairs(labelled, rng, cfg.max_train_pairs)
    va_pairs = D.all_pairs(va, rng, 4000)
    te_pairs = D.all_pairs(te, rng, 20000)

    # triples for the penalty may use EVERY training sequence, labelled or not
    pool = tr_all if cfg.triples_use_unlabelled else labelled
    triples = D.sample_triples(pool, cfg.n_triples, rng)
    te_triples = D.sample_triples(te, 4000, rng)

    tp = torch.tensor(tr_pairs, device=dev)
    tt = torch.tensor(triples, device=dev)
    ty = torch.tensor(y[tr_pairs[:, 1]] - y[tr_pairs[:, 0]],
                      dtype=torch.float32, device=dev)

    model = ARCHITECTURES[cfg.arch](Z.shape[1], cfg.hidden, cfg.depth,
                                    cfg.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)

    best, best_state, patience = -np.inf, None, 0
    hist = []
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(tp), device=dev)
        sup_run = con_run = 0.0
        for s in range(0, len(tp), cfg.batch_size):
            b = perm[s:s + cfg.batch_size]
            za, zb = Z[tp[b, 0]], Z[tp[b, 1]]
            sup = F.mse_loss(model(za, zb), ty[b])

            if cfg.lam > 0 and len(tt):
                k = torch.randint(0, len(tt), (cfg.triple_batch,), device=dev)
                t = tt[k]
                res = (model(Z[t[:, 0]], Z[t[:, 1]])
                       + model(Z[t[:, 1]], Z[t[:, 2]])
                       + model(Z[t[:, 2]], Z[t[:, 0]]))
                con = (res ** 2).mean()
            else:
                con = torch.zeros((), device=dev)

            loss = sup + cfg.lam * con
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sup_run += float(sup) * len(b)
            con_run += float(con) * len(b)
        sched.step()

        model.eval()
        vm = eval_pairs(model, Z, va_pairs, y) if len(va_pairs) else {"pair_spearman": 0.0}
        hist.append({"epoch": ep, "sup": sup_run / len(tp),
                     "con": con_run / len(tp), **vm})
        if vm["pair_spearman"] > best + 1e-4:
            best = vm["pair_spearman"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    res = {
        "arch": cfg.arch, "lam": cfg.lam, "n_labels": n_lab, "split": cfg.split,
        # requested budget, constant across seeds; n_labels is what the split
        # actually allowed, which varies because the training set does
        "budget": "all" if cfg.n_labels <= 0 else str(cfg.n_labels),
        "seed": cfg.seed,
        "n_train": len(tr_all), "n_unlabelled": len(unlabelled),
        "n_val": len(va), "n_test": len(te), "n_train_pairs": len(tr_pairs),
        "n_triples": len(triples), "epochs_run": len(hist),
        **eval_pairs(model, Z, te_pairs, y),
        **eval_sequences(model, Z, te, labelled, y, rng=rng),
        "test_loop_violation": loop_violation(model, Z, te_triples),
        "test_antisym_violation": antisym_violation(model, Z, te_pairs),
        "val_pair_spearman": best,
    }
    res["split_info"] = split_info
    if cfg.history:
        res["history"] = hist
    return res


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(ROOT, "data", "hbd2.csv"))
    p.add_argument("--esm", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--arch", default="antisym", choices=list(ARCHITECTURES))
    p.add_argument("--lam", type=float, default=0.0, help="loop-penalty weight")
    p.add_argument("--n-labels", type=int, default=-1,
                   help="labelled training sequences; -1 = all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--triple-batch", type=int, default=256)
    p.add_argument("--n-triples", type=int, default=50000)
    p.add_argument("--max-train-pairs", type=int, default=20000)
    p.add_argument("--triples-use-unlabelled", type=int, default=1)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--split", default="position",
                   choices=["position", "random", "spot_to_block"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--history", type=int, default=0)
    p.add_argument("--out", default="")
    return p


if __name__ == "__main__":
    cfg = build_argparser().parse_args()
    r = run(cfg)
    print(json.dumps(r, indent=2))
    if cfg.out:
        os.makedirs(os.path.dirname(cfg.out), exist_ok=True)
        with open(cfg.out, "w") as f:
            json.dump(r, f, indent=2)
