"""Semi-supervised VAE over frozen ESM-2 embeddings, then an antisymmetric
pairwise head on the latent.

Motivation
----------
The loop-penalty experiment failed because triples add no information: they
recombine labels that are already known. Unlabelled *sequences*, by contrast,
do carry information the labels do not -- the shape of the embedding manifold --
and a generative model can use it without any label at all. That is the
difference between this and the consistency penalty.

The concrete benefit is dimensionality. At 3 labels per complex, fitting a head
on 480-dimensional frozen features overfits immediately. Compressing to a
16-32 dimensional latent learned without labels is a real remedy.

Stage A (no labels)
    z  = frozen ESM-2 embedding
    w ~ q(w|z) = N(mu(z), sigma(z))        encoder
    z' = p(z|w)                            decoder
    w2 = mu(z')                            re-encode

    L = ||z - z'||^2                       reconstruction
      + beta  * KL(q(w|z) || N(0,I))       Gaussian prior
      + gamma * ||w - w2||^2               encode/decode/encode cross-check
      + delta * off-diagonal cov(w)        disentanglement proxy

Stage B (few labels)
    f(a,b) = g([w_a,w_b]) - g([w_b,w_a])   antisymmetric by construction

Only the training split is used to fit the VAE, so no test embedding ever
influences the representation.

    python src/vae.py --stage skempi --labels-per-group 3 --seed 0
    python src/vae.py --stage skempi --labels-per-group 3 --seed 0 --gamma 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D                                        # noqa: E402
from embed import embeddings                            # noqa: E402
from finetune import (load_hbd2, load_skempi, sample_pairs,  # noqa: E402
                      split_groups, split_within)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class EmbeddingVAE(nn.Module):
    def __init__(self, dim, latent=16, hidden=256, dropout=0.0):
        super().__init__()
        self.latent = latent
        self.enc = nn.Sequential(
            nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.to_mu = nn.Linear(hidden, latent)
        self.to_logvar = nn.Linear(hidden, latent)
        self.dec = nn.Sequential(
            nn.Linear(latent, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, dim))

    def encode(self, z):
        h = self.enc(z)
        return self.to_mu(h), self.to_logvar(h).clamp(-8, 8)

    def forward(self, z):
        mu, logvar = self.encode(z)
        w = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        z_hat = self.dec(w)
        mu2, _ = self.encode(z_hat)              # the cross-check encoding
        return mu, logvar, w, z_hat, mu2


class AntisymHead(nn.Module):
    """f(a,b) = g([w_a,w_b]) - g([w_b,w_a]); antisymmetric for any weights."""

    def __init__(self, dim, hidden=128, dropout=0.1):
        super().__init__()
        self.g = nn.Sequential(
            nn.Linear(2 * dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, wa, wb):
        return (self.g(torch.cat([wa, wb], -1))
                - self.g(torch.cat([wb, wa], -1))).squeeze(-1)


def off_diagonal_penalty(w):
    """Disentanglement proxy: decorrelate latent dimensions in the batch.

    A cheap stand-in for the total-correlation term of a beta-TCVAE. Scale-free
    because it works on the correlation rather than the covariance matrix.
    """
    if len(w) < 3:
        return torch.zeros((), device=w.device)
    wc = w - w.mean(0, keepdim=True)
    sd = wc.std(0, keepdim=True).clamp(min=1e-4)
    c = (wc / sd).T @ (wc / sd) / len(w)
    off = c - torch.diag(torch.diag(c))
    return (off ** 2).sum() / max(w.shape[1] * (w.shape[1] - 1), 1)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def eval_pairs(head, W, pairs, y):
    if len(pairs) == 0:
        return {}
    pred = head(W[pairs[:, 0]], W[pairs[:, 1]]).cpu().numpy()
    true = y[pairs[:, 1]] - y[pairs[:, 0]]
    out = {"pair_spearman": float(spearmanr(pred, true).statistic),
           "pair_rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
           "pred_sd": float(pred.std())}
    return out


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["skempi", "hbd2"], default="skempi")
    p.add_argument("--esm", default="facebook/esm2_t12_35M_UR50D",
                   help="frozen encoder; the smallest cached ESM-2 by default")
    p.add_argument("--latent", type=int, default=16)
    p.add_argument("--beta", type=float, default=1.0, help="KL weight")
    p.add_argument("--gamma", type=float, default=1.0, help="cross-check weight")
    p.add_argument("--delta", type=float, default=1.0,
                   help="disentanglement weight")
    p.add_argument("--no-vae", type=int, default=0,
                   help="control arm: head straight on the raw embedding")
    p.add_argument("--vae-epochs", type=int, default=300)
    p.add_argument("--head-epochs", type=int, default=400)
    p.add_argument("--patience", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--labels-per-group", type=int, default=-1)
    p.add_argument("--n-labels", type=int, default=-1)
    p.add_argument("--max-len", type=int, default=300)
    p.add_argument("--min-group", type=int, default=6)
    p.add_argument("--max-train-pairs", type=int, default=60000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    dev = a.device if torch.cuda.is_available() else "cpu"

    if a.stage == "skempi":
        df = load_skempi(os.path.join(ROOT, "data", "skempi.csv"),
                         a.max_len, a.min_group)
        tr_g, va_g, te_g = split_groups(df, a.seed)
        split = df.group.map(lambda g: "train" if g in tr_g else
                             ("val" if g in va_g else "test")).to_numpy()
    else:
        df = load_hbd2(os.path.join(ROOT, "data", "hbd2.csv"))
        split = split_within(df, a.seed)
    df = df.reset_index(drop=True)
    tr, va, te = split == "train", split == "val", split == "test"

    tr_labelled = tr.copy()
    if a.labels_per_group > 0:
        keep = []
        for _, g in df[tr].groupby("group"):
            ix = g.index.to_numpy()
            keep.append(rng.choice(ix, min(a.labels_per_group, len(ix)),
                                   replace=False))
        tr_labelled = np.zeros(len(df), bool)
        tr_labelled[np.concatenate(keep)] = True
    elif a.n_labels > 0:
        ti = np.where(tr)[0]
        tr_labelled = np.zeros(len(df), bool)
        tr_labelled[rng.choice(ti, min(a.n_labels, len(ti)),
                               replace=False)] = True

    emb = embeddings(df.sequence.tolist(), a.esm, device=dev)
    Z = torch.tensor(emb, dtype=torch.float32, device=dev)
    # standardise using TRAIN rows only -- no test statistics leak in
    m, s = Z[tr].mean(0, keepdim=True), Z[tr].std(0, keepdim=True)
    Z = (Z - m) / (s + 1e-6)

    tr_pairs = sample_pairs(df, tr_labelled, rng, a.max_train_pairs)
    va_pairs = sample_pairs(df, va, rng, 3000)
    te_pairs = sample_pairs(df, te, rng, 8000)
    y = df.y.to_numpy()
    ty = torch.tensor(y, dtype=torch.float32, device=dev)

    print(f"stage={a.stage} latent={a.latent} beta={a.beta} gamma={a.gamma} "
          f"delta={a.delta} no_vae={a.no_vae} seed={a.seed}")
    print(f"  train {tr.sum()} (labelled {tr_labelled.sum()}) "
          f"val {va.sum()} test {te.sum()}  pairs {len(tr_pairs)}")

    t0 = time.time()
    vae_log = []

    if a.no_vae:
        W = Z
        rep_dim = Z.shape[1]
    else:
        # ---------------- STAGE A: unsupervised, labels never touched -------
        vae = EmbeddingVAE(Z.shape[1], a.latent).to(dev)
        opt = torch.optim.AdamW(vae.parameters(), lr=a.lr, weight_decay=1e-4)
        Ztr = Z[tr]
        for ep in range(a.vae_epochs):
            vae.train()
            perm = torch.randperm(len(Ztr), device=dev)
            tot = collect = 0.0
            for i in range(0, len(Ztr), a.batch):
                zb = Ztr[perm[i:i + a.batch]]
                mu, logvar, w, z_hat, mu2 = vae(zb)
                rec = F.mse_loss(z_hat, zb)
                kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())
                      ).sum(1).mean() / Z.shape[1]
                cyc = F.mse_loss(mu2, w)
                dis = off_diagonal_penalty(w)
                loss = rec + a.beta * kl + a.gamma * cyc + a.delta * dis
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                opt.step()
                tot += float(loss) * len(zb)
                collect += len(zb)
            if ep % 50 == 0 or ep == a.vae_epochs - 1:
                vae_log.append({"epoch": ep, "loss": tot / collect,
                                "rec": float(rec), "kl": float(kl),
                                "cyc": float(cyc), "dis": float(dis)})
                print(f"  [vae] ep{ep} loss={tot/collect:.4f} rec={float(rec):.4f} "
                      f"kl={float(kl):.4f} cyc={float(cyc):.5f} "
                      f"dis={float(dis):.5f} ({time.time()-t0:.0f}s)", flush=True)

        vae.eval()
        with torch.no_grad():
            W = vae.encode(Z)[0]            # posterior mean as the feature
            active = (W.std(0) > 1e-3).sum().item()
        rep_dim = a.latent
        print(f"  latent: {active}/{a.latent} dimensions active "
              f"(posterior collapse check)")

    # ---------------- STAGE B: supervised head on the representation -------
    head = AntisymHead(rep_dim).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    tp = torch.tensor(tr_pairs, device=dev)
    target = ty[tp[:, 1]] - ty[tp[:, 0]]

    best, best_state, best_ep = -np.inf, None, -1
    for ep in range(a.head_epochs):
        head.train()
        perm = torch.randperm(len(tp), device=dev)
        for i in range(0, len(tp), a.batch):
            b = perm[i:i + a.batch]
            loss = F.mse_loss(head(W[tp[b, 0]], W[tp[b, 1]]), target[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        vm = eval_pairs(head, W, va_pairs, y)
        sc = vm.get("pair_spearman", -np.inf)
        if sc > best + 1e-4:
            best, best_ep = sc, ep
            best_state = {k: v.detach().clone()
                          for k, v in head.state_dict().items()}
        elif ep - best_ep >= a.patience:
            break
    if best_state:
        head.load_state_dict(best_state)
    head.eval()
    test = eval_pairs(head, W, te_pairs, y)

    rec_out = {"stage": a.stage, "method": "raw" if a.no_vae else "vae",
               "latent": None if a.no_vae else a.latent,
               "beta": a.beta, "gamma": a.gamma, "delta": a.delta,
               "seed": a.seed, "labels_per_group": a.labels_per_group,
               "n_labels": int(tr_labelled.sum()), "rep_dim": rep_dim,
               "head_best_epoch": best_ep, "val_pair_spearman": best,
               **{f"test_{k}": v for k, v in test.items()},
               "minutes": round((time.time() - t0) / 60, 2)}
    print("\nTEST " + json.dumps({k: v for k, v in rec_out.items()
                                  if k.startswith("test_")}, indent=2))

    out_dir = os.path.join(ROOT, "results", f"vae_{a.stage}")
    os.makedirs(out_dir, exist_ok=True)
    budget = (f"k{a.labels_per_group}" if a.labels_per_group > 0
              else (f"n{a.n_labels}" if a.n_labels > 0 else "all"))
    name = ("raw" if a.no_vae else
            f"vae_L{a.latent}_b{a.beta}_g{a.gamma}_d{a.delta}")
    with open(os.path.join(out_dir, f"result_{name}_{budget}_seed{a.seed}.json"),
              "w") as f:
        json.dump({"result": rec_out, "vae_log": vae_log}, f, indent=2)
    print(f"wrote {out_dir}/result_{name}_{budget}_seed{a.seed}.json")


if __name__ == "__main__":
    main()
