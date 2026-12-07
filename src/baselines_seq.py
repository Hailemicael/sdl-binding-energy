"""Sequence-model baselines: LSTM and GRU, with no pretraining.

These answer a question the ESM-2 runs cannot: how much of the performance comes
from pretraining, and how much from the architecture plus the labels? A plain
recurrent encoder trained from scratch on the same splits is the standard
control. If it matches the fine-tuned ESM-2, the pretraining bought nothing.

Everything is deliberately shared with src/finetune.py -- the same data loading,
the same group-wise splits, the same label budgets, the same pair/triple
sampling, the same loop penalty, the same metrics -- so the only difference is
the encoder. Run with the same --seed to get the same split and the same
labelled subset, which makes the comparison paired.

    python src/baselines_seq.py --stage skempi --encoder lstm --seed 0
    python src/baselines_seq.py --stage skempi --encoder gru  --lam 10 --seed 0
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune import (evaluate, load_hbd2, load_skempi,  # noqa: E402
                      sample_pairs, sample_triples, split_groups, split_within)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AA = "ACDEFGHIKLMNPQRSTVWY"
STOI = {a: i + 1 for i, a in enumerate(AA)}          # 0 = padding


def encode_batch(seqs: list[str], max_len: int, device) -> torch.Tensor:
    x = torch.zeros(len(seqs), max_len, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids = [STOI.get(c, 0) for c in s[:max_len]]
        x[i, :len(ids)] = torch.tensor(ids)
    return x.to(device)


class RecurrentPairModel(nn.Module):
    """Embedding -> bi-LSTM/GRU -> masked mean pool -> antisymmetric head.

    The head is identical to the ESM-2 model's, so f(a,b) = -f(b,a) holds
    exactly here too. Only the encoder differs.
    """

    def __init__(self, kind="lstm", emb=64, hidden=192, layers=2,
                 head_hidden=256, dropout=0.1, arch="antisym"):
        super().__init__()
        self.arch = arch
        self.emb = nn.Embedding(len(AA) + 1, emb, padding_idx=0)
        rnn = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn(emb, hidden, num_layers=layers, batch_first=True,
                       bidirectional=True,
                       dropout=dropout if layers > 1 else 0.0)
        dim = 2 * hidden
        d_in = dim if arch == "siamese" else 2 * dim
        self.g = nn.Sequential(
            nn.Linear(d_in, head_hidden), nn.LayerNorm(head_hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, head_hidden), nn.LayerNorm(head_hidden),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_hidden, 1))

    def encode(self, ids, mask=None):
        m = (ids != 0).unsqueeze(-1).float()
        h, _ = self.rnn(self.emb(ids))
        return (h * m).sum(1) / m.sum(1).clamp(min=1e-6)

    def pair(self, za, zb):
        if self.arch == "siamese":
            return (self.g(zb) - self.g(za)).squeeze(-1)
        fwd = self.g(torch.cat([za, zb], -1))
        if self.arch == "freeform":
            return fwd.squeeze(-1)
        rev = self.g(torch.cat([zb, za], -1))
        return (fwd - rev).squeeze(-1)


class TokenEncoder:
    """Same interface as finetune.Encoder, so evaluate() is reused as-is."""

    def __init__(self, seqs, device, max_len):
        self.ids = encode_batch(list(seqs), max_len, device)
        self.mask = (self.ids != 0).long()

    def __call__(self, model, flat_idx):
        uniq, inv = np.unique(flat_idx, return_inverse=True)
        u = torch.as_tensor(uniq, device=self.ids.device)
        z = model.encode(self.ids[u])
        return z[torch.as_tensor(inv, device=z.device)]


def pair_forward(model, enc, idx_pairs):
    z = enc(model, idx_pairs.reshape(-1)).view(len(idx_pairs), 2, -1)
    return model.pair(z[:, 0], z[:, 1])


def triple_residual(model, enc, idx_triples):
    z = enc(model, idx_triples.reshape(-1)).view(len(idx_triples), 3, -1)
    a, b, c = z[:, 0], z[:, 1], z[:, 2]
    return model.pair(a, b) + model.pair(b, c) + model.pair(c, a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["skempi", "hbd2"], default="skempi")
    p.add_argument("--encoder", choices=["lstm", "gru"], default="lstm")
    p.add_argument("--arch", default="antisym",
                   choices=["antisym", "siamese", "freeform"])
    p.add_argument("--lam", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--batch-pairs", type=int, default=64)
    p.add_argument("--batch-triples", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--max-len", type=int, default=300)
    p.add_argument("--min-group", type=int, default=6)
    p.add_argument("--labels-per-group", type=int, default=-1)
    p.add_argument("--n-labels", type=int, default=-1)
    p.add_argument("--max-train-pairs", type=int, default=60000)
    p.add_argument("--n-triples", type=int, default=40000)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    dev = a.device if torch.cuda.is_available() else "cpu"

    # identical data path to finetune.py, so splits match seed for seed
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
        tr_labelled[rng.choice(ti, min(a.n_labels, len(ti)), replace=False)] = True

    tr_pairs = sample_pairs(df, tr_labelled, rng, a.max_train_pairs)
    va_pairs = sample_pairs(df, va, rng, 3000)
    te_pairs = sample_pairs(df, te, rng, 8000)
    triples = sample_triples(df, tr, rng, a.n_triples)
    te_triples = sample_triples(df, te, rng, 2000)

    print(f"stage={a.stage} encoder={a.encoder} arch={a.arch} lam={a.lam} "
          f"seed={a.seed}")
    print(f"  train {tr.sum()} (labelled {tr_labelled.sum()}) "
          f"val {va.sum()} test {te.sum()}  pairs {len(tr_pairs)}")

    enc = TokenEncoder(df.sequence.tolist(), dev, a.max_len)
    model = RecurrentPairModel(a.encoder, hidden=a.hidden, layers=a.layers,
                               arch=a.arch).to(dev)
    n_par = sum(q.numel() for q in model.parameters())
    print(f"  {a.encoder.upper()} parameters: {n_par/1e6:.2f}M "
          f"(ESM-2 35M for reference)")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr,
                            weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.epochs * a.steps_per_epoch,
        pct_start=0.1)

    y = torch.tensor(df.y.to_numpy(), dtype=torch.float32, device=dev)
    out_dir = os.path.join(ROOT, "results", f"ft_{a.stage}")
    os.makedirs(out_dir, exist_ok=True)
    budget = (f"k{a.labels_per_group}" if a.labels_per_group > 0
              else (f"n{a.n_labels}" if a.n_labels > 0 else "all"))
    tag = f"{a.encoder}_{a.arch}_lam{a.lam}_{budget}_seed{a.seed}"
    ckpt = os.path.join(out_dir, f"best_{tag}.pt")

    # evaluate() calls finetune.pair_forward on the model, so patch the module
    # level helpers it resolves to use the recurrent versions.
    import finetune as FT
    FT.pair_forward, FT.triple_residual = pair_forward, triple_residual

    best, best_ep, hist, t0 = -np.inf, -1, [], time.time()
    for ep in range(a.epochs):
        model.train()
        sup_run = con_run = 0.0
        for _ in range(a.steps_per_epoch):
            pb = tr_pairs[rng.choice(len(tr_pairs), a.batch_pairs,
                                     replace=len(tr_pairs) < a.batch_pairs)]
            pred = pair_forward(model, enc, pb)
            sup = F.mse_loss(pred, y[pb[:, 1]] - y[pb[:, 0]])
            if a.lam > 0 and len(triples):
                tb = triples[rng.choice(len(triples), a.batch_triples)]
                con = (triple_residual(model, enc, tb) ** 2).mean()
            else:
                con = torch.zeros((), device=dev)
            loss = sup + a.lam * con
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            sup_run += float(sup)
            con_run += float(con)

        vm = evaluate(model, enc, df, va_pairs, np.zeros((0, 3), np.int64))
        score = vm.get("group_spearman_mean", float("nan"))
        if not np.isfinite(score):
            score = vm.get("pair_spearman", -np.inf)
        hist.append({"epoch": ep, "sup": sup_run / a.steps_per_epoch,
                     "con": con_run / a.steps_per_epoch, **vm})
        print(f"  ep{ep} sup={sup_run/a.steps_per_epoch:.3f} "
              f"con={con_run/a.steps_per_epoch:.3f} "
              f"val_group_rho={vm.get('group_spearman_mean', float('nan')):+.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if score > best + 1e-4:
            best, best_ep = score, ep
            torch.save({"model": model.state_dict(), "args": vars(a)}, ckpt)
        elif ep - best_ep >= a.patience:
            print(f"  early stop at ep{ep} (best ep{best_ep})")
            break

    model.load_state_dict(torch.load(ckpt, map_location=dev)["model"])
    test = evaluate(model, enc, df, te_pairs, te_triples)
    rec = {"stage": a.stage, "model": a.encoder, "params_M": round(n_par/1e6, 2),
           "arch": a.arch, "lam": a.lam, "seed": a.seed,
           "labels_per_group": a.labels_per_group,
           "n_labels": int(tr_labelled.sum()), "best_epoch": best_ep,
           "val_score": best,
           **{f"test_{k}": v for k, v in test.items()},
           "minutes": round((time.time() - t0) / 60, 1)}
    print("\nTEST " + json.dumps({k: v for k, v in rec.items()
                                  if k.startswith("test_")}, indent=2))
    with open(os.path.join(out_dir, f"result_{tag}.json"), "w") as f:
        json.dump({"result": rec, "history": hist}, f, indent=2)
    print(f"wrote {out_dir}/result_{tag}.json  ({rec['minutes']} min)")


if __name__ == "__main__":
    main()
