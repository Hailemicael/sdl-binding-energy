"""Can a model trained on single mutations rank unmeasured COMBINATIONS?

The reframing
-------------
data/hbd2.csv is not a peptide library. It is the complete single-mutation
scan of one 13-mer, VFCPRRYKQIGTC: all 13 x 19 = 247 single mutants, 33
multi-point variants, and the wild type. Three consequences, each of which
rules out a design we tried first:

1. Free-form generation is meaningless. 281 sequences that differ from one
   scaffold by one residue carry almost no sequence variation. A sequence VAE
   trained on them learns the constant: src/generate.py reaches 0.830 test
   residue accuracy, while "always emit the wild type" reaches 0.864, and the
   decoder's single generated sequence IS the wild type. Reported, not hidden.

2. There is nothing to generate at the single-mutation level. Every one of the
   247 single mutants already has a measured energy.

3. The only unmeasured region is combinations -- 28,158 double mutants, and
   more beyond. The 33 block variants are the only measurements of how
   mutations combine, so they are the only honest test set.

The experiment
--------------
    train:  247 single mutants + wild type
    test:   33 multi-point variants (held out entirely)

and the thing to beat is not another network, it is addition:

    additive(s) = sum over mutated positions i of ddG_measured(single at i)

The additive baseline has zero fitted parameters and uses the ground-truth
single-mutant energies. If a learned model cannot beat it, the model has
learned nothing about epistasis and ranking the 28,158 doubles is not
supported by any evidence. That is the claim this file tests.

Spearman is reported on all 33 held-out variants and separately on the 22
with Hamming distance < 13, because the 11 distance-13 variants are complete
scrambles -- a different regime, and one where "sum of singles" has no reason
to hold.

    python src/combine.py
    python src/combine.py --enumerate-doubles      # rank the unmeasured space
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AAS = "ACDEFGHIKLMNPQRSTVWY"


def mutated_positions(s: str, wt: str) -> list[int]:
    return [i for i, (a, b) in enumerate(zip(s, wt)) if a != b]


def load():
    d = pd.read_csv(os.path.join(ROOT, "data", "hbd2.csv"))
    wt_row = d[d.kind.astype(str).str.lower() == "wt"].iloc[0]
    wt, e_wt = wt_row.sequence, float(wt_row.energy)
    d["ddg"] = d.energy.astype(float) - e_wt
    d["ham"] = [len(mutated_positions(s, wt)) for s in d.sequence]
    return d, wt, e_wt


def additive_table(singles: pd.DataFrame, wt: str) -> dict:
    """(position, residue) -> measured ddG of that single mutation."""
    t = {}
    for s, g in zip(singles.sequence, singles.ddg):
        (i,) = mutated_positions(s, wt)
        t[(i, s[i])] = float(g)
    return t


def additive_predict(seqs, wt, table):
    out, missing = [], 0
    for s in seqs:
        tot, ok = 0.0, True
        for i in mutated_positions(s, wt):
            if (i, s[i]) in table:
                tot += table[(i, s[i])]
            else:
                ok = False
        out.append(tot if ok else np.nan)
        missing += (not ok)
    return np.array(out), missing


# --------------------------------------------------------------------------- #
# learned models on frozen ESM-2 features


def frozen_features(seqs, name, device):
    from transformers import AutoTokenizer, EsmModel
    tok = AutoTokenizer.from_pretrained(name)
    mod = EsmModel.from_pretrained(name).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), 128):
            enc = tok(list(seqs[i:i + 128]), padding=True,
                      return_tensors="pt").to(device)
            h = mod(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu())
    return torch.cat(out)


def ridge(Xtr, ytr, Xte, alpha):
    """Closed-form ridge. No iteration, no seed, nothing to tune by peeking."""
    X = torch.cat([Xtr, torch.ones(len(Xtr), 1)], 1).double()
    y = torch.as_tensor(ytr, dtype=torch.float64)
    A = X.T @ X + alpha * torch.eye(X.shape[1], dtype=torch.float64)
    w = torch.linalg.solve(A, X.T @ y)
    Z = torch.cat([Xte, torch.ones(len(Xte), 1)], 1).double()
    return (Z @ w).numpy()


class MLP(nn.Module):
    def __init__(self, dim, hidden=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xte, seed, epochs=300, lr=1e-3):
    torch.manual_seed(seed)
    m = MLP(Xtr.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    y = torch.as_tensor(ytr, dtype=torch.float32)
    mu, sd = y.mean(), y.std()
    yn = (y - mu) / sd
    for _ in range(epochs):
        m.train()
        p = torch.randperm(len(Xtr))
        for s in range(0, len(Xtr), 32):
            b = p[s:s + 32]
            loss = F.mse_loss(m(Xtr[b]), yn[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        return (m(Xte) * sd + mu).numpy()


# --------------------------------------------------------------------------- #


def report(name, pred, truth, ham, rows):
    ok = np.isfinite(pred)
    r_all = spearmanr(pred[ok], truth[ok]).statistic
    sub = ok & (ham < 13)
    r_sub = spearmanr(pred[sub], truth[sub]).statistic if sub.sum() > 2 else np.nan
    rows.append({"model": name, "n": int(ok.sum()),
                 "rho_all": round(float(r_all), 3),
                 "rho_ham_lt13": round(float(r_sub), 3)})
    print(f"  {name:<34} rho(all {int(ok.sum())}) = {r_all:+.3f}"
          f"   rho(ham<13, {int(sub.sum())}) = {r_sub:+.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--esm", default="facebook/esm2_t12_35M_UR50D")
    p.add_argument("--alpha", type=float, default=10.0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--enumerate-doubles", action="store_true")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"

    d, wt, e_wt = load()
    singles = d[d.ham == 1]
    multi = d[d.ham >= 2]
    print(f"wild type {wt}   energy {e_wt:+.2f} kcal/mol")
    print(f"train: {len(singles)} single mutants + wild type")
    print(f"test:  {len(multi)} multi-point variants, "
          f"Hamming {multi.ham.min()}-{multi.ham.max()}\n")

    table = additive_table(singles, wt)
    truth = multi.ddg.to_numpy()
    ham = multi.ham.to_numpy()
    rows = []

    print("held-out ranking of the 33 combinations:")
    add, missing = additive_predict(multi.sequence, wt, table)
    report("additive (sum of singles)", add, truth, ham, rows)
    if missing:
        print(f"      ({missing} variants contained an unmeasured residue)")

    # learned models see the same singles, as sequences, with no additive hint
    tr_seqs = list(singles.sequence) + [wt]
    tr_y = np.concatenate([singles.ddg.to_numpy(), [0.0]])
    feats = frozen_features(tr_seqs + list(multi.sequence), a.esm, dev)
    Xtr, Xte = feats[:len(tr_seqs)], feats[len(tr_seqs):]
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    report(f"frozen ESM-2 + ridge (a={a.alpha:g})",
           ridge(Xtr, tr_y, Xte, a.alpha), truth, ham, rows)

    mlps = np.stack([train_mlp(Xtr, tr_y, Xte, s) for s in range(a.seeds)])
    for s in range(a.seeds):
        report(f"frozen ESM-2 + MLP (seed {s})", mlps[s], truth, ham, rows)
    report(f"frozen ESM-2 + MLP (mean of {a.seeds})",
           mlps.mean(0), truth, ham, rows)

    print("\nreading: the additive baseline uses the ground-truth single-mutant")
    print("energies and fits nothing. A learned model only earns the right to")
    print("rank unmeasured combinations if it beats that number.")

    out = {"wt": wt, "e_wt": e_wt, "n_train": len(tr_seqs),
           "n_test": len(multi), "results": rows}

    # ---------------------------- enumeration ------------------------------ #
    if a.enumerate_doubles:
        print(f"\nenumerating all double mutants of {wt} ...")
        cand = []
        for i, j in itertools.combinations(range(len(wt)), 2):
            for ai in AAS:
                if ai == wt[i]:
                    continue
                for aj in AAS:
                    if aj == wt[j]:
                        continue
                    s = list(wt)
                    s[i], s[j] = ai, aj
                    cand.append("".join(s))
        print(f"  {len(cand)} doubles")
        padd, _ = additive_predict(cand, wt, table)
        fc = frozen_features(cand, a.esm, dev)
        fc = (fc - mu) / sd
        pmlp = np.stack([train_mlp(Xtr, tr_y, fc, s) for s in range(a.seeds)]
                        ).mean(0)
        agree = spearmanr(padd, pmlp).statistic
        print(f"  additive vs learned agreement over the full space: "
              f"rho = {agree:+.3f}")
        order = np.argsort(padd)
        print(f"\n  top {a.top} doubles by the additive prediction "
              f"(lower ddG = tighter):")
        for k in order[:a.top]:
            print(f"    {cand[k]}  additive {padd[k]:+7.2f}   "
                  f"learned {pmlp[k]:+7.2f}")
        out["enumeration"] = {
            "n_doubles": len(cand), "additive_vs_learned_rho": float(agree),
            "top": [{"sequence": cand[k], "additive": float(padd[k]),
                     "learned": float(pmlp[k])} for k in order[:a.top]]}
        print("\n  These are ranked proposals for simulation. The hBD-2 labels")
        print("  have a measured reliability ceiling near rho = 0.5-0.7, so no")
        print("  ranking of this space can be trusted beyond that.")

    os.makedirs(os.path.join(ROOT, "results", "combine"), exist_ok=True)
    f = os.path.join(ROOT, "results", "combine", "result.json")
    with open(f, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {f}")


if __name__ == "__main__":
    main()
