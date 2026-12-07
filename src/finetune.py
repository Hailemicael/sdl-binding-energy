"""Two-stage fine-tuning of ESM-2 with the antisymmetric pairwise head.

Stage 1 trains on SKEMPI 2.0, where the labels are experimentally measured
ddG, so the consistency hypothesis can be tested on labels that are known to
be sound. Stage 2 initialises from the stage-1 checkpoint and fine-tunes on
the hBD-2 MM-GBSA set.

Unlike src/train.py the encoder is *not* frozen: ESM-2 is fine-tuned end to
end together with the head.

Data model
----------
Everything is (group, sequence, y). A group is a set of sequences whose labels
are mutually comparable -- one PDB complex for SKEMPI, the single peptide set
for hBD-2. Pairs and loop triples are sampled strictly *within* a group,
because a ddG measured against one complex says nothing about another.

  stage 1:  python src/finetune.py --stage skempi
  stage 2:  python src/finetune.py --stage hbd2 \
                --init results/ft_skempi/best.pt
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import AutoTokenizer, EsmModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_skempi(path: str, max_len: int, min_group: int) -> pd.DataFrame:
    """One row per sequence: the wild type (y=0) plus every mutant (y=ddG)."""
    d = pd.read_csv(path)
    d = d[d.wt_seq.str.len() <= max_len]
    rows = []
    for cx, g in d.groupby("complex"):
        rows.append({"group": cx, "sequence": g.wt_seq.iloc[0], "y": 0.0,
                     "is_wt": 1})
        for _, r in g.iterrows():
            rows.append({"group": cx, "sequence": r.mut_seq, "y": float(r.ddg),
                         "is_wt": 0})
    out = pd.DataFrame(rows).drop_duplicates(["group", "sequence"])
    keep = out.groupby("group").size()
    out = out[out.group.isin(keep[keep >= min_group].index)]
    return out.reset_index(drop=True)


def load_hbd2(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    return pd.DataFrame({"group": "hbd2", "sequence": d.sequence,
                         "y": d.energy.astype(float),
                         "is_wt": (d.kind.astype(str).str.lower() == "wt").astype(int)})


def split_groups(df: pd.DataFrame, seed: int, test_frac=0.2, val_frac=0.15):
    """Hold out whole groups. No complex appears on two sides."""
    rng = np.random.default_rng(seed)
    gs = np.array(sorted(df.group.unique()))
    rng.shuffle(gs)
    n_te = max(1, int(round(test_frac * len(gs))))
    n_va = max(1, int(round(val_frac * len(gs))))
    return (set(gs[n_te + n_va:]), set(gs[n_te:n_te + n_va]), set(gs[:n_te]))


def split_within(df: pd.DataFrame, seed: int, test_frac=0.2, val_frac=0.15):
    """Single-group fallback (hBD-2): split sequences, not groups."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_te = int(round(test_frac * len(df)))
    n_va = int(round(val_frac * len(df)))
    s = np.array(["train"] * len(df), dtype=object)
    s[idx[:n_te]] = "test"
    s[idx[n_te:n_te + n_va]] = "val"
    return s


def sample_pairs(df: pd.DataFrame, mask, rng, n):
    """Ordered within-group index pairs drawn from rows where mask is True."""
    out = []
    for _, g in df[mask].groupby("group"):
        ix = g.index.to_numpy()
        if len(ix) < 2:
            continue
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                out.append((ix[a], ix[b]))
    out = np.array(out, dtype=np.int64) if out else np.zeros((0, 2), np.int64)
    if n and len(out) > n:
        out = out[rng.choice(len(out), n, replace=False)]
    return out


def sample_triples(df: pd.DataFrame, mask, rng, n):
    """Within-group triples for the loop penalty. Labels are never used."""
    groups = [g.index.to_numpy() for _, g in df[mask].groupby("group")
              if len(g) >= 3]
    if not groups:
        return np.zeros((0, 3), np.int64)
    sizes = np.array([len(g) for g in groups], dtype=float)
    pick = rng.choice(len(groups), size=n, p=sizes / sizes.sum())
    out = np.empty((n, 3), dtype=np.int64)
    for i, gi in enumerate(pick):
        out[i] = groups[gi][rng.choice(len(groups[gi]), 3, replace=False)]
    return out


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class AntisymESM(nn.Module):
    """f(a,b) = g([z_a,z_b]) - g([z_b,z_a]), so f(a,b) = -f(b,a) exactly."""

    def __init__(self, esm_name: str, hidden=256, dropout=0.1,
                 freeze_layers=0, arch="antisym"):
        super().__init__()
        self.esm = EsmModel.from_pretrained(esm_name, add_pooling_layer=False)
        dim = self.esm.config.hidden_size
        self.arch = arch
        self.esm.embeddings.requires_grad_(False)
        for i, layer in enumerate(self.esm.encoder.layer):
            if i < freeze_layers:
                layer.requires_grad_(False)
        d_in = dim if arch == "siamese" else 2 * dim
        self.g = nn.Sequential(
            nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def encode(self, ids, mask):
        h = self.esm(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        m[:, 0] = 0                                    # drop BOS
        idx = mask.sum(1) - 1
        m[torch.arange(len(ids), device=ids.device), idx] = 0   # drop EOS
        return (h * m).sum(1) / m.sum(1).clamp(min=1e-6)

    def pair(self, za, zb):
        if self.arch == "siamese":
            return (self.g(zb) - self.g(za)).squeeze(-1)
        fwd = self.g(torch.cat([za, zb], -1))
        if self.arch == "freeform":
            return fwd.squeeze(-1)
        rev = self.g(torch.cat([zb, za], -1))
        return (fwd - rev).squeeze(-1)


# --------------------------------------------------------------------------- #
# batching
# --------------------------------------------------------------------------- #
class Encoder:
    """Tokenise once, then encode only the unique sequences a batch needs."""

    def __init__(self, tok, seqs, device, max_len):
        enc = tok(list(seqs), padding=True, truncation=True,
                  max_length=max_len + 2, return_tensors="pt")
        self.ids = enc["input_ids"].to(device)
        self.mask = enc["attention_mask"].to(device)

    def __call__(self, model, flat_idx):
        uniq, inv = np.unique(flat_idx, return_inverse=True)
        u = torch.as_tensor(uniq, device=self.ids.device)
        z = model.encode(self.ids[u], self.mask[u])
        return z[torch.as_tensor(inv, device=z.device)]


def pair_forward(model, enc, idx_pairs):
    z = enc(model, idx_pairs.reshape(-1))
    z = z.view(len(idx_pairs), 2, -1)
    return model.pair(z[:, 0], z[:, 1])


def triple_residual(model, enc, idx_triples):
    z = enc(model, idx_triples.reshape(-1))
    z = z.view(len(idx_triples), 3, -1)
    a, b, c = z[:, 0], z[:, 1], z[:, 2]
    return model.pair(a, b) + model.pair(b, c) + model.pair(c, a)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, enc, df, pairs, triples, chunk=32):
    model.eval()
    if len(pairs) == 0:
        return {}
    pred = []
    for s in range(0, len(pairs), chunk):
        pred.append(pair_forward(model, enc, pairs[s:s + chunk]).float().cpu().numpy())
    pred = np.concatenate(pred)
    y = df.y.to_numpy()
    true = y[pairs[:, 1]] - y[pairs[:, 0]]

    out = {"pair_spearman": float(spearmanr(pred, true).statistic),
           "pair_rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
           "pair_mae": float(np.mean(np.abs(pred - true)))}

    # per-group Spearman: the honest read, since ddG is only comparable in-group
    gid = df.group.to_numpy()
    rows, per = {}, []
    for k, (i, j) in enumerate(pairs):
        rows.setdefault(gid[i], []).append(k)
    for gname, ks in rows.items():
        ks = np.array(ks)
        if len(ks) >= 6 and np.std(true[ks]) > 1e-9:
            r = spearmanr(pred[ks], true[ks]).statistic
            if np.isfinite(r):
                per.append(r)
    out["group_spearman_mean"] = float(np.mean(per)) if per else float("nan")
    out["group_spearman_median"] = float(np.median(per)) if per else float("nan")
    out["n_groups_scored"] = len(per)

    if len(triples):
        res = []
        for s in range(0, len(triples), chunk):
            res.append(triple_residual(model, enc, triples[s:s + chunk]).float().cpu().numpy())
        out["loop_violation"] = float(np.sqrt(np.mean(np.concatenate(res) ** 2)))
        out["pred_sd"] = float(pred.std())
        out["norm_loop_violation"] = out["loop_violation"] / max(pred.std(), 1e-9)
    return out


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["skempi", "hbd2"], required=True)
    p.add_argument("--esm", default="facebook/esm2_t12_35M_UR50D")
    p.add_argument("--arch", default="antisym",
                   choices=["antisym", "siamese", "freeform"])
    p.add_argument("--lam", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-pairs", type=int, default=12)
    p.add_argument("--batch-triples", type=int, default=8)
    p.add_argument("--steps-per-epoch", type=int, default=250)
    p.add_argument("--lr-encoder", type=float, default=3e-5)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--freeze-layers", type=int, default=4)
    p.add_argument("--max-len", type=int, default=300)
    p.add_argument("--min-group", type=int, default=6)
    p.add_argument("--max-train-pairs", type=int, default=60000)
    p.add_argument("--n-triples", type=int, default=40000)
    p.add_argument("--n-labels", type=int, default=-1,
                   help="labelled training sequences in total; -1 = all")
    p.add_argument("--labels-per-group", type=int, default=-1,
                   help="labelled sequences kept in EVERY training group; "
                        "the scarcity knob for grouped data. Overrides "
                        "--n-labels when > 0.")
    p.add_argument("--lora-rank", type=int, default=0,
                   help="> 0: freeze ESM and train only rank-r LoRA adapters "
                        "on the attention query/value projections (+ head)")
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--init", default="", help="checkpoint to start from")
    p.add_argument("--out", default="")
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
    tr = split == "train"
    va = split == "val"
    te = split == "test"

    # Label budget. Unlabelled training rows still feed the loop penalty, which
    # is the mechanism under test, so this applies to both stages.
    tr_labelled = tr.copy()
    if a.labels_per_group > 0:
        # scarcity knob for grouped data: keep k labelled sequences in EVERY
        # training group, so every group still contributes pairs. The remaining
        # sequences stay available to the loop penalty.
        keep = []
        for _, g in df[tr].groupby("group"):
            ix = g.index.to_numpy()
            k = min(a.labels_per_group, len(ix))
            keep.append(rng.choice(ix, k, replace=False))
        tr_labelled = np.zeros(len(df), bool)
        tr_labelled[np.concatenate(keep)] = True
    elif a.n_labels > 0:
        ti = np.where(tr)[0]
        keep = rng.choice(ti, min(a.n_labels, len(ti)), replace=False)
        tr_labelled = np.zeros(len(df), bool)
        tr_labelled[keep] = True

    tr_pairs = sample_pairs(df, tr_labelled, rng, a.max_train_pairs)
    va_pairs = sample_pairs(df, va, rng, 3000)
    te_pairs = sample_pairs(df, te, rng, 8000)
    triples = sample_triples(df, tr, rng, a.n_triples)   # all train rows
    te_triples = sample_triples(df, te, rng, 2000)

    print(f"stage={a.stage} esm={a.esm} arch={a.arch} lam={a.lam} seed={a.seed}")
    print(f"  rows {len(df)}  groups {df.group.nunique()}  "
          f"train {tr.sum()} (labelled {tr_labelled.sum()}) "
          f"val {va.sum()} test {te.sum()}")
    print(f"  pairs train {len(tr_pairs)} val {len(va_pairs)} test {len(te_pairs)}"
          f"  triples {len(triples)}")

    tok = AutoTokenizer.from_pretrained(a.esm)
    enc = Encoder(tok, df.sequence.tolist(), dev, a.max_len)

    model = AntisymESM(a.esm, freeze_layers=a.freeze_layers,
                       arch=a.arch).to(dev)
    if a.init:
        sd = torch.load(a.init, map_location=dev)
        missing = model.load_state_dict(sd["model"], strict=False)
        print(f"  initialised from {a.init} ({missing})")

    if a.lora_rank > 0:
        from peft import LoraConfig, get_peft_model
        for q in model.esm.parameters():
            q.requires_grad_(False)
        model.esm = get_peft_model(model.esm, LoraConfig(
            r=a.lora_rank, lora_alpha=a.lora_alpha,
            lora_dropout=a.lora_dropout, target_modules=["query", "value"]))
        n_tr = sum(q.numel() for q in model.parameters() if q.requires_grad)
        print(f"  LoRA r={a.lora_rank}: {n_tr:,} trainable parameters "
              f"(head included)")

    head_p = list(model.g.parameters())
    enc_p = [q for q in model.esm.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": enc_p, "lr": a.lr_encoder},
         {"params": head_p, "lr": a.lr_head}], weight_decay=a.weight_decay)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[a.lr_encoder, a.lr_head], total_steps=total,
        pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    y = torch.tensor(df.y.to_numpy(), dtype=torch.float32, device=dev)
    out_dir = a.out or os.path.join(ROOT, "results", f"ft_{a.stage}")
    os.makedirs(out_dir, exist_ok=True)
    budget = (f"k{a.labels_per_group}" if a.labels_per_group > 0
              else (f"n{a.n_labels}" if a.n_labels > 0 else "all"))
    tag = f"{a.arch}_lam{a.lam}_{budget}_seed{a.seed}"
    if a.lora_rank > 0:
        tag = f"lora{a.lora_rank}_" + tag

    best, best_ep, hist, t0 = -np.inf, -1, [], time.time()
    for ep in range(a.epochs):
        model.train()
        sup_run = con_run = 0.0
        for step in range(a.steps_per_epoch):
            pb = tr_pairs[rng.choice(len(tr_pairs), a.batch_pairs,
                                     replace=len(tr_pairs) < a.batch_pairs)]
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                pred = pair_forward(model, enc, pb)
                target = y[pb[:, 1]] - y[pb[:, 0]]
                sup = F.mse_loss(pred, target)
                if a.lam > 0 and len(triples):
                    tb = triples[rng.choice(len(triples), a.batch_triples)]
                    con = (triple_residual(model, enc, tb) ** 2).mean()
                else:
                    con = torch.zeros((), device=dev)
                loss = sup + a.lam * con
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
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
              f"val_pair_rho={vm.get('pair_spearman', float('nan')):+.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

        if score > best + 1e-4:
            best, best_ep = score, ep
            torch.save({"model": model.state_dict(), "args": vars(a),
                        "epoch": ep, "val": vm},
                       os.path.join(out_dir, f"best_{tag}.pt"))
        elif ep - best_ep >= a.patience:
            print(f"  early stop at ep{ep} (best ep{best_ep})")
            break

    sd = torch.load(os.path.join(out_dir, f"best_{tag}.pt"), map_location=dev)
    model.load_state_dict(sd["model"])
    test = evaluate(model, enc, df, te_pairs, te_triples)

    rec = {"stage": a.stage, "esm": a.esm, "arch": a.arch, "lam": a.lam,
           "seed": a.seed, "n_labels": int(tr_labelled.sum()),
           "best_epoch": best_ep, "val_score": best,
           "n_test_pairs": len(te_pairs), "n_test_groups": int(
               df[te].group.nunique()),
           **{f"test_{k}": v for k, v in test.items()},
           "minutes": round((time.time() - t0) / 60, 1)}
    print("\nTEST " + json.dumps({k: v for k, v in rec.items()
                                  if k.startswith("test_")}, indent=2))
    with open(os.path.join(out_dir, f"result_{tag}.json"), "w") as f:
        json.dump({"result": rec, "history": hist}, f, indent=2)
    print(f"wrote {out_dir}/result_{tag}.json  ({rec['minutes']} min)")


if __name__ == "__main__":
    main()
