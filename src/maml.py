"""Head-only MAML on SKEMPI, evaluated against the Reptile and fine-tuned arms.

Why head-only
-------------
results/meta_tuning.md showed that adapting the encoder on k=3 labels (6
ordered pairs) does not work; only the antisymmetric head g adapts usefully.
Full second-order MAML through a 35M encoder is also expensive. With the
encoder frozen, the embeddings can be cached once and MAML differentiates
exactly through the head's inner steps: no first-order approximation needed.

    theta_i' = theta - alpha * grad L_support_i(theta)           (S SGD steps)
    theta   <- theta - beta  * grad_theta  sum_i L_query_i(theta_i')

Every arm shares the SAME frozen encoder (the stage-1 fine-tuned checkpoint
for this seed and budget), so the only thing that differs between arms is the
head initialisation / adaptation rule:

    ft_noad       fine-tuned head, no adaptation
    ft            fine-tuned head, Adam x50 head-only (the Reptile protocol)
    ft_sgd        fine-tuned head, the SAME SGD inner loop MAML uses
    reptile_noad  Reptile head from results/meta_skempi, no adaptation
    reptile       Reptile head, Adam x50
    maml_noad     MAML head, no adaptation
    maml          MAML head, SGD inner loop

ft_sgd is the control that matters: MAML adapts with SGD, so comparing it to
an Adam-adapted baseline would confound the optimiser with the initialisation.

Pairing: for task i the support draw, adaptation batches and query pairs come
from rngs seeded by (seed, i) only, so every arm sees identical data. (The
older meta.py consumed one rng stream across arms, so its no-adapt arms scored
slightly different query pairs; the numbers here are therefore re-evaluated,
not copied from results/meta_skempi.)

    python src/maml.py --seed 0 --labels-per-group 3 --eval-split val
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.func import functional_call
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune import (AntisymESM, Encoder, load_skempi,  # noqa: E402
                      sample_pairs, split_groups)
from meta import support_query  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- #
# functional antisymmetric head on cached embeddings


def fpair(g, params, za, zb):
    fwd = functional_call(g, params, (torch.cat([za, zb], -1),))
    rev = functional_call(g, params, (torch.cat([zb, za], -1),))
    return (fwd - rev).squeeze(-1)


def pair_loss(g, params, Z, y, pairs):
    p = torch.as_tensor(pairs, device=Z.device)
    pred = fpair(g, params, Z[p[:, 0]], Z[p[:, 1]])
    return F.mse_loss(pred, y[p[:, 1]] - y[p[:, 0]])


def head_params(state, prefix="g."):
    return {k[len(prefix):]: v.detach().clone()
            for k, v in state.items() if k.startswith(prefix)}


def fast_pairs(rows, rng, n):
    """Cheap random ordered-within-group pairs from `rows` (one complex)."""
    a = rng.choice(rows, n)
    b = rng.choice(rows, n)
    keep = a != b
    return np.stack([a[keep], b[keep]], 1).astype(np.int64)


# --------------------------------------------------------------------------- #
# inner loops


def adapt_sgd(g, params, Z, y, sup_pairs, steps, lr, create_graph,
              trace=None):
    """S plain SGD steps; differentiable when create_graph is True."""
    fast = dict(params)
    first = last = None
    for _ in range(steps):
        loss = pair_loss(g, fast, Z, y, sup_pairs)
        grads = torch.autograd.grad(loss, list(fast.values()),
                                    create_graph=create_graph)
        fast = {n: w - lr * gr for (n, w), gr in zip(fast.items(), grads)}
        last = float(loss)
        if first is None:
            first = last
    if trace is not None and first is not None:
        trace.append((first, last))
    return fast


def adapt_adam(g, params, Z, y, sup_pairs, rng, steps, lr, batch,
               trace=None):
    """The Reptile-protocol inner loop: Adam, head only, grad-clip 1."""
    p = {n: v.detach().clone().requires_grad_() for n, v in params.items()}
    opt = torch.optim.Adam(list(p.values()), lr=lr)
    first = last = None
    g.train()
    for s in range(steps):
        o = (s * batch) % len(sup_pairs)
        pb = sup_pairs[o:o + batch]
        if len(pb) < 2:
            pb = sup_pairs[:batch]
        loss = pair_loss(g, p, Z, y, pb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(p.values()), 1.0)
        opt.step()
        last = float(loss)
        if first is None:
            first = last
    g.eval()
    if trace is not None and first is not None:
        trace.append((first, last))
    return {n: v.detach() for n, v in p.items()}


@torch.no_grad()
def query_rho(g, params, Z, y, pairs):
    g.eval()
    p = torch.as_tensor(pairs, device=Z.device)
    pred = fpair(g, params, Z[p[:, 0]], Z[p[:, 1]]).cpu().numpy()
    true = (y[p[:, 1]] - y[p[:, 0]]).cpu().numpy()
    r = spearmanr(pred, true).statistic
    return float(r) if np.isfinite(r) else float("nan")


# --------------------------------------------------------------------------- #


@torch.no_grad()
def embed_all(model, enc, n, dev, bs=64):
    model.eval()
    out = []
    for i in range(0, n, bs):
        idx = np.arange(i, min(n, i + bs))
        out.append(enc(model, idx))
    return torch.cat(out).detach()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--esm", default="facebook/esm2_t12_35M_UR50D")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--labels-per-group", type=int, default=3)
    p.add_argument("--eval-split", choices=["val", "test"], default="val")
    p.add_argument("--meta-iters", type=int, default=500)
    p.add_argument("--meta-lr", type=float, default=1e-3)
    p.add_argument("--meta-batch", type=int, default=4)
    p.add_argument("--maml-inner-lr", type=float, default=0.01)
    p.add_argument("--maml-inner-steps", type=int, default=5)
    p.add_argument("--first-order", action="store_true")
    p.add_argument("--query-pairs", type=int, default=32,
                   help="query pairs per task in the MAML outer loss")
    p.add_argument("--adam-lr", type=float, default=1e-3)
    p.add_argument("--adam-steps", type=int, default=50)
    p.add_argument("--adam-batch", type=int, default=8)
    p.add_argument("--eval-pairs", type=int, default=400)
    p.add_argument("--freeze-layers", type=int, default=4)
    p.add_argument("--max-len", type=int, default=300)
    p.add_argument("--min-group", type=int, default=6)
    p.add_argument("--out", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    dev = a.device if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    k = a.labels_per_group

    sk = load_skempi(os.path.join(ROOT, "data", "skempi.csv"),
                     a.max_len, a.min_group).reset_index(drop=True)
    tr_g, va_g, te_g = split_groups(sk, a.seed)
    split = sk.group.map(lambda g: "train" if g in tr_g else
                         ("val" if g in va_g else "test")).to_numpy()
    tok = AutoTokenizer.from_pretrained(a.esm)
    enc = Encoder(tok, sk.sequence.tolist(), dev, a.max_len)
    y = torch.tensor(sk.y.to_numpy(), dtype=torch.float32, device=dev)

    # ---- the shared frozen encoder: stage-1 checkpoint for this seed/k -----
    kt = "all" if k <= 0 else f"k{k}"
    ck = os.path.join(ROOT, "results", "ft_skempi",
                      f"best_antisym_lam0.0_{kt}_seed{a.seed}.pt")
    model = AntisymESM(a.esm, freeze_layers=a.freeze_layers).to(dev)
    sd = torch.load(ck, map_location=dev, weights_only=False)["model"]
    model.load_state_dict(sd)
    Z = embed_all(model, enc, len(sk), dev)
    g = model.g
    for q in g.parameters():
        q.requires_grad_(False)       # params are passed explicitly below
    ft_head = head_params(sd)
    print(f"seed={a.seed} k={k} split={a.eval_split}  encoder={os.path.basename(ck)}"
          f"  Z={tuple(Z.shape)}  ({time.time() - t0:.0f}s)")

    # ---- MAML meta-training (head only, exact second-order unless --first-order)
    train_tasks = [np.flatnonzero((split == "train") &
                                  (sk.group == gname).to_numpy())
                   for gname in sorted(tr_g)]
    train_tasks = [t for t in train_tasks if len(t) >= k + 3]
    theta = {n: v.clone().requires_grad_() for n, v in ft_head.items()}
    meta_opt = torch.optim.Adam(list(theta.values()), lr=a.meta_lr)
    g.eval()
    outer_trace = []
    for it in range(a.meta_iters):
        meta_opt.zero_grad(set_to_none=True)
        tot = 0.0
        used = 0
        for _ in range(a.meta_batch):
            task = train_tasks[rng.integers(len(train_tasks))]
            sup, qry = support_query(sk, task, rng, k)
            if sup is None:
                continue
            sup_pairs = fast_pairs(sup, rng, 64)
            sup_pairs = np.unique(np.sort(sup_pairs, 1), axis=0)
            qry_pairs = fast_pairs(qry, rng, a.query_pairs)
            if len(sup_pairs) == 0 or len(qry_pairs) == 0:
                continue
            if a.first_order:
                # FOMAML: gradient of the query loss at the adapted weights
                # is applied to theta directly.
                adapted = adapt_sgd(g, {n: v.detach().requires_grad_()
                                        for n, v in theta.items()},
                                    Z, y, sup_pairs, a.maml_inner_steps,
                                    a.maml_inner_lr, create_graph=False)
                adapted = {n: v.detach().requires_grad_()
                           for n, v in adapted.items()}
                lq = pair_loss(g, adapted, Z, y, qry_pairs)
                gr = torch.autograd.grad(lq, list(adapted.values()))
                for (n, th), gg in zip(theta.items(), gr):
                    th.grad = gg / a.meta_batch if th.grad is None \
                        else th.grad + gg / a.meta_batch
            else:
                adapted = adapt_sgd(g, theta, Z, y, sup_pairs,
                                    a.maml_inner_steps, a.maml_inner_lr,
                                    create_graph=True)
                lq = pair_loss(g, adapted, Z, y, qry_pairs)
                (lq / a.meta_batch).backward()
            tot += float(lq)
            used += 1
        if used:
            torch.nn.utils.clip_grad_norm_(list(theta.values()), 1.0)
            meta_opt.step()
            outer_trace.append(tot / used)
        if it % 100 == 0:
            print(f"  meta iter {it}/{a.meta_iters}  query loss "
                  f"{np.mean(outer_trace[-20:]):.3f}  ({time.time() - t0:.0f}s)")
    maml_head = {n: v.detach().clone() for n, v in theta.items()}

    # ---- Reptile head from the earlier run, if present ---------------------
    rp = os.path.join(ROOT, "results", "meta_skempi",
                      f"reptile_k{k}_seed{a.seed}.pt")
    rep_head = None
    if os.path.exists(rp):
        th = torch.load(rp, map_location=dev, weights_only=False)["theta"]
        rep_head = head_params(th)
    else:
        print(f"note: no Reptile checkpoint at {rp}; reptile arms skipped")

    # ---- evaluation: identical draws for every arm -------------------------
    want = te_g if a.eval_split == "test" else va_g
    eval_tasks = [np.flatnonzero((split == a.eval_split) &
                                 (sk.group == gname).to_numpy())
                  for gname in sorted(want)]
    eval_tasks = [t for t in eval_tasks if len(t) >= k + 3]
    print(f"eval tasks: {len(eval_tasks)}")

    arms = {"ft_noad": (ft_head, "none"), "ft": (ft_head, "adam"),
            "ft_sgd": (ft_head, "sgd"),
            "maml_noad": (maml_head, "none"), "maml": (maml_head, "sgd")}
    if rep_head is not None:
        arms["reptile_noad"] = (rep_head, "none")
        arms["reptile"] = (rep_head, "adam")

    res = {name: {"rho": [], "trace": []} for name in arms}
    for i, task in enumerate(eval_tasks):
        r_sup = np.random.default_rng([a.seed, 1000, i])
        sup, qry = support_query(sk, task, r_sup, k)
        if sup is None:
            for name in arms:
                res[name]["rho"].append(float("nan"))
            continue
        sup_pairs = sample_pairs(sk, np.isin(np.arange(len(sk)), sup),
                                 np.random.default_rng([a.seed, 2000, i]),
                                 max(a.adam_batch * a.adam_steps, 32))
        qpairs = sample_pairs(sk, np.isin(np.arange(len(sk)), qry),
                              np.random.default_rng([a.seed, 3000, i]),
                              a.eval_pairs)
        if len(sup_pairs) == 0 or len(qpairs) < 6:
            for name in arms:
                res[name]["rho"].append(float("nan"))
            continue
        for name, (head, rule) in arms.items():
            init = {n: v.clone() for n, v in head.items()}
            if rule == "adam":
                init = adapt_adam(g, init, Z, y, sup_pairs,
                                  np.random.default_rng([a.seed, 4000, i]),
                                  a.adam_steps, a.adam_lr, a.adam_batch,
                                  res[name]["trace"])
            elif rule == "sgd":
                init = adapt_sgd(g, {n: v.requires_grad_()
                                     for n, v in init.items()},
                                 Z, y, sup_pairs, a.maml_inner_steps,
                                 a.maml_inner_lr, False, res[name]["trace"])
                init = {n: v.detach() for n, v in init.items()}
            res[name]["rho"].append(query_rho(g, init, Z, y, qpairs))

    summary = {}
    for name, r in res.items():
        v = np.array(r["rho"], float)
        v = v[np.isfinite(v)]
        s = {"n_tasks": int(len(v)), "mean": float(v.mean()),
             "sd": float(v.std()), "per_task": [float(x) for x in r["rho"]]}
        if r["trace"]:
            s["support_loss"] = {
                "first": float(np.mean([t[0] for t in r["trace"]])),
                "last": float(np.mean([t[1] for t in r["trace"]]))}
        summary[name] = s
        sl = (f"  support {s['support_loss']['first']:.2f} -> "
              f"{s['support_loss']['last']:.2f}") if "support_loss" in s else ""
        print(f"  {name:<13} n={s['n_tasks']:3d}  rho = {s['mean']:+.3f} "
              f"+- {s['sd']:.3f}{sl}")

    def paired(x, z):
        a_ = np.array(res[x]["rho"], float)
        b_ = np.array(res[z]["rho"], float)
        ok = np.isfinite(a_) & np.isfinite(b_)
        d = a_[ok] - b_[ok]
        return {"mean": float(d.mean()), "improved": int((d > 0).sum()),
                "n": int(ok.sum())}
    contrasts = {"maml_minus_ft_sgd": ("maml", "ft_sgd"),
                 "maml_minus_ft": ("maml", "ft"),
                 "maml_gain_from_adapting": ("maml", "maml_noad"),
                 "ft_sgd_gain_from_adapting": ("ft_sgd", "ft_noad")}
    if rep_head is not None:
        contrasts["maml_minus_reptile"] = ("maml", "reptile")
    print()
    for cn, (x, z) in contrasts.items():
        summary[cn] = paired(x, z)
        print(f"  {cn:<26} {summary[cn]['mean']:+.3f}  improved "
              f"{summary[cn]['improved']}/{summary[cn]['n']}")

    out_dir = a.out or os.path.join(ROOT, "results", "maml_skempi")
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.join(out_dir, f"result{a.tag}_{a.eval_split}_k{k}_seed{a.seed}.json")
    with open(f, "w") as fh:
        json.dump({"args": vars(a), "result": summary,
                   "meta_query_loss_last20": float(np.mean(outer_trace[-20:])),
                   "seconds": round(time.time() - t0, 1)}, fh, indent=2)
    print(f"\nwrote {f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
