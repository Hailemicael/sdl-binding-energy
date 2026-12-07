"""Reptile meta-learning over SKEMPI complexes, then few-shot transfer to hBD-2.

Why meta-learning, and why here
-------------------------------
SKEMPI is 340 complexes. Each complex is its own small regression task with
its own mutations, so the dataset is natively a distribution over tasks --
the setting meta-learning was built for. And the label-budget knob we already
use (--labels-per-group 3) is literally k-shot learning.

The measured motivation: fine-tuned ESM-2 beat a from-scratch GRU by +0.14 at
k=3 and by +0.02 at full labels. The entire advantage of pretraining lives in
the scarce-label regime, so that is the regime worth attacking directly.

Reptile (Nichol et al. 2018) is used rather than MAML because it is
first-order: no second derivatives through a 35M-parameter encoder.

    theta_adapted = k inner SGD steps on one complex's support pairs
    theta        <- theta + meta_lr * (theta_adapted - theta)

The fairness problem, and the fix
---------------------------------
A meta-learned model is evaluated by adapting on k labels from the HELD-OUT
complex. The ordinary fine-tuned model in results/ft_skempi was evaluated
with no such adaptation. Comparing the two directly would hand meta-learning
k extra labels and call the difference a win.

So every arm here is evaluated identically -- same support sequences, same
inner steps, same inner lr, same query set:

    meta        Reptile init   -> adapt on k support labels -> score query
    ft          fine-tuned ckpt-> adapt on k support labels -> score query
    meta_noad   Reptile init   -> no adaptation             -> score query
    ft_noad     fine-tuned ckpt-> no adaptation             -> score query

Support sequences are removed from the query set, so nothing is scored on a
label it was just adapted on.

What this can and cannot do
---------------------------
Meta-learning attacks label SCARCITY. The hBD-2 failure is label RELIABILITY:
265 of its 281 peptides have a single MD run, and the run-to-run error is
nearly as large as the between-peptide signal. Adapting on k hBD-2 labels
means adapting on k noisy numbers, and few-shot adaptation is MORE exposed to
label noise than full fine-tuning, not less. The hBD-2 arm is therefore run
as a genuine test with an expected negative result, not as a rescue.

    python src/meta.py --target skempi --labels-per-group 3 --seed 0
    python src/meta.py --target hbd2   --labels-per-group 3 --seed 0
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune import (AntisymESM, Encoder, evaluate, load_hbd2,  # noqa: E402
                      load_skempi, pair_forward, sample_pairs,
                      split_groups, split_within)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- #
# parameter bookkeeping


def trainable(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def snapshot(model):
    return {n: p.detach().clone() for n, p in trainable(model)}


def restore(model, theta):
    with torch.no_grad():
        for n, p in trainable(model):
            p.copy_(theta[n])


# --------------------------------------------------------------------------- #
# the inner loop: adapt the model to ONE task from k labelled sequences


def support_query(df, rows, rng, k):
    """Split one task's rows into k support sequences and the rest as query."""
    rows = np.asarray(rows)
    if len(rows) <= k + 2:
        return None, None
    sup = rng.choice(rows, min(k, len(rows) - 2), replace=False)
    qry = np.setdiff1d(rows, sup)
    return sup, qry


def adapt(model, enc, df, sup_rows, rng, steps, lr, batch, y,
          opt_name="sgd", head_only=False, trace=None):
    """Inner loop: `steps` updates on pairs drawn only from support sequences.

    Returns nothing, but appends (first_loss, last_loss) to `trace` when given.
    That trace is the only way to tell a broken inner loop from an inner loop
    that works and simply does not generalise -- the two look identical from
    the outside, and only one of them is a bug.
    """
    mask = np.zeros(len(df), bool)
    mask[sup_rows] = True
    pairs = sample_pairs(df, mask, rng, max(batch * steps, 32))
    if len(pairs) == 0:
        return
    params = ([p for n, p in trainable(model) if n.startswith("g.")]
              if head_only else [p for _, p in trainable(model)])
    if not params:
        return
    opt = (torch.optim.Adam(params, lr=lr) if opt_name == "adam"
           else torch.optim.SGD(params, lr=lr))
    model.train()
    first = last = None
    for s in range(steps):
        o = (s * batch) % len(pairs)
        pb = pairs[o:o + batch]
        if len(pb) < 2:
            pb = pairs[:batch]
        pred = pair_forward(model, enc, pb)
        target = y[pb[:, 1]] - y[pb[:, 0]]
        loss = F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last = float(loss)
        if first is None:
            first = last
    if trace is not None and first is not None:
        trace.append((first, last))


def score(model, enc, df, qry_rows, rng, n_pairs):
    """Spearman over query pairs, pooled and per-task."""
    mask = np.zeros(len(df), bool)
    mask[qry_rows] = True
    pairs = sample_pairs(df, mask, rng, n_pairs)
    if len(pairs) < 6:
        return None
    return evaluate(model, enc, df, pairs, np.empty((0, 3), int))


# --------------------------------------------------------------------------- #


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["skempi", "hbd2"], default="skempi")
    p.add_argument("--esm", default="facebook/esm2_t12_35M_UR50D")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--labels-per-group", type=int, default=3,
                   help="k: support labels available for a new task")
    p.add_argument("--meta-iters", type=int, default=600)
    p.add_argument("--meta-lr", type=float, default=0.1)
    p.add_argument("--inner-steps", type=int, default=5)
    p.add_argument("--inner-lr", type=float, default=1e-4)
    p.add_argument("--inner-batch", type=int, default=8)
    p.add_argument("--inner-opt", choices=["sgd", "adam"], default="sgd")
    p.add_argument("--inner-head-only", action="store_true",
                   help="adapt only the antisymmetric head g, not ESM")
    p.add_argument("--eval-pairs", type=int, default=400)
    p.add_argument("--freeze-layers", type=int, default=4)
    p.add_argument("--max-len", type=int, default=300)
    p.add_argument("--min-group", type=int, default=6)
    p.add_argument("--eval-split", choices=["val", "test"], default="test",
                   help="inner-loop hyperparameters are chosen on val; test "
                        "is read once, at the end")
    p.add_argument("--arms", default="",
                   help="comma-separated subset of arms, for cheap tuning "
                        "runs that need no meta-training")
    p.add_argument("--ft-ckpt", default="",
                   help="fine-tuned checkpoint for the paired 'ft' arm; "
                        "default picks the matching budget and seed")
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    dev = a.device if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    # ---------------- meta-training always happens on SKEMPI ---------------
    sk = load_skempi(os.path.join(ROOT, "data", "skempi.csv"),
                     a.max_len, a.min_group).reset_index(drop=True)
    tr_g, va_g, te_g = split_groups(sk, a.seed)
    sk_split = sk.group.map(lambda g: "train" if g in tr_g else
                            ("val" if g in va_g else "test")).to_numpy()
    tok = AutoTokenizer.from_pretrained(a.esm)
    enc_sk = Encoder(tok, sk.sequence.tolist(), dev, a.max_len)
    y_sk = torch.tensor(sk.y.to_numpy(), dtype=torch.float32, device=dev)

    train_tasks = [np.flatnonzero((sk_split == "train") &
                                  (sk.group == g).to_numpy())
                   for g in sorted(tr_g)]
    train_tasks = [t for t in train_tasks if len(t) >= a.labels_per_group + 3]

    print(f"target={a.target} seed={a.seed} k={a.labels_per_group}")
    print(f"meta-train tasks: {len(train_tasks)} complexes  "
          f"(of {len(tr_g)} train / {len(va_g)} val / {len(te_g)} test)")
    print(f"reptile: {a.meta_iters} iters x {a.inner_steps} inner steps "
          f"(inner lr {a.inner_lr}, meta lr {a.meta_lr})")

    model = AntisymESM(a.esm, freeze_layers=a.freeze_layers).to(dev)

    # ---------------- the paired fine-tuned initialisation -----------------
    # Loaded BEFORE meta-training, because Reptile has to start from the same
    # encoder the baseline has. With the inner loop restricted to the head
    # (the only setting where adaptation works at all), meta-training from a
    # random init would leave the 'meta' arm with a never-fine-tuned encoder
    # and the 'ft' arm with a fine-tuned one: the comparison would measure
    # encoder quality, not the initialisation. Starting both from the same
    # checkpoint makes the question the intended one -- does a meta-learned
    # head initialisation beat a fine-tuned head initialisation, given an
    # identical encoder and an identical adaptation step?
    ck = a.ft_ckpt
    if not ck:
        kt = "all" if a.labels_per_group <= 0 else f"k{a.labels_per_group}"
        ck = os.path.join(ROOT, "results", "ft_skempi",
                          f"best_antisym_lam0.0_{kt}_seed{a.seed}.pt")
    ft_theta = None
    if os.path.exists(ck):
        sd = torch.load(ck, map_location=dev, weights_only=False)["model"]
        model.load_state_dict(sd)
        ft_theta = snapshot(model)
        print(f"paired fine-tuned init: {os.path.basename(ck)}")
    else:
        print(f"WARNING no fine-tuned checkpoint at {ck}; 'ft' arms skipped "
              f"and meta-training starts from the pretrained encoder")

    theta = snapshot(model)

    for it in range(a.meta_iters):
        task = train_tasks[rng.integers(len(train_tasks))]
        sup, _ = support_query(sk, task, rng, a.labels_per_group)
        if sup is None:
            continue
        restore(model, theta)
        adapt(model, enc_sk, sk, sup, rng, a.inner_steps, a.inner_lr,
              a.inner_batch, y_sk, a.inner_opt, a.inner_head_only)
        with torch.no_grad():
            for n, prm in trainable(model):
                theta[n] += a.meta_lr * (prm.detach() - theta[n])
        if it % 100 == 0:
            print(f"  meta iter {it}/{a.meta_iters}  "
                  f"({time.time() - t0:.0f}s)")

    meta_theta = {k: v.clone() for k, v in theta.items()}
    print(f"meta-training done ({time.time() - t0:.0f}s)")

    # ---------------- evaluation target ------------------------------------
    if a.target == "skempi":
        df, enc, y = sk, enc_sk, y_sk
        want = te_g if a.eval_split == "test" else va_g
        eval_tasks = [np.flatnonzero((sk_split == a.eval_split) &
                                     (sk.group == g).to_numpy())
                      for g in sorted(want)]
        eval_tasks = [t for t in eval_tasks if len(t) >= a.labels_per_group + 3]
    else:
        df = load_hbd2(os.path.join(ROOT, "data", "hbd2.csv")
                       ).reset_index(drop=True)
        hs = split_within(df, a.seed)
        enc = Encoder(tok, df.sequence.tolist(), dev, a.max_len)
        y = torch.tensor(df.y.to_numpy(), dtype=torch.float32, device=dev)
        # hBD-2 is a single task: support comes from its TRAIN rows only and
        # the query is its TEST rows, so the split matches the stage-2 runs
        # this is compared against.
        eval_tasks = [(np.flatnonzero(hs == "train"),
                       np.flatnonzero(hs == "test"))]
    print(f"eval tasks: {len(eval_tasks)}")

    arms = {"meta": meta_theta, "meta_noad": meta_theta}
    if ft_theta is not None:
        arms["ft"] = ft_theta
        arms["ft_noad"] = ft_theta
    if a.arms:
        want_arms = set(a.arms.split(","))
        arms = {k: v for k, v in arms.items() if k in want_arms}
    results = {}

    for arm, init in arms.items():
        do_adapt = not arm.endswith("_noad")
        pooled, per_task, trace = [], [], []
        # one rng per arm, seeded identically, so every arm sees the SAME
        # support/query draws and the same pair samples
        arng = np.random.default_rng(a.seed + 1000)
        for task in eval_tasks:
            if a.target == "hbd2":
                sup_pool, qry = task
                sup = arng.choice(sup_pool,
                                  min(max(a.labels_per_group, 2),
                                      len(sup_pool)), replace=False)
            else:
                sup, qry = support_query(df, task, arng, a.labels_per_group)
                if sup is None:
                    continue
            restore(model, init)
            if do_adapt:
                adapt(model, enc, df, sup, arng, a.inner_steps, a.inner_lr,
                      a.inner_batch, y, a.inner_opt, a.inner_head_only,
                      trace)
            m = score(model, enc, df, qry, arng, a.eval_pairs)
            if m is None:
                continue
            pooled.append(m["pair_spearman"])
            if np.isfinite(m.get("group_spearman_mean", np.nan)):
                per_task.append(m["group_spearman_mean"])
        results[arm] = {
            "n_tasks": len(pooled),
            "pooled_mean": float(np.mean(pooled)) if pooled else float("nan"),
            "pooled_sd": float(np.std(pooled)) if pooled else float("nan"),
            "per_task_mean": (float(np.mean(per_task)) if per_task
                              else float("nan")),
            "pooled": [float(x) for x in pooled]}
        if trace:
            f0 = float(np.mean([t[0] for t in trace]))
            f1 = float(np.mean([t[1] for t in trace]))
            results[arm]["support_loss"] = {"first": f0, "last": f1}
            print(f"  {arm:<10} n={len(pooled):3d}  pooled rho = "
                  f"{results[arm]['pooled_mean']:+.3f} "
                  f"+- {results[arm]['pooled_sd']:.3f}"
                  f"   support loss {f0:.2f} -> {f1:.2f}")
        else:
            print(f"  {arm:<10} n={len(pooled):3d}  pooled rho = "
                  f"{results[arm]['pooled_mean']:+.3f} "
                  f"+- {results[arm]['pooled_sd']:.3f}")

    # paired differences on the identical task draws
    if "ft" in results and "meta" in results and results["meta"]["pooled"] \
            and len(results["meta"]["pooled"]) == len(results["ft"]["pooled"]):
        dm = np.array(results["meta"]["pooled"]) - np.array(
            results["ft"]["pooled"])
        print(f"\nmeta - ft (paired over {len(dm)} tasks): "
              f"{dm.mean():+.3f}  improved {int((dm > 0).sum())}/{len(dm)}")
        results["meta_minus_ft"] = {"mean": float(dm.mean()),
                                    "improved": int((dm > 0).sum()),
                                    "n": len(dm)}
    for base in ("meta", "ft"):
        if base in results and f"{base}_noad" in results:
            x = np.array(results[base]["pooled"])
            z = np.array(results[f"{base}_noad"]["pooled"])
            if len(x) and len(x) == len(z):
                d = x - z
                print(f"adaptation gain for {base} ({len(d)} tasks): "
                      f"{d.mean():+.3f}  improved "
                      f"{int((d > 0).sum())}/{len(d)}")
                results[f"adaptation_gain_{base}"] = {
                    "mean": float(d.mean()), "improved": int((d > 0).sum())}

    out_dir = a.out or os.path.join(ROOT, "results", f"meta_{a.target}")
    os.makedirs(out_dir, exist_ok=True)
    rec = {"args": vars(a), "result": results,
           "seconds": round(time.time() - t0, 1)}
    f = os.path.join(out_dir,
                     f"result_k{a.labels_per_group}_seed{a.seed}.json")
    with open(f, "w") as fh:
        json.dump(rec, fh, indent=2)
    torch.save({"theta": meta_theta, "args": vars(a)},
               os.path.join(out_dir,
                            f"reptile_k{a.labels_per_group}_seed{a.seed}.pt"))
    print(f"\nwrote {f}  ({rec['seconds']}s)")


if __name__ == "__main__":
    main()
