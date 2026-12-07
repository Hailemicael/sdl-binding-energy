"""The main experiment: label budget x penalty weight x seed, plus baselines.

Writes one long-format CSV to results/. Every cell is a separate run, so the
spread across seeds is reported rather than a single number.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines                                      # noqa: E402
from train import build_argparser, run                # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(ROOT, "data", "hbd2.csv"))
    p.add_argument("--esm", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--labels", default="16,32,64,128,-1",
                   help="label budgets; -1 = all training sequences")
    p.add_argument("--lams", default="0,0.01,0.1,1,10",
                   help="loop-penalty weights")
    p.add_argument("--archs", default="antisym")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ablations", type=int, default=1,
                   help="also run siamese/freeform at lam=0 for reference")
    p.add_argument("--split", default="position",
                   choices=["position", "random", "spot_to_block"])
    p.add_argument("--tag", default="main")
    a = p.parse_args()

    labels = [int(x) for x in a.labels.split(",")]
    lams = [float(x) for x in a.lams.split(",")]
    archs = a.archs.split(",")
    seeds = list(range(a.seeds))

    base = build_argparser().parse_args([])
    base.data, base.esm, base.epochs, base.device = a.data, a.esm, a.epochs, a.device
    base.split = a.split

    rows, t0 = [], time.time()
    cells = list(itertools.product(labels, archs, lams, seeds))
    if a.ablations:
        cells += [(n, arch, 0.0, s)
                  for n in labels for arch in ("siamese", "freeform") for s in seeds]

    for i, (n, arch, lam, seed) in enumerate(cells, 1):
        cfg = argparse.Namespace(**vars(base))
        cfg.n_labels, cfg.arch, cfg.lam, cfg.seed = n, arch, lam, seed
        r = run(cfg)
        r.pop("split_info", None)
        rows.append(r)
        print(f"[{i}/{len(cells)}] n={n:>4} {arch:<8} lam={lam:<6} seed={seed} "
              f"| pair_rho={r['pair_spearman']:+.3f} seq_rho={r['seq_spearman']:+.3f} "
              f"loop={r['test_loop_violation']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    for n in labels:
        for seed in seeds:
            cb = argparse.Namespace(data=a.data, esm=a.esm, n_labels=n,
                                    seed=seed, device=a.device, split=a.split)
            rows += baselines.run(cb)
        print(f"baselines done for n={n}", flush=True)

    out = os.path.join(ROOT, "results", f"sweep_{a.tag}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(rows)} runs, {time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
