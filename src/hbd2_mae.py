"""MAE / RMSE on hBD-2 for the predict-the-mean baseline, ridge and GP.

Same splits (split_within, 10 seeds) and the same pair sampling as src/gp.py.
Pair error: |(s_b - s_a) - (y_b - y_a)| over sampled test pairs, in kcal/mol.
Sequence error: |s_i - y_i| over test peptides.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed import embeddings
from finetune import load_hbd2, sample_pairs, split_within
from gp import fit_predict, ROOT

df = load_hbd2(os.path.join(ROOT, "data", "hbd2.csv")).reset_index(drop=True)
y = df.y.to_numpy()
X = embeddings(df.sequence.tolist(), "facebook/esm2_t12_35M_UR50D", device="cuda")
rows = {k: [] for k in ("mean", "ridge", "gp_white")}
for seed in range(10):
    sp = split_within(df, seed); tr, te = sp == "train", sp == "test"
    pairs = sample_pairs(df, te, np.random.default_rng(seed), 8000)
    for kind in rows:
        mu, _ = fit_predict(kind, X[tr], y[tr], X[te], seed=seed)
        s = np.zeros(len(df)); s[te] = mu
        d = (s[pairs[:, 1]] - s[pairs[:, 0]]) - (y[pairs[:, 1]] - y[pairs[:, 0]])
        rows[kind].append({"pair_mae": float(np.mean(np.abs(d))),
                           "pair_rmse": float(np.sqrt(np.mean(d ** 2))),
                           "seq_mae": float(np.mean(np.abs(mu - y[te]))),
                           "seq_rmse": float(np.sqrt(np.mean((mu - y[te]) ** 2)))})
out = {k: {m: [float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))]
           for m in v[0]} for k, v in rows.items()}
os.makedirs(os.path.join(ROOT, "results", "hbd2_mae"), exist_ok=True)
json.dump({"summary": out, "per_seed": rows}, open(os.path.join(ROOT, "results", "hbd2_mae", "hbd2.json"), "w"), indent=2)
for k, v in out.items():
    print(k, {m: f"{a:.2f}±{b:.2f}" for m, (a, b) in v.items()})
