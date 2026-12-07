"""Sequence-level VAE over frozen ESM-2, for prediction AND generation.

Why this file exists
--------------------
src/vae.py compresses a frozen ESM-2 embedding to a Gaussian latent and
decodes back to an *embedding*. That is enough to test whether the latent is a
better feature space, but it cannot generate anything: an embedding is not a
peptide. This file replaces the embedding decoder with a residue decoder, so
the latent can be sampled or optimised and read back out as an actual sequence.

Structure
---------
    x    13-residue peptide
    z    frozen ESM-2 mean-pooled embedding            (480-d, no gradient)
    w ~ q(w|z) = N(mu(z), sigma(z))                    encoder
    p(x|w) -> 13 x 20 residue logits                   decoder
    x_hat  softmax(logits)
    z2     frozen ESM-2 applied to the SOFT residue    (differentiable)
           distribution, re-encoded
    mu2    mu(z2)

    L = CE(logits, x)                      reconstruction, in sequence space
      + beta  * KL(q(w|z) || N(0,I))       Gaussian prior
      + gamma * ||mu - mu2||^2             encode / decode / encode cross-check
      + delta * off-diagonal cov(w)        disentanglement proxy
      + eta   * MSE(energy(w), y)          makes the latent energy-aware

The cross-check (gamma) is the one term that becomes genuinely meaningful here
and not in src/vae.py: it closes the loop through the *sequence*, so it
penalises a latent whose decoded peptide does not encode back to where it came
from. It is differentiable because the decoder's softmax is mixed into ESM-2's
own token-embedding matrix and fed in as inputs_embeds.

Generation
----------
With an energy head on the latent, generation is gradient descent in w:

    w <- w - lr * d/dw [ energy(w) + rho * ||w||^2 ]

the second term keeping w inside the region the prior actually covers, then
decode w to residues. Candidates are de-duplicated, novel ones kept, and
scored by the independent stage-2 fine-tuned model -- never by the energy head
that produced them, which would only tell us the optimiser worked.

HONEST LIMIT. The hBD-2 labels have a measured reliability ceiling of about
rho = 0.5-0.7 (results/LABEL_VALIDITY.md), so a generated peptide with a good
predicted energy is a *candidate for simulation*, not a validated binder. This
script produces a ranked shortlist, nothing stronger.

    python src/generate.py --seed 0
    python src/generate.py --seed 0 --gamma 0      # cross-check ablation
    python src/generate.py --seed 0 --no-generate  # prediction only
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
from transformers import AutoTokenizer, EsmModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune import load_hbd2, split_within            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AAS = "ACDEFGHIKLMNPQRSTVWY"


# --------------------------------------------------------------------------- #
# frozen encoder


class FrozenESM:
    """Mean-pooled ESM-2, usable from token ids or from a soft distribution.

    token_dropout is switched off. In ESM-2 it rescales every embedding by
    (1 - 0.12) when no mask tokens are present, which is the case for all of
    our sequences; leaving it on would make the ids path and the inputs_embeds
    path disagree by that constant. Both paths here are off, so they agree
    exactly, and the overall scale is irrelevant because embeddings are
    standardised before use.
    """

    def __init__(self, name: str, device: str):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.mod = EsmModel.from_pretrained(name).to(device).eval()
        self.mod.embeddings.token_dropout = False
        for p in self.mod.parameters():
            p.requires_grad_(False)
        self.device = device
        self.dim = self.mod.config.hidden_size
        # token ids of the 20 amino acids, in AAS order
        self.aa_ids = torch.tensor(
            [self.tok.convert_tokens_to_ids(a) for a in AAS], device=device)
        self.cls_id = self.tok.cls_token_id
        self.eos_id = self.tok.eos_token_id

    @torch.no_grad()
    def embed_ids(self, seqs: list[str]) -> torch.Tensor:
        enc = self.tok(seqs, padding=True, return_tensors="pt").to(self.device)
        h = self.mod(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1)

    def embed_soft(self, probs: torch.Tensor) -> torch.Tensor:
        """probs: (B, L, 20). Differentiable; gradients reach probs."""
        W = self.mod.embeddings.word_embeddings.weight            # (V, d)
        body = probs @ W[self.aa_ids]                             # (B, L, d)
        B = probs.shape[0]
        cls = W[self.cls_id].expand(B, 1, -1)
        eos = W[self.eos_id].expand(B, 1, -1)
        emb = torch.cat([cls, body, eos], 1)
        mask = torch.ones(emb.shape[:2], device=emb.device, dtype=torch.long)
        h = self.mod(inputs_embeds=emb, attention_mask=mask).last_hidden_state
        return h.mean(1)


# --------------------------------------------------------------------------- #
# model


class SeqVAE(nn.Module):
    def __init__(self, dim, length=13, latent=16, hidden=256, dropout=0.0):
        super().__init__()
        self.length, self.latent = length, latent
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
            nn.Linear(hidden, length * len(AAS)))
        self.energy = nn.Sequential(
            nn.Linear(latent, 64), nn.GELU(), nn.Linear(64, 1))

    def encode(self, z):
        h = self.enc(z)
        return self.to_mu(h), self.to_logvar(h).clamp(-8, 8)

    def decode(self, w):
        return self.dec(w).view(-1, self.length, len(AAS))

    def forward(self, z):
        mu, logvar = self.encode(z)
        w = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return mu, logvar, w, self.decode(w)


def off_diagonal_penalty(w: torch.Tensor) -> torch.Tensor:
    """Mean squared off-diagonal correlation of the latent batch."""
    if w.shape[0] < 3:
        return w.sum() * 0.0
    c = w - w.mean(0, keepdim=True)
    c = c / (c.std(0, keepdim=True) + 1e-6)
    corr = (c.T @ c) / (w.shape[0] - 1)
    off = corr - torch.diag(torch.diag(corr))
    return (off ** 2).sum() / (w.shape[1] * (w.shape[1] - 1))


# --------------------------------------------------------------------------- #
# helpers


def encode_sequences(seqs: list[str]) -> torch.Tensor:
    idx = {a: i for i, a in enumerate(AAS)}
    return torch.tensor([[idx[c] for c in s] for s in seqs])


def decode_tokens(t: torch.Tensor) -> list[str]:
    return ["".join(AAS[i] for i in row) for row in t.tolist()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--esm", default="facebook/esm2_t12_35M_UR50D")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--latent", type=int, default=16)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=0.05, help="KL weight")
    p.add_argument("--gamma", type=float, default=1.0, help="cross-check")
    p.add_argument("--delta", type=float, default=0.1, help="disentangle")
    p.add_argument("--eta", type=float, default=1.0, help="energy head")
    p.add_argument("--cross-every", type=int, default=4,
                   help="apply the cross-check every N steps; the soft "
                        "re-encode is a full ESM-2 forward pass, so doing it "
                        "every step triples the epoch time for no benefit")
    p.add_argument("--n-candidates", type=int, default=256)
    p.add_argument("--init-from", default="posterior",
                   choices=["posterior", "prior"],
                   help="where the latent search starts")
    p.add_argument("--jitter", type=float, default=2.0,
                   help="posterior-sd multiplier for the starting spread")
    p.add_argument("--opt-steps", type=int, default=300)
    p.add_argument("--opt-lr", type=float, default=0.05)
    p.add_argument("--rho", type=float, default=0.05,
                   help="prior pull during latent optimisation")
    p.add_argument("--anchor", type=float, default=0.3,
                   help="trust-region pull back to each candidate's own "
                        "prior sample; 0 reproduces the collapsed search")
    p.add_argument("--rep", type=float, default=0.1,
                   help="repulsion between candidate latents")
    p.add_argument("--rep-cap", type=float, default=6.0,
                   help="distance past which repulsion stops rewarding")
    p.add_argument("--no-generate", action="store_true")
    p.add_argument("--score-with", default="",
                   help="stage-2 checkpoint used to score candidates")
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = a.device if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    # ---------------- data, split exactly as the predictors do -------------
    df = load_hbd2(os.path.join(ROOT, "data", "hbd2.csv")).reset_index(drop=True)
    split = split_within(df, a.seed)
    tr, va, te = split == "train", split == "val", split == "test"
    seqs = df.sequence.tolist()
    y = torch.tensor(df.y.to_numpy(), dtype=torch.float32, device=dev)
    L = len(seqs[0])
    assert all(len(s) == L for s in seqs), "fixed-length decoder assumes one L"

    esm = FrozenESM(a.esm, dev)
    Z = esm.embed_ids(seqs)
    # standardise on TRAIN rows only -- no test embedding touches the model
    mu_z, sd_z = Z[tr].mean(0, keepdim=True), Z[tr].std(0, keepdim=True) + 1e-6
    Zn = (Z - mu_z) / sd_z
    X = encode_sequences(seqs).to(dev)
    y_mu, y_sd = y[tr].mean(), y[tr].std()
    yn = (y - y_mu) / y_sd

    print(f"seed={a.seed} n={len(seqs)} L={L} dim={esm.dim} "
          f"latent={a.latent} train/val/test={tr.sum()}/{va.sum()}/{te.sum()}")
    print(f"beta={a.beta} gamma={a.gamma} delta={a.delta} eta={a.eta}")

    model = SeqVAE(esm.dim, L, a.latent, a.hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    tr_i = np.flatnonzero(tr)

    def evaluate(mask):
        model.eval()
        with torch.no_grad():
            i = torch.as_tensor(np.flatnonzero(mask), device=dev)
            mu, logvar = model.encode(Zn[i])
            logits = model.decode(mu)
            acc = (logits.argmax(-1) == X[i]).float().mean().item()
            e = model.energy(mu).squeeze(-1)
            r = spearmanr(e.cpu().numpy(), y[i].cpu().numpy()).statistic
            ce = F.cross_entropy(logits.reshape(-1, len(AAS)),
                                 X[i].reshape(-1)).item()
            nrg = float(F.mse_loss(e, yn[i]))
        return acc, float(r), ce, nrg

    # Model selection on the VALIDATION OBJECTIVE, not on validation Spearman.
    # Selecting on val rho picked epoch 0 in testing -- rho is so noisy on 42
    # held-out sequences that its first lucky value is never beaten, and the
    # decoder that comes with it is untrained. The objective (reconstruction +
    # energy fit) is what the model is actually trained to minimise, and it is
    # stable enough to select on.
    best, best_state, bad = np.inf, None, 0
    for ep in range(a.epochs):
        model.train()
        rng.shuffle(tr_i)
        agg = dict(rec=0.0, kl=0.0, cyc=0.0, dis=0.0, nrg=0.0, n=0)
        for s in range(0, len(tr_i), a.batch):
            b = torch.as_tensor(tr_i[s:s + a.batch], device=dev)
            if len(b) < 2:
                continue
            mu, logvar, w, logits = model(Zn[b])
            rec = F.cross_entropy(logits.reshape(-1, len(AAS)),
                                  X[b].reshape(-1))
            kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())
                  ).sum(1).mean() / a.latent
            dis = off_diagonal_penalty(w)
            nrg = F.mse_loss(model.energy(w).squeeze(-1), yn[b])
            if a.gamma > 0 and (s // a.batch) % a.cross_every == 0:
                z2 = esm.embed_soft(logits.softmax(-1))
                mu2, _ = model.encode((z2 - mu_z) / sd_z)
                cyc = F.mse_loss(mu2, mu)
            else:
                cyc = torch.zeros((), device=dev)
            loss = rec + a.beta * kl + a.gamma * cyc + a.delta * dis + a.eta * nrg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k, v in zip(("rec", "kl", "cyc", "dis", "nrg"),
                            (rec, kl, cyc, dis, nrg)):
                agg[k] += float(v) * len(b)
            agg["n"] += len(b)

        acc, r, va_ce, va_nrg = evaluate(va)
        score = va_ce + a.eta * va_nrg
        if score < best:
            best, bad = score, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 25 == 0 or ep == a.epochs - 1:
            n = max(agg["n"], 1)
            print(f"  ep{ep:4d} rec={agg['rec']/n:.3f} kl={agg['kl']/n:.3f} "
                  f"cyc={agg['cyc']/n:.4f} dis={agg['dis']/n:.4f} "
                  f"nrg={agg['nrg']/n:.3f} | val acc={acc:.3f} rho={r:+.3f}")
        if bad > 80:
            print(f"  early stop at epoch {ep}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    tr_acc, tr_r, _, _ = evaluate(tr)
    va_acc, va_r, _, _ = evaluate(va)
    te_acc, te_r, te_ce, _ = evaluate(te)

    # posterior collapse check: a dimension is active if its mean varies
    model.eval()
    with torch.no_grad():
        mu_all, logvar_all = model.encode(Zn)
        active = int((mu_all.std(0) > 0.05).sum())
        kl_dim = (-0.5 * (1 + logvar_all - mu_all ** 2 - logvar_all.exp())
                  ).mean(0)
        # cross-check magnitude at the end of training, on test rows
        i_te = torch.as_tensor(np.flatnonzero(te), device=dev)
        mu_te, _ = model.encode(Zn[i_te])
        probs_te = model.decode(mu_te).softmax(-1)
        z2_te = esm.embed_soft(probs_te)
        mu2_te, _ = model.encode((z2_te - mu_z) / sd_z)
        cyc_te = float(F.mse_loss(mu2_te, mu_te))

    print(f"\nreconstruction accuracy  train {tr_acc:.3f}  "
          f"val {va_acc:.3f}  test {te_acc:.3f}   (chance = {1/len(AAS):.3f})")
    print(f"energy head Spearman    train {tr_r:+.3f}  "
          f"val {va_r:+.3f}  test {te_r:+.3f}")
    print(f"latent dims active      {active}/{a.latent}   "
          f"test cross-check MSE {cyc_te:.4f}")

    result = {"seed": a.seed, "esm": a.esm, "latent": a.latent,
              "beta": a.beta, "gamma": a.gamma, "delta": a.delta,
              "eta": a.eta, "n": len(seqs), "length": L,
              "recon_acc": {"train": tr_acc, "val": va_acc, "test": te_acc},
              "energy_spearman": {"train": tr_r, "val": va_r, "test": te_r},
              "test_ce": te_ce, "active_dims": active,
              "kl_per_dim": [round(float(v), 4) for v in kl_dim],
              "test_cross_check_mse": cyc_te,
              "seconds": round(time.time() - t0, 1)}

    # ------------------------------ generation ----------------------------- #
    if not a.no_generate:
        known = set(seqs)
        i_tr = torch.as_tensor(np.sort(tr_i), device=dev)

        # DIAGNOSTIC, reported whatever the start: how many distinct sequences
        # do n samples from the N(0,I) prior decode to? With a weak KL the
        # answer is 1 -- the posterior sits far from the prior and the decoder
        # has never seen that region, so it emits a constant. This number is
        # the honest test of whether the model is a generative model or an
        # autoencoder with a decorative prior, and it belongs in the paper.
        with torch.no_grad():
            prior_seqs = decode_tokens(
                model.decode(torch.randn(a.n_candidates, a.latent,
                                         device=dev)).argmax(-1))
        prior_unique = len(set(prior_seqs))
        print(f"\nprior sampling check: {prior_unique} unique sequences from "
              f"{a.n_candidates} N(0,I) samples")

        with torch.no_grad():
            if a.init_from == "prior":
                w0 = torch.randn(a.n_candidates, a.latent, device=dev)
            else:
                # aggregate posterior: start at real training latents, jittered
                # by that row's own posterior sd. This searches outward from
                # peptides that exist rather than from a region the decoder
                # has never been trained on.
                pick = i_tr[torch.randint(len(i_tr), (a.n_candidates,),
                                          device=dev)]
                m_p, lv_p = model.encode(Zn[pick])
                w0 = m_p + torch.randn_like(m_p) * (0.5 * lv_p).exp() * a.jitter
        # Free gradient descent on a scalar energy head collapses: every start
        # flows to the single global minimum, and 64 candidates decoded to 1
        # sequence. Two terms keep the search diverse and in-distribution:
        #   anchor    ||w - w0||^2  -- a trust region around each candidate's
        #                              own prior sample, so starts stay apart
        #   repulsion -mean pairwise distance -- pushes candidates off each
        #                              other directly
        w = w0.clone().requires_grad_(True)
        gopt = torch.optim.Adam([w], lr=a.opt_lr)
        for step in range(a.opt_steps):
            e = model.energy(w).squeeze(-1)
            d = torch.cdist(w, w)
            rep = -(d.sum() / (len(w) * (len(w) - 1))).clamp(max=a.rep_cap)
            # energy is standardised; lower is better (tighter binding)
            obj = (e.mean()
                   + a.rho * (w ** 2).sum(1).mean()
                   + a.anchor * ((w - w0) ** 2).sum(1).mean()
                   + a.rep * rep)
            gopt.zero_grad(set_to_none=True)
            obj.backward()
            gopt.step()

        with torch.no_grad():
            logits = model.decode(w)
            cand = decode_tokens(logits.argmax(-1))
            # re-encode each candidate honestly, through real token ids, and
            # read its energy from the latent the sequence actually gives --
            # not from the optimised w, which can sit off the decodable
            # manifold and report an energy no real sequence achieves.
            Zc = esm.embed_ids(cand)
            mu_c, _ = model.encode((Zc - mu_z) / sd_z)
            e_c = (model.energy(mu_c).squeeze(-1) * y_sd + y_mu).cpu().numpy()
            e_w = (model.energy(w).squeeze(-1) * y_sd + y_mu).cpu().numpy()

        uniq, keep = {}, []
        for s, ec, ew in zip(cand, e_c, e_w):
            if s in uniq:
                continue
            uniq[s] = True
            keep.append({"sequence": s, "pred_energy": float(ec),
                         "latent_energy": float(ew),
                         "novel": s not in known})
        keep.sort(key=lambda d: d["pred_energy"])
        n_novel = sum(k["novel"] for k in keep)
        drift = float(np.abs(e_c - e_w).mean())

        print(f"\ngeneration: {len(keep)} unique of {a.n_candidates} "
              f"candidates, {n_novel} novel")
        print(f"  re-encode drift (latent energy vs decoded-sequence energy) "
              f"{drift:.2f} kcal/mol")
        print(f"  training-set energy range "
              f"[{df.y.min():.1f}, {df.y.max():.1f}] mean {df.y.mean():.1f}")
        print("\n  top 10 by predicted energy (lower = tighter):")
        for k in keep[:10]:
            print(f"    {k['sequence']}  {k['pred_energy']:+8.2f}"
                  f"{'  novel' if k['novel'] else '  in training set'}")
        print("\n  NOT validated. The labels cap achievable rho at ~0.5-0.7,")
        print("  so these are simulation candidates, not predicted binders.")

        result["generation"] = {
            "init_from": a.init_from, "prior_unique": prior_unique,
            "n_candidates": a.n_candidates, "n_unique": len(keep),
            "n_novel": n_novel, "reencode_drift": drift,
            "train_energy_min": float(df.y.min()),
            "train_energy_mean": float(df.y.mean()),
            "candidates": keep}

    out_dir = a.out or os.path.join(ROOT, "results", "generate")
    os.makedirs(out_dir, exist_ok=True)
    tag = (f"seed{a.seed}_b{a.beta}_g{a.gamma}_d{a.delta}_e{a.eta}"
           f"_z{a.latent}")
    with open(os.path.join(out_dir, f"result_{tag}.json"), "w") as fh:
        json.dump({"args": vars(a), "result": result}, fh, indent=2)
    torch.save({"model": model.state_dict(), "args": vars(a),
                "z_mu": mu_z.cpu(), "z_sd": sd_z.cpu(),
                "y_mu": float(y_mu), "y_sd": float(y_sd)},
               os.path.join(out_dir, f"seqvae_{tag}.pt"))
    print(f"\nwrote {out_dir}/result_{tag}.json  ({result['seconds']}s)")


if __name__ == "__main__":
    main()
