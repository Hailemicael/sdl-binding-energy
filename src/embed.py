"""Frozen ESM-2 embeddings + zero-shot masked-marginal mutation scores.

Both are computed once and cached to disk; nothing downstream touches the
language model again.
"""
from __future__ import annotations

import hashlib
import os
import numpy as np
import torch

DEFAULT_MODEL = "facebook/esm2_t33_650M_UR50D"
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")


def _key(seqs, model, tag):
    h = hashlib.sha1(("|".join(seqs) + model + tag).encode()).hexdigest()[:16]
    return os.path.join(CACHE, f"{tag}_{model.split('/')[-1]}_{h}.npy")


def _load_lm(model_name, device):
    from transformers import AutoTokenizer, EsmForMaskedLM
    tok = AutoTokenizer.from_pretrained(model_name)
    lm = EsmForMaskedLM.from_pretrained(model_name).to(device).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return tok, lm


@torch.no_grad()
def embeddings(seqs: list[str], model_name: str = DEFAULT_MODEL,
               device: str = "cuda", batch_size: int = 8,
               layer: int = -1) -> np.ndarray:
    """Mean-pooled per-sequence representation from the final encoder layer.

    Pooling ignores the BOS/EOS/pad tokens.
    """
    os.makedirs(CACHE, exist_ok=True)
    path = _key(seqs, model_name, f"emb{layer}")
    if os.path.exists(path):
        return np.load(path)

    tok, lm = _load_lm(model_name, device)
    out = []
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(device)
        hs = lm.esm(**enc).last_hidden_state                       # B,T,D
        mask = enc["attention_mask"].clone()
        mask[:, 0] = 0                                             # <cls>
        for b in range(mask.shape[0]):                             # <eos>
            mask[b, int(enc["attention_mask"][b].sum()) - 1] = 0
        m = mask.unsqueeze(-1).float()
        out.append(((hs * m).sum(1) / m.sum(1)).float().cpu().numpy())
    emb = np.concatenate(out, 0)
    np.save(path, emb)
    del lm
    torch.cuda.empty_cache()
    return emb


@torch.no_grad()
def zero_shot_llr(seqs: list[str], wt: str, model_name: str = DEFAULT_MODEL,
                  device: str = "cuda") -> np.ndarray:
    """Masked-marginal log-likelihood ratio (Meier et al. 2021).

    score(v) = sum_{i in mut} [ log p(x_i = v_i | x_\\i^wt) - log p(x_i = wt_i | x_\\i^wt) ]

    Handles multi-site (block) mutants by summing site-wise terms, the standard
    additive approximation.
    """
    os.makedirs(CACHE, exist_ok=True)
    path = _key(seqs, model_name, "llr" + hashlib.sha1(wt.encode()).hexdigest()[:6])
    if os.path.exists(path):
        return np.load(path)

    tok, lm = _load_lm(model_name, device)
    enc = tok([wt], return_tensors="pt").to(device)
    ids = enc["input_ids"]
    offset = 1                                   # <cls> at position 0
    L = len(wt)

    logp = torch.zeros(L, lm.config.vocab_size, device=device)
    for i in range(L):                           # one masked forward per site
        masked = ids.clone()
        masked[0, i + offset] = tok.mask_token_id
        out = lm(input_ids=masked, attention_mask=enc["attention_mask"]).logits
        logp[i] = torch.log_softmax(out[0, i + offset], dim=-1)

    scores = []
    for s in seqs:
        tot = 0.0
        for i in range(min(len(s), L)):
            if s[i] != wt[i]:
                mt = tok.convert_tokens_to_ids(s[i])
                wtid = tok.convert_tokens_to_ids(wt[i])
                tot += float(logp[i, mt] - logp[i, wtid])
        scores.append(tot)
    arr = np.asarray(scores, dtype=np.float32)
    np.save(path, arr)
    del lm
    torch.cuda.empty_cache()
    return arr
