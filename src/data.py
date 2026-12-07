"""Dataset loading, position-disjoint splits, and pair/triple sampling."""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd

REQUIRED = ("sequence", "energy")


def load(path: str) -> pd.DataFrame:
    """Load the variant table.

    Accepts any CSV/XLSX that carries a sequence column and an energy column;
    common aliases are renamed so the real supplementary table can be dropped in
    without editing the rest of the pipeline.
    """
    df = pd.read_excel(path) if path.endswith((".xlsx", ".xls")) else pd.read_csv(path)
    alias = {
        "seq": "sequence", "peptide": "sequence", "mutant_sequence": "sequence",
        "dg": "energy", "ddg": "energy", "binding_energy": "energy",
        "delta_g": "energy", "mmgbsa": "energy", "mm_gbsa": "energy",
        "total": "energy", "name": "id", "mutant": "id",
    }
    df = df.rename(columns={c: alias.get(c.strip().lower().replace(" ", "_"),
                                         c.strip().lower().replace(" ", "_"))
                            for c in df.columns})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s) {missing}; has {list(df.columns)}")
    if "id" not in df.columns:
        df["id"] = [f"V{i:03d}" for i in range(len(df))]
    df["sequence"] = df["sequence"].str.strip().str.upper()
    df = df.dropna(subset=["sequence", "energy"]).reset_index(drop=True)
    df["energy"] = df["energy"].astype(float)
    if "kind" not in df.columns:
        df["kind"] = "unknown"
    return df


def wildtype(df: pd.DataFrame) -> str:
    """Wild-type sequence: the row marked 'wt', else the per-position consensus."""
    wt = df.loc[df["kind"].astype(str).str.lower() == "wt", "sequence"]
    if len(wt):
        return wt.iloc[0]
    seqs = df["sequence"].tolist()
    L = len(seqs[0])
    return "".join(max(set(s[i] for s in seqs), key=[s[i] for s in seqs].count)
                   for i in range(L))


def mutated_positions(df: pd.DataFrame, wt: str) -> list[set[int]]:
    """0-indexed positions where each variant differs from wild type."""
    out = []
    for s in df["sequence"]:
        n = min(len(s), len(wt))
        out.append({i for i in range(n) if s[i] != wt[i]})
    return out


def position_disjoint_split(df: pd.DataFrame, wt: str, seed: int,
                            test_frac: float = 0.2, val_frac: float = 0.15):
    """Hold out whole mutated positions, as the proposal specifies.

    A variant goes to test if *any* of its mutated positions is a test position,
    so no position ever appears on both sides. Wild type stays in train.
    """
    rng = np.random.default_rng(seed)
    pos = mutated_positions(df, wt)
    all_pos = sorted({p for s in pos for p in s})
    rng.shuffle(all_pos)
    n_test = max(1, int(round(test_frac * len(all_pos))))
    n_val = max(1, int(round(val_frac * len(all_pos))))
    test_pos = set(all_pos[:n_test])
    val_pos = set(all_pos[n_test:n_test + n_val])

    split = np.full(len(df), "train", dtype=object)
    for i, s in enumerate(pos):
        if not s:
            continue                      # wild type -> train
        if s & test_pos:
            split[i] = "test"
        elif s & val_pos:
            split[i] = "val"
    return split, {"test_pos": sorted(test_pos), "val_pos": sorted(val_pos)}


def random_split(df: pd.DataFrame, seed: int, test_frac: float = 0.25,
                 val_frac: float = 0.15):
    """Plain random split over sequences. No position held out."""
    rng = np.random.default_rng(seed)
    n = len(df)
    perm = rng.permutation(n)
    n_test, n_val = int(round(test_frac * n)), int(round(val_frac * n))
    split = np.full(n, "train", dtype=object)
    split[perm[:n_test]] = "test"
    split[perm[n_test:n_test + n_val]] = "val"
    return split, {"mode": "random"}


def spot_to_block_split(df: pd.DataFrame, seed: int, val_frac: float = 0.15):
    """Train on single substitutions, test on multi-site mutants.

    The extrapolation question the hBD-2 data actually poses: does a model
    fitted on spot mutants transfer to block mutants? Isolates the
    mutation-order shift with no position shift at all.
    """
    rng = np.random.default_rng(seed)
    kind = df["kind"].astype(str).str.lower().values
    split = np.where(kind == "block", "test", "train").astype(object)
    tr = np.where(split == "train")[0]
    val = rng.choice(tr, max(1, int(round(val_frac * len(tr)))), replace=False)
    split[val] = "val"
    return split, {"mode": "spot_to_block"}


def make_split(df: pd.DataFrame, wt: str, seed: int, mode: str = "position"):
    if mode == "position":
        return position_disjoint_split(df, wt, seed)
    if mode == "random":
        return random_split(df, seed)
    if mode == "spot_to_block":
        return spot_to_block_split(df, seed)
    raise ValueError(f"unknown split mode {mode!r}")


def all_pairs(idx: np.ndarray, rng, max_pairs: int | None = None) -> np.ndarray:
    """Ordered pairs (i, j) drawn from idx. Both (i,j) and (j,i) are valid
    training examples; antisymmetry makes them redundant, so we keep one
    direction and let the architecture supply the other."""
    pairs = np.array(list(itertools.combinations(idx, 2)), dtype=np.int64)
    if max_pairs is not None and len(pairs) > max_pairs:
        pairs = pairs[rng.choice(len(pairs), max_pairs, replace=False)]
    return pairs


def sample_triples(idx: np.ndarray, n: int, rng) -> np.ndarray:
    """Random triples (i, j, k) for the loop-consistency penalty. No labels
    needed, which is the whole point: any sequence can enter a triple."""
    if len(idx) < 3:
        return np.zeros((0, 3), dtype=np.int64)
    t = rng.choice(idx, size=(n, 3), replace=True)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    return t[ok].astype(np.int64)
