"""Generate a SYNTHETIC stand-in for the 279-variant hBD-2 dataset.

THIS IS NOT REAL DATA. It exists so the pipeline can be exercised end to end
before the real MM-GBSA energies (Jahan et al., Front. Chem. 14:1913090) are
available. Replace data/hbd2.csv with the real table and nothing else changes.

Schema written:  id,sequence,energy,kind
  energy = MM-GBSA binding free energy vs SARS-CoV-2 RBD, kcal/mol (more
  negative = tighter binding).
  kind   = 'wt' | 'spot' | 'block'
"""
import argparse
import numpy as np
import pandas as pd

# Mature human beta-defensin 2 (hBD-2), 41 aa. Public sequence.
WT = "GIGDPVTCLKSGAICHPVFCPRRYKQIGTCGLPGTKCCKKP"
AAS = "ACDEFGHIKLMNPQRSTVWY"
CYS_POS = [i for i, c in enumerate(WT) if c == "C"]  # disulfides: keep fixed

# Per-amino-acid property axes, z-scored, in AAS order:
#   hydropathy (Kyte-Doolittle), charge, volume (A^3), helix propensity (Pace-Scholtz)
_RAW = {
    "A": (1.8, 0, 88.6, 0.0), "C": (2.5, 0, 108.5, 0.68), "D": (-3.5, -1, 111.1, 0.69),
    "E": (-3.5, -1, 138.4, 0.40), "F": (2.8, 0, 189.9, 0.54), "G": (-0.4, 0, 60.1, 1.0),
    "H": (-3.2, 0.1, 153.2, 0.61), "I": (4.5, 0, 166.7, 0.41), "K": (-3.9, 1, 168.6, 0.26),
    "L": (3.8, 0, 166.7, 0.21), "M": (1.9, 0, 162.9, 0.24), "N": (-3.5, 0, 114.1, 0.65),
    "P": (-1.6, 0, 112.7, 3.16), "Q": (-3.5, 0, 143.8, 0.39), "R": (-4.5, 1, 173.4, 0.21),
    "S": (-0.8, 0, 89.0, 0.50), "T": (-0.7, 0, 116.1, 0.66), "V": (4.2, 0, 140.0, 0.61),
    "W": (-0.9, 0, 227.8, 0.49), "Y": (-1.3, 0, 193.6, 0.53),
}
PROPS = np.array([_RAW[a] for a in AAS], dtype=float)
PROPS = (PROPS - PROPS.mean(0)) / PROPS.std(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/hbd2.csv")
    ap.add_argument("--n-spot", type=int, default=247)
    ap.add_argument("--n-block", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.8,
                    help="kcal/mol of simulation noise on each label")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    L = len(WT)
    mutable = [i for i in range(L) if i not in CYS_POS]

    # Latent ground-truth energy function. The dominant term is a *shared*
    # biophysical effect -- a fixed direction in amino-acid property space,
    # applied at every site -- so the signal transfers across positions and a
    # position-disjoint split is still learnable. Property scales are the kind
    # of thing a protein LM encodes, so frozen ESM-2 features can reach it.
    # On top sit a per-site sensitivity, a small idiosyncratic term, and sparse
    # pairwise epistasis. None of it is visible to the model.
    beta = np.array([1.0, -0.7, 0.5, 0.4])      # weights on the 4 property axes
    sens = 0.5 + rng.gamma(2.0, 0.35, size=L)   # how much each site matters
    sens[CYS_POS] = 0.0
    idio = rng.normal(0, 0.25, size=(L, 20))    # site-specific residual
    epi = np.triu(rng.normal(0, 0.30, size=(L, L)), 1)
    wt_e = -22.1                                 # wildtype dG, matches paper

    def energy(seq):
        idx = [i for i in range(L) if seq[i] != WT[i]]
        e = wt_e
        for i in idx:
            d = PROPS[AAS.index(seq[i])] - PROPS[AAS.index(WT[i])]
            e += sens[i] * float(beta @ d) + idio[i, AAS.index(seq[i])]
        for n, i in enumerate(idx):
            for j in idx[n + 1:]:
                e += epi[i, j]
        return e

    rows = [{"id": "WT", "sequence": WT, "energy": wt_e, "kind": "wt"}]
    seen = {WT}

    # spot mutants: single substitutions
    while len(rows) < 1 + a.n_spot:
        i = int(rng.choice(mutable))
        aa = AAS[int(rng.integers(20))]
        if aa == WT[i]:
            continue
        s = WT[:i] + aa + WT[i + 1:]
        if s in seen:
            continue
        seen.add(s)
        rows.append({"id": f"S{len(rows):03d}_{WT[i]}{i+1}{aa}", "sequence": s,
                     "energy": energy(s), "kind": "spot"})

    # block mutants: 3-6 contiguous-ish substitutions
    while len(rows) < 1 + a.n_spot + a.n_block:
        k = int(rng.integers(3, 7))
        start = int(rng.choice(mutable[:-k])) if len(mutable) > k else 0
        pos = [p for p in range(start, min(start + k + 2, L)) if p in mutable][:k]
        s = list(WT)
        for p in pos:
            s[p] = AAS[int(rng.integers(20))]
        s = "".join(s)
        if s in seen:
            continue
        seen.add(s)
        rows.append({"id": f"B{len(rows):03d}", "sequence": s,
                     "energy": energy(s), "kind": "block"})

    df = pd.DataFrame(rows)
    df["energy"] += rng.normal(0, a.noise, size=len(df))
    df["energy"] = df["energy"].round(3)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(df)} rows "
          f"({(df.kind=='spot').sum()} spot, {(df.kind=='block').sum()} block)")
    print(f"energy: mean {df.energy.mean():.2f}  sd {df.energy.std():.2f}  "
          f"range [{df.energy.min():.2f}, {df.energy.max():.2f}] kcal/mol")


if __name__ == "__main__":
    main()
