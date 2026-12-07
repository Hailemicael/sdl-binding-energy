"""Build SKEMPI 2.0 into (wt_sequence, mut_sequence, ddG) pairs.

SKEMPI gives mutation codes against PDB numbering, not sequences. This script
reads each complex's PDB file, extracts the author-numbered sequence of every
chain, applies the listed substitutions, and converts the two measured
dissociation constants into an experimental ddG.

    ddG = RT * ln(Kd_mut / Kd_wt)         kcal/mol

Sign convention matches the hBD-2 set: more negative = binds more tightly.

ddG is only comparable *within* one complex, so the output carries a `complex`
column and all downstream pairing/triple sampling must stay inside a group.
"""
from __future__ import annotations

import argparse
import os
import re
import warnings

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa

warnings.filterwarnings("ignore")

R = 0.0019872041  # kcal / (mol K)

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
    # common modified residues mapped to parent
    "MSE": "M", "HSD": "H", "HSE": "H", "HSP": "H", "SEC": "C", "PYL": "K",
}

# e.g. "LI38G" -> wt=L chain=I resnum=38 (optional insertion code) mut=G
MUT_RE = re.compile(r"^([A-Z])([A-Za-z0-9])(-?\d+)([A-Za-z]?)([A-Z])$")


def chain_sequences(pdb_path: str) -> dict:
    """{chain_id: (sequence, {(resnum, icode): index_in_sequence})}"""
    structure = PDBParser(QUIET=True).get_structure("x", pdb_path)
    model = next(structure.get_models())
    out = {}
    for chain in model:
        seq, index = [], {}
        for res in chain:
            if not is_aa(res, standard=False):
                continue
            one = THREE_TO_ONE.get(res.get_resname().strip().upper())
            if one is None:
                continue
            het, resnum, icode = res.get_id()
            if het.strip():           # skip heteroatoms / waters
                continue
            index[(resnum, icode.strip())] = len(seq)
            seq.append(one)
        if seq:
            out[chain.get_id()] = ("".join(seq), index)
    return out


def apply_mutations(chains: dict, muts: list[str]):
    """Return (wt_seqs, mut_seqs, touched_chains) or None if any mutation
    cannot be placed or the wild-type residue disagrees with the PDB."""
    wt = {cid: s for cid, (s, _) in chains.items()}
    mut = dict(wt)
    touched = set()
    for m in muts:
        g = MUT_RE.match(m.strip())
        if not g:
            return None
        wt_aa, cid, resnum, icode, mut_aa = g.groups()
        if cid not in chains:
            return None
        _, index = chains[cid]
        pos = index.get((int(resnum), icode.strip()))
        if pos is None:
            return None
        if wt[cid][pos] != wt_aa:        # numbering mismatch -> drop the row
            return None
        s = list(mut[cid])
        s[pos] = mut_aa
        mut[cid] = "".join(s)
        touched.add(cid)
    return wt, mut, sorted(touched)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skempi", default=os.path.expanduser(
        "~/backup/boltz-ddg/data/raw/skempi/skempi_v2.csv"))
    ap.add_argument("--pdbs", default=os.path.expanduser(
        "~/backup/boltz-ddg/data/raw/skempi/PDBs"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "skempi.csv"))
    ap.add_argument("--max-len", type=int, default=1022,
                    help="drop mutated chains longer than this (ESM-2 limit)")
    ap.add_argument("--singles-only", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(a.skempi, sep=";")
    df = df.rename(columns={"#Pdb": "complex"})
    need = ["Affinity_mut_parsed", "Affinity_wt_parsed"]
    df = df.dropna(subset=need + ["Mutation(s)_cleaned"])
    df = df[(df.Affinity_mut_parsed > 0) & (df.Affinity_wt_parsed > 0)]

    temp = pd.to_numeric(df["Temperature"].astype(str).str.extract(
        r"(\d+)", expand=False), errors="coerce").fillna(298.0)
    df["ddg"] = (R * temp *
                 np.log(df.Affinity_mut_parsed / df.Affinity_wt_parsed))

    if a.singles_only:
        df = df[~df["Mutation(s)_cleaned"].astype(str).str.contains(",")]

    cache, rows = {}, []
    stats = {"no_pdb": 0, "unplaceable": 0, "too_long": 0, "ok": 0}

    for _, r in df.iterrows():
        pdb_id = str(r["complex"]).split("_")[0].upper()
        if pdb_id not in cache:
            path = os.path.join(a.pdbs, f"{pdb_id}.pdb")
            cache[pdb_id] = chain_sequences(path) if os.path.exists(path) else None
        chains = cache[pdb_id]
        if not chains:
            stats["no_pdb"] += 1
            continue

        res = apply_mutations(chains, str(r["Mutation(s)_cleaned"]).split(","))
        if res is None:
            stats["unplaceable"] += 1
            continue
        wt, mut, touched = res
        if len(touched) != 1:
            stats["unplaceable"] += 1       # keep it simple: one mutated chain
            continue
        cid = touched[0]
        if len(wt[cid]) > a.max_len:
            stats["too_long"] += 1
            continue

        stats["ok"] += 1
        rows.append({
            "complex": r["complex"],
            "pdb": pdb_id,
            "chain": cid,
            "mutations": r["Mutation(s)_cleaned"],
            "n_mut": len(str(r["Mutation(s)_cleaned"]).split(",")),
            "wt_seq": wt[cid],
            "mut_seq": mut[cid],
            "ddg": float(r["ddg"]),
            "temperature": float(temp.loc[_]),
            "method": r.get("Method", ""),
        })

    out = pd.DataFrame(rows)
    # average duplicate measurements of the same substitution in the same complex
    out = (out.groupby(["complex", "chain", "mutations"], as_index=False)
              .agg({"pdb": "first", "n_mut": "first", "wt_seq": "first",
                    "mut_seq": "first", "ddg": "mean", "temperature": "mean",
                    "method": "first"}))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_csv(a.out, index=False)

    print(f"parsed: {stats}")
    print(f"\nwrote {a.out}")
    print(f"  {len(out)} unique mutations in {out['complex'].nunique()} complexes")
    print(f"  ddG  mean {out.ddg.mean():+.2f}  sd {out.ddg.std():.2f}  "
          f"range [{out.ddg.min():+.2f}, {out.ddg.max():+.2f}] kcal/mol")
    print(f"  n_mut: {out.n_mut.value_counts().sort_index().head().to_dict()}")
    big = out.groupby("complex").size().sort_values(ascending=False)
    print(f"  complexes with >=10 mutations: {(big >= 10).sum()}  "
          f"(these carry the loop structure)")
    print(f"  largest: {big.head(5).to_dict()}")


if __name__ == "__main__":
    main()
