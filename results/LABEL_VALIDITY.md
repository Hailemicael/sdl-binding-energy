# Label validity of the hBD-2 MM-GBSA ΔG values

Analysis date: 2026-11-26. Source: `datag/combined.xlsx`, sheet `Combined_Delta_G`.

## Summary

Independent MD runs of the **same** peptide give ΔG values differing by ~8.5 kcal/mol (pooled SD), against a between-sequence SD of 11.1 kcal/mol. Run-to-run variation is
of the same magnitude as the sequence effect the project aims to predict. This
caps the achievable correlation at roughly ρ ≈ 0.65 (95% CI [0, 0.85]) and is the most likely reason
no sequence encoding predicts these labels.

## The source table

`combined.xlsx` / `Combined_Delta_G` is the authoritative long-format export:
72,400 rows of `File, Sheet, Sequence, Time_ns, Delta_G`, frames 401–500 ns,
pooled from six MD spreadsheets (`data.xlsx`, `newdata.xlsx`,
`new_data_updated.xlsx`, `single_mutant.xlsx`, `single_mutant_updated.xlsx`,
`Single_mutants_deltaG_9June24.xlsx`).

Note: the copy at `~/backup/boltz-ddg/data/raw/hbd2/` contains only two of those
six files, which is why replicate runs are invisible there.

## Cleaning applied

| step | effect |
|---|---|
| drop `Delta_G == 0` | −1,379 rows (1,343 from `newdata.xlsx/Sheet1`) — placeholders, not energies |
| drop the single 12-mer sequence | −100 rows |
| de-duplicate byte-identical run series | collapses copies of the same trajectory replicated across files |
| median ΔG per sequence | 281 sequences: 247 spot, 33 block, 1 WT |

16 sequences survive with more than one genuinely distinct run.

## Reproducibility across runs

Per-run mean ΔG for sequences simulated more than once (kcal/mol):

```
AFAPARAKAIATA   -31.0   -12.3
VFAPRAYKAIGAC   -30.4    -0.6     0.8
IAKAWALAWAYAK   -35.2   -20.9
IAKHALLAWNARK   -29.5    -7.8
AKKAWLAFWAYRA   -20.5    -7.4
VFCPRRYKQIGTC   -40.2   -25.3     <- wild type
AAAAAAAAAAAAA    -9.3    -6.6
AKAHALAFANARA    -8.0    -6.6    -5.8
VDCPRRYKQIGTC   -11.9   -11.6
SFCPRRYKQIGTC    -3.9    -3.9
```

Conservative estimate (near-zero runs excluded as possible placeholders; 9
sequences with ≥2 real runs):

| quantity | value |
|---|---|
| between-run SD, same sequence (pooled, 10 resid. df) | 8.45 kcal/mol |
| 95% CI on that SD | [5.90, 14.83] |
| between-sequence SD | 11.12 kcal/mol |
| reliability (signal / total variance) | 0.42 |
| implied ceiling on Spearman ρ | ~0.65 (CI [0, 0.85]) |

Corrected 2026-11-27: an earlier version of this file reported 6.84 kcal/mol,
which was the *mean of the per-sequence SDs* and is biased low. The pooled
within-sequence mean square — the correct variance component — gives 8.45.

## Why this matters

Single-trajectory MM-GBSA absolute binding energies from independently prepared
and simulated complexes are not directly comparable: each run samples a different
region of conformational space, producing a large offset that is stable within
that run but unrelated to the mutation. The numbers are tight frame-to-frame
(within-trajectory SEM ≈ 0.6 kcal/mol) which makes them *look* precise, but that
precision is about the trajectory, not about the sequence.

Empirically, 5-fold CV over all 281 sequences:

| encoding | ρ | RMSE |
|---|---|---|
| one-hot 13×20 | +0.008 | 12.19 |
| physico-chemical (5 features) | −0.053 | 12.20 |
| ESM-2 650M frozen | −0.086 | 12.18 |
| predict the training mean | — | 12.13 |

A one-hot 13×20 ridge can represent any additive single-substitution effect
exactly, and there are 247 single mutants over 13 positions. Getting ρ = 0.008
is not a capacity or feature-choice failure.

Note the gap: measured reliability allows ρ up to ~0.65, but observed ρ is ~0.
Label noise alone does not fully explain the failure, and the replicate estimate
rests on only 9 sequences (10 residual df). Both deserve follow-up.

## Recommended next steps

1. **Replicate properly** — 10–15 sequences × 3 independent runs, to pin down
   run-to-run spread with a usable sample size.
2. **Use a comparable observable** — ΔΔG from a single-trajectory difference
   scheme, or paired per-frame comparisons, rather than absolute ΔG from
   independent runs.
3. **Validate the method elsewhere** — SKEMPI (already at
   `~/backup/boltz-ddg/data/raw/skempi/`) has experimental ΔΔG and genuine loop
   structure, so the consistency-constraint question can be tested on labels
   known to be sound.
