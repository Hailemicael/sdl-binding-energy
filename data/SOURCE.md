# data/hbd2.csv — REAL data, rebuilt from ~/Pictures/sdl/datag/combined.xlsx

Source: datag/combined.xlsx, sheet Combined_Delta_G (long format: File, Sheet,
Sequence, Time_ns, Delta_G; 72400 rows, 6 source MD files, frames 401-500 ns).
Cleaning: drop Delta_G==0 (1379 placeholder rows, 1343 of them newdata.xlsx/Sheet1),
drop the one 12-mer, de-duplicate byte-identical run series, median per sequence.
WARNING: run-to-run reproducibility is poor -- see results/LABEL_VALIDITY.md
Produced by boltzddg.data.clean_hbd2 from the raw MD spreadsheets
(new_data_updated.xlsx, single_mutant_updated.xlsx), which median-aggregate the
MM-GBSA dG time series over equilibrated frames (100 frames for all but WT, 200).

281 unique 13-mer sequences = hBD-2 RES18-RES30 binding region.
  WT VFCPRRYKQIGTC, dG = -41.445 kcal/mol (n=200 frames)
  247 spot mutants (1 substitution)
   33 block mutants (2-13 substitutions; 11 of them fully randomised)
`energy` = dG in kcal/mol (more negative = tighter). ddG = energy - energy(WT).

data/hbd2_synthetic.csv is the earlier synthetic stand-in, kept for reference only.
