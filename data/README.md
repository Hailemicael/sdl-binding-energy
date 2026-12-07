# Data

No data files are stored in this repository.

* **SKEMPI 2.0** (Jankauskaite et al., Bioinformatics 2019) is a public database.
  Download it from the SKEMPI 2.0 website and run `python scripts/prep_skempi.py`
  to build `data/skempi.csv` (4,538 mutants in 154 complexes after filtering).
* **hBD-2 / SARS-CoV-2 peptides** are 281 MM-GBSA binding energies from molecular
  dynamics runs (unpublished simulation output). The loader in `src/finetune.py`
  expects a CSV with columns `sequence, energy, kind, n_runs`.

See `SOURCE.md` for how the hBD-2 table was cleaned.
