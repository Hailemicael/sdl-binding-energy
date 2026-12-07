# Learning Binding-Energy Changes from Few Labels

A SKEMPI study and a SARS-CoV-2 peptide application.
Statistical Deep Learning course project, Department of Applied Engineering
Technology, North Carolina A&T State University.

**Paper:** [`report/paper_cvpr.pdf`](report/paper_cvpr.pdf) (CVPR 2017 format).

## Idea

We predict how a mutation changes binding energy from sequence alone. Two
sequences `a` and `b` from the same complex go through one shared ESM-2 encoder.
A single network `g` reads the two embeddings in both orders, and the prediction is
`f(a,b) = g([za,zb]) - g([zb,za])`. This makes `f(a,b) = -f(b,a)` and
`f(a,a) = 0` exact, with no learning needed. The loss is squared error on the true
energy difference.

Main findings (see the paper for tables and tests):

* On SKEMPI 2.0, pretraining helps mostly with very few labels
  (+0.10 pair Spearman at 3 labels per complex, +0.02 with all labels). A Gaussian
  process on frozen features reaches rho = 0.46.
* On 281 hBD-2 peptides scored against the SARS-CoV-2 RBD, every method stays
  near rho = 0.1. SKEMPI cut to the same 183 labels gives 0.27, so the problem is
  label noise (run-to-run SD 8-11 kcal/mol), not dataset size.
* The measured noise caps the attainable rho at about 0.44-0.71.

## Layout

```
src/        models, training, baselines, GP, LoRA, Reptile/MAML, VAE, noise-aware
            and active-learning experiments
scripts/    data preparation, sweep launchers, table and figure generation
results/    small result files (JSON, CSV, markdown); checkpoints are not stored
report/     LaTeX source, bibliography, figures and tables of the paper
data/       see data/README.md (data files are not included)
```

## Reproduce

```bash
pip install torch transformers scikit-learn scipy pandas numpy peft
python scripts/prep_skempi.py                 # needs the SKEMPI 2.0 download
bash scripts/sweep_finetune.sh                # pretrained vs LSTM/GRU
bash scripts/sweep_gp_lora.sh                 # GP, ridge, LoRA
bash scripts/sweep_meta.sh                    # Reptile; sweep_maml.sh for MAML
python src/lastchance.py --part noise         # also: mf, al
python scripts/make_paper_figs.py
cd report && latexmk -pdf paper_cvpr.tex
```

Splits are by complex for SKEMPI and random over 10 seeds for hBD-2. The metric is
the pooled pair Spearman correlation over test pairs.

## Data and credits

SKEMPI 2.0 (Jankauskaite et al., 2019); ESM-2 (Lin et al., 2023); PyTorch,
Hugging Face Transformers and scikit-learn. Reptile and MAML follow Nichol et al.
(2018) and Finn et al. (2017); the antisymmetric head follows Benevenuta et al.
(2021). The hBD-2 simulations are the author's own data.
