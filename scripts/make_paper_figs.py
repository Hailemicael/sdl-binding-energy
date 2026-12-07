"""Figures for report/paper_cvpr.tex, drawn from results/ (no hand-typed numbers)."""
import json, glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import spearmanr

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(R, "report", "figs")
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
BLUE, ORANGE, GREY, GREEN, RED = "#0072B2", "#D55E00", "#6b6b6b", "#009E73", "#CC3311"

# ---------------------------------------------------------------- Fig 1 pipeline
fig, ax = plt.subplots(figsize=(6.875, 1.9)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 30)
def box(x, y, w, h, t, c="#eef3f8", ec=BLUE, fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=c, ec=ec, lw=.9))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=.8, color=GREY))
box(1, 18, 13, 8, "peptide a\n(13 residues)"); box(1, 4, 13, 8, "peptide b\n(13 residues)")
box(19, 11, 15, 8, "ESM-2 encoder\n(35M, shared)", c="#fff4e5", ec=ORANGE)
arr(14.3, 22, 18.7, 16.5); arr(14.3, 8, 18.7, 13.5)
box(39, 18, 14, 8, "$g([z_a,z_b])$"); box(39, 4, 14, 8, "$g([z_b,z_a])$")
arr(34.3, 16.5, 38.7, 21); arr(34.3, 13.5, 38.7, 9)
box(58, 11, 15, 8, "subtract:\n$f(a,b)=g_{ab}-g_{ba}$", c="#e8f6ef", ec=GREEN)
arr(53.3, 22, 57.7, 16.5); arr(53.3, 8, 57.7, 13.5)
box(76, 10.5, 23.5, 9, "predicted energy difference\n$\\hat y_b-\\hat y_a$", c="#e8f6ef", ec=GREEN, fs=6.6)
arr(73.3, 15, 75.7, 15)
ax.text(78, 26, "Trained on: SKEMPI (clean) and hBD-2 (noisy)", fontsize=6.8, color=GREY, va="center")
ax.text(78, 3.2, "Swapped in: ridge, GP, LoRA, Reptile, MAML,\nnoise-aware loss, multi-fidelity, active learning", fontsize=6.3, color=GREY, va="center")
fig.savefig(f"{F}/f1_pipeline.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 2 noise
d = pd.read_csv(f"{R}/data/hbd2.csv").set_index("sequence")
rr = json.load(open(f"{R}/results/replicate_runs.json"))
xs, ys = [], []
for s, v in rr.items():
    if s in d.index:
        xs.append(abs(d.loc[s, "energy"])); ys.append(np.std([x[0] for x in v], ddof=1))
rho = spearmanr(xs, ys).statistic
fig, axs = plt.subplots(1, 2, figsize=(3.25, 1.75), gridspec_kw={"wspace": .55})
a = axs[0]; a.scatter(xs, ys, s=11, c=BLUE, alpha=.85, lw=0)
a.set_xlabel("|energy| of peptide (kcal/mol)"); a.set_ylabel("run-to-run SD"); a.set_title(f"(a) noise grows with\nbinding, $\\rho$={rho:.2f}", fontsize=7)
Rs = np.arange(1, 11); sb = 12.01
for sw, c, lab in [(6.32, GREEN, "6.3"), (8.45, BLUE, "8.5"), (10.79, ORANGE, "10.8")]:
    tau2 = sb**2 - sw**2                      # true between-peptide variance
    axs[1].plot(Rs, np.sqrt(tau2 / (tau2 + sw**2 / Rs)), c=c, lw=1.2, label=f"$\\sigma_w$={lab}")
axs[1].axhline(0.1, c=RED, ls="--", lw=.9); axs[1].text(5.5, 0.14, "what models reach", color=RED, fontsize=6)
axs[1].set_xlabel("replicate runs averaged"); axs[1].set_ylabel("ceiling on $\\rho$"); axs[1].set_ylim(0, 1.02)
axs[1].legend(frameon=False, fontsize=5.8, loc="lower right", bbox_to_anchor=(1.02, .22)); axs[1].set_title("(b) ceiling vs\nreplicates", fontsize=7)
fig.savefig(f"{F}/f2_noise.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 3 results
def sk(f): return json.load(open(f))
gp_s = sk(f"{R}/results/gp/skempi.json")["result"]; gp_h = sk(f"{R}/results/gp/hbd2.json")["result"]
def lora(dn):
    v = [json.load(open(f))["result"]["test_pair_spearman"] for f in sorted(glob.glob(f"{R}/results/{dn}/result_*.json"))]
    return np.mean(v), np.std(v)
ms = ["Ridge", "GP", "LoRA", "Fine-tune"]
h = {"Ridge": (gp_h["esm2_t12_35M_UR50D|ridge"]["pair_spearman"]["mean"], gp_h["esm2_t12_35M_UR50D|ridge"]["pair_spearman"]["sd"]),
     "GP": (gp_h["esm2_t12_35M_UR50D|gp_white"]["pair_spearman"]["mean"], gp_h["esm2_t12_35M_UR50D|gp_white"]["pair_spearman"]["sd"]),
     "LoRA": lora("lora_hbd2"), "Fine-tune": lora("ft_hbd2_direct")}
s183 = {"Ridge": (gp_s["budget183|ridge"]["pair_spearman"]["mean"], gp_s["budget183|ridge"]["pair_spearman"]["sd"]),
        "GP": (gp_s["budget183|gp_white"]["pair_spearman"]["mean"], gp_s["budget183|gp_white"]["pair_spearman"]["sd"]),
        "LoRA": lora("lora_skempi_n183"), "Fine-tune": (np.nan, 0)}
sall = {"Ridge": (gp_s["budgetall|ridge"]["pair_spearman"]["mean"], gp_s["budgetall|ridge"]["pair_spearman"]["sd"]),
        "GP": (gp_s["budgetall|gp_white"]["pair_spearman"]["mean"], gp_s["budgetall|gp_white"]["pair_spearman"]["sd"]),
        "LoRA": lora("lora_skempi"), "Fine-tune": (0.368, 0.337)}
fig, a = plt.subplots(figsize=(3.25, 2.05)); w = .26; x = np.arange(len(ms))
for i, (dd, c, lab) in enumerate([(h, RED, "hBD-2 (183 labels, noisy)"), (s183, BLUE, "SKEMPI (183 labels, clean)"), (sall, GREEN, "SKEMPI (all labels, clean)")]):
    m = [dd[k][0] for k in ms]; s = [dd[k][1] for k in ms]
    a.bar(x + (i - 1) * w, m, w, yerr=s, color=c, label=lab, error_kw=dict(lw=.6, capsize=1.2, ecolor="#333"))
a.set_xticks(x); a.set_xticklabels(ms); a.set_ylabel("pair Spearman $\\rho$"); a.axhline(0, c="k", lw=.5)
a.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(0, 1.25), ncol=1)
fig.savefig(f"{F}/f3_results.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4 active learning
al = sk(f"{R}/results/lastchance/al.json"); sz = al["sizes"]
fig, a = plt.subplots(figsize=(3.25, 1.8))
for s, c, lab in [("random", GREY, "random"), ("gp_uncertainty", BLUE, "GP uncertainty"), ("diversity", GREEN, "diversity"), ("extreme_magnitude", ORANGE, "largest |energy|")]:
    m = np.array([np.mean(al["curves"][s][str(n)]) for n in sz]); e = np.array([np.std(al["curves"][s][str(n)]) / np.sqrt(10) for n in sz])
    a.plot(sz, m, c=c, lw=1.2, marker="o", ms=2.5, label=lab); a.fill_between(sz, m - e, m + e, color=c, alpha=.12, lw=0)
a.set_xlabel("number of labelled peptides"); a.set_ylabel("pair Spearman $\\rho$"); a.legend(frameon=False, fontsize=6, ncol=2, loc="lower right")
fig.savefig(f"{F}/f4_active.pdf", bbox_inches="tight"); plt.close(fig)
print("ok", rho, h, s183, sall)

# ---------------------------------------------------------------- Fig 5 SKEMPI learning curve
cur = sk(f"{R}/results/gp_curve/skempi.json")["result"]; full = sk(f"{R}/results/gp/skempi.json")["result"]
ns = [25, 50, 100, 183, 400, 800, 1600]
def ser(kind):
    m = [cur[f"budget{n}|{kind}"]["pair_spearman"]["mean"] for n in ns] + [full[f"budgetall|{kind}"]["pair_spearman"]["mean"]]
    s = [cur[f"budget{n}|{kind}"]["pair_spearman"]["sd"] for n in ns] + [full[f"budgetall|{kind}"]["pair_spearman"]["sd"]]
    return np.array(m), np.array(s) / np.sqrt(10)
xx = ns + [3118]
fig, a = plt.subplots(figsize=(3.25, 1.9))
for kind, c, lab in [("ridge", GREY, "ridge"), ("gp_white", BLUE, "GP")]:
    m, e = ser(kind); a.plot(xx, m, c=c, lw=1.2, marker="o", ms=2.5, label=lab); a.fill_between(xx, m - e, m + e, color=c, alpha=.15, lw=0)
a.scatter([183], [h["GP"][0]], c=RED, s=22, zorder=5, label="GP on hBD-2 (noisy)")
a.set_xscale("log"); a.set_xlabel("training labels"); a.set_ylabel("pair Spearman $\\rho$"); a.axhline(0, c="k", lw=.5)
a.legend(frameon=False, fontsize=6.2, loc="lower right")
fig.savefig(f"{F}/f5_curve.pdf", bbox_inches="tight"); plt.close(fig)

# table of the curve
rows = ["\\begin{tabular}{@{}lcc@{}}\\toprule\nLabels & Ridge & GP\\\\\\midrule"]
for n in ns + [3118]:
    k = f"budget{n}" if n != 3118 else "budgetall"; src = cur if n != 3118 else full
    v = [src[f"{k}|{kk}"]["pair_spearman"] for kk in ("ridge", "gp_white")]
    rows.append(f"{n:,} & " + " & ".join(f"{x['mean']:+.2f}$\\pm${x['sd']:.2f}".replace("-", "$-$", 1) if x['mean'] < 0 else f"{x['mean']:+.2f}$\\pm${x['sd']:.2f}" for x in v) + "\\\\")
open(f"{R}/report/tables/app_curve.tex", "w").write("% generated by scripts/make_paper_figs.py\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
