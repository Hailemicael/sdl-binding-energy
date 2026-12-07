#!/usr/bin/env python3
"""Build Figure 1: real structures + encoder + pairwise head + measured results.

Writes fig1-colour.svg. Structure panels render deposited PDB coordinates
(ribbon.py); every number in panels d and e comes from the project's own
results files.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ribbon import ribbon_svg

PDB = "/tmp/claude-1000/s/414803775439/scratchpad/pdb/"
W, H = 720, 556

BLUE, VERM, GREEN, AMBER, SLATE = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#6C7C8A"
INK, MID, SOFT = "#1a1a1a", "#44484d", "#8c9196"

o: list[str] = []
def add(s): o.append(s)

def box(x, y, w, h, fill="#ffffff", stroke=INK, sw=0.9, rx=2, extra=""):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}" {extra}/>')

def txt(x, y, s, cls="lb", anchor="start", fill=None, extra=""):
    f = f' fill="{fill}"' if fill else ""
    add(f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}"{f} {extra}>{s}</text>')

def arrow(d, stroke=INK, sw=1.0, marker="ar", dash=None):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}"{da} '
        f'marker-end="url(#{marker})"/>')

# ───────────────────────────── header ─────────────────────────────
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    f'role="img" aria-label="Figure 1. a, hBD-2 and the SARS-CoV-2 spike RBD, with the varied '
    f'13-mer highlighted. b, the ESM-2 encoder. c, the antisymmetric pairwise head. d, attained '
    f'Spearman correlation against the range attainable given label noise. e, attainable '
    f'correlation against the number of replicate trajectories averaged per peptide.">')
add('''<defs>
<marker id="ar" viewBox="0 0 10 10" refX="9.4" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse"><path d="M0,1.4 L10,5 L0,8.6 z" fill="#1a1a1a"/></marker>
<marker id="ag" viewBox="0 0 10 10" refX="9.4" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse"><path d="M0,1.4 L10,5 L0,8.6 z" fill="#8c9196"/></marker>
<marker id="av" viewBox="0 0 10 10" refX="9.4" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse"><path d="M0,1.4 L10,5 L0,8.6 z" fill="#D55E00"/></marker>
<linearGradient id="zg" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0%" stop-color="#9ecae8"/><stop offset="50%" stop-color="#0072B2"/><stop offset="100%" stop-color="#114b73"/></linearGradient>
<linearGradient id="zg2" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0%" stop-color="#f6c196"/><stop offset="50%" stop-color="#D55E00"/><stop offset="100%" stop-color="#7d3700"/></linearGradient>
<linearGradient id="slab" x1="0" y1="0" x2="1" y2="0">
  <stop offset="0%" stop-color="#e6ecf6"/><stop offset="100%" stop-color="#c7d6ea"/></linearGradient>
</defs>''')
add('''<style>
text { font-family: Helvetica, Arial, "Nimbus Sans", sans-serif; fill: #1a1a1a; }
.pl { font-size: 13px; font-weight: 700; }
.hd { font-size: 9.2px; font-weight: 700; }
.lb { font-size: 8.6px; }
.sm { font-size: 7.4px; fill: #44484d; }
.xs { font-size: 6.4px; fill: #6a7076; }
.tk { font-size: 7px; }
.mn { font-family: "Courier New", monospace; font-size: 7.6px; }
.it { font-style: italic; }
</style>''')
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# ═════════════════════════════ a — the system ═════════════════════════════
txt(8, 20, "a", "pl")
rbd, meta = ribbon_svg(PDB + "6M0J.pdb", "E", (18, 38, 176, 180), (108, 124, 138),
                       width=2.3, fade=0.82)
SCALE = meta["scale"]
bd2, _ = ribbon_svg(PDB + "1FD3.pdb", "A", (0, 0, 0, 0), (0, 114, 178),
                    highlight=(18, 30), hl_rgb=(213, 94, 0), width=4.2, fade=0.70,
                    scale=SCALE, center=(262, 112))
add(f'<g>{rbd}</g>')
add(f'<g>{bd2}</g>')

txt(97, 196, "SARS-CoV-2 spike RBD", "lb", "middle", SLATE)
txt(97, 206, "PDB 6M0J, chain E", "xs", "middle")
txt(262, 196, "hBD-2", "lb", "middle", BLUE)
txt(262, 206, "PDB 1FD3, chain A", "xs", "middle")
txt(262, 215, "drawn at the same scale", "xs", "middle")

# interface bracket
add(f'<path d="M172,118 L186,118 M202,118 L216,118" fill="none" stroke="{SOFT}" '
    f'stroke-width="0.9" stroke-dasharray="3 2"/>')
txt(194, 121, "binds", "xs", "middle")
add(f'<rect x="200" y="24" width="124" height="13" rx="2" fill="#fdefe8" stroke="{VERM}" stroke-width="0.8"/>')
txt(262, 33, "RES 18–30, the varied 13-mer", "xs", "middle", "#9c4500")
txt(16, 231, "281 variants of the 13-mer; binding energy from MM-GBSA over one 100-frame trajectory each", "xs")

# ═════════════════════════════ b — the encoder ═════════════════════════════
txt(352, 20, "b", "pl")
WT = "VFCPRRYKQIGTC"
MUT = "VFCPRAYKQIGTC"
CLASS = {c: k for k, s in {
    "hyd": "AVLIMF", "aro": "FWY", "bas": "KRH", "acid": "DE",
    "pol": "STNQ", "spc": "GPC"}.items() for c in s}
FILL = {"hyd": "#efe4b0", "aro": "#dcc9ea", "bas": "#b9d2ee", "acid": "#f3c3c3",
        "pol": "#c9e8da", "spc": "#e4e6e8"}

def chips(x0, y, seq, mark=None):
    for i, c in enumerate(seq):
        x = x0 + i * 17.6
        hl = (mark is not None and i == mark)
        box(x, y, 15.4, 15.4, FILL[CLASS.get(c, "spc")],
            VERM if hl else "#9aa0a7", 1.3 if hl else 0.6, 1.6)
        txt(x + 7.7, y + 10.8, c, "mn", "middle",
            VERM if hl else INK, 'font-weight="700"' if hl else "")

chips(388, 36, WT)
chips(388, 62, MUT, mark=5)
txt(382, 47, "a", "lb it", "end", BLUE)
txt(382, 73, "b", "lb it", "end", VERM)
txt(618, 47, "wild type", "xs")
txt(618, 73, "R6 → A", "xs", fill="#9c4500")

# transformer: the 12 layers drawn explicitly, with the frozen ones marked
arrow("M502,80 L502,92")
SX, SW, BH, GAP = 454, 96, 3.2, 1.1
for i in range(12):                      # layer 1 (input side) at the top
    y = 95 + i * (BH + GAP)
    frozen = i < 4
    add(f'<rect x="{SX}" y="{y:.1f}" width="{SW}" height="{BH}" rx="1" '
        f'fill="{"#d7dbdf" if frozen else "#aecbe8"}" '
        f'stroke="{"#9aa0a7" if frozen else "#5b90c2"}" stroke-width="0.5"/>')
TOPB, MIDB, BOTB = 95, 95 + 4 * (BH + GAP), 95 + 12 * (BH + GAP) - GAP
add(f'<path d="M450,{TOPB} L446,{TOPB} L446,{MIDB-GAP:.1f} L450,{MIDB-GAP:.1f}" fill="none" '
    f'stroke="{SOFT}" stroke-width="0.7"/>')
add(f'<path d="M450,{MIDB:.1f} L446,{MIDB:.1f} L446,{BOTB:.1f} L450,{BOTB:.1f}" fill="none" '
    f'stroke="{SOFT}" stroke-width="0.7"/>')
txt(442, (TOPB + MIDB) / 2 + 2, "4 frozen", "xs", "end")
txt(442, (MIDB + BOTB) / 2 + 2, "8 fine-tuned", "xs", "end")

# one layer, expanded
EX, EW = 572, 130
LY = [("multi-head self-attention", "#e7eff8", BLUE),
      ("add &amp; norm", "#f4f5f6", "#9aa0a7"),
      ("feed-forward", "#e7eff8", BLUE),
      ("add &amp; norm", "#f4f5f6", "#9aa0a7")]
for i, (name, fill, stroke) in enumerate(LY):
    y = 97 + i * 11.8
    box(EX, y, EW, 10, fill, stroke, 0.6, 1.5)
    txt(EX + EW / 2, y + 7, name, "xs", "middle")
    if i < 3:
        add(f'<path d="M{EX+EW/2},{y+10} L{EX+EW/2},{y+11.8:.1f}" stroke="{SOFT}" stroke-width="0.6"/>')
txt(EX + EW / 2, 92, "inside one layer", "xs", "middle", MID)
add(f'<path d="M550,{95+6*(BH+GAP):.1f} L562,{95+6*(BH+GAP):.1f} L562,97 L{EX},97" fill="none" '
    f'stroke="{SOFT}" stroke-width="0.6" stroke-dasharray="2.5 2"/>')
add(f'<path d="M550,{95+7*(BH+GAP):.1f} L562,{95+7*(BH+GAP):.1f} L562,{97+3*11.8+10:.1f} '
    f'L{EX},{97+3*11.8+10:.1f}" fill="none" stroke="{SOFT}" stroke-width="0.6" stroke-dasharray="2.5 2"/>')

txt(502, 157, "ESM-2 encoder · 12 layers · 35M parameters", "xs", "middle")

# mean pool to z
arrow("M502,163 L502,172")
txt(512, 170, "mean-pool over residues", "xs")
add('<rect x="470" y="176" width="18" height="34" rx="2" fill="url(#zg)" stroke="#114b73" stroke-width="0.7"/>')
add('<rect x="516" y="176" width="18" height="34" rx="2" fill="url(#zg2)" stroke="#7d3700" stroke-width="0.7"/>')
txt(479, 220, 'z<tspan font-size="6" dy="2">a</tspan>', "lb it", "middle", BLUE)
txt(525, 220, 'z<tspan font-size="6" dy="2">b</tspan>', "lb it", "middle", VERM)
txt(546, 194, "one 480-d vector", "xs")
txt(546, 203, "per peptide", "xs")

# ═════════════════════════════ c — the pairwise head ═════════════════════════════
txt(8, 250, "c", "pl")
box(44, 266, 104, 22, "#eef3fa", BLUE, 0.9)
txt(96, 281, '[ z<tspan font-size="6" dy="2">a</tspan><tspan dy="-2"> , z</tspan><tspan font-size="6" dy="2">b</tspan><tspan dy="-2"> ]</tspan>', "lb", "middle")
box(44, 312, 104, 22, "#fdefe8", VERM, 0.9)
txt(96, 327, '[ z<tspan font-size="6" dy="2">b</tspan><tspan dy="-2"> , z</tspan><tspan font-size="6" dy="2">a</tspan><tspan dy="-2"> ]</tspan>', "lb", "middle")
txt(96, 258, "concatenate, both orders", "xs", "middle")

box(186, 266, 92, 22, "#fdf5e6", AMBER, 0.9)
txt(232, 280, "g", "lb it", "middle")
box(186, 312, 92, 22, "#fdf5e6", AMBER, 0.9)
txt(232, 326, "g", "lb it", "middle")
add(f'<path d="M232,288 L232,312" stroke="{SOFT}" stroke-width="0.9" stroke-dasharray="3 2"/>')
add('<rect x="214" y="294" width="38" height="11" fill="#ffffff"/>')
txt(232, 302, "same MLP", "xs", "middle")
arrow("M148,277 L182,277"); arrow("M148,323 L182,323")

add(f'<circle cx="320" cy="300" r="11" fill="#ffffff" stroke="{INK}" stroke-width="0.9"/>')
txt(320, 304, "–", "hd", "middle")
arrow("M278,277 L306,277 L306,292")
arrow("M278,323 L306,323 L306,308")
txt(300, 272, "+", "sm", "end"); txt(300, 330, "–", "sm", "end")

box(352, 286, 160, 28, "#fdf5e6", AMBER, 0.9)
txt(432, 304, '<tspan class="it">f</tspan>(a,b) = predicted ΔΔG', "lb", "middle")
arrow("M331,300 L348,300")

txt(528, 282, "Exact for every weight", "hd", fill="#9c4500")
txt(528, 294, '<tspan class="it">f</tspan>(a,b) = –<tspan class="it">f</tspan>(b,a)', "sm")
txt(528, 305, '<tspan class="it">f</tspan>(a,a) = 0', "sm")

box(352, 330, 160, 20, "#eaf6f0", GREEN, 0.9)
txt(432, 344, 'squared error on y<tspan font-size="5.4" dy="1.6">b</tspan><tspan dy="-1.6"> – y</tspan><tspan font-size="5.4" dy="1.6">a</tspan>', "sm", "middle")
arrow("M432,314 L432,326")
box(528, 330, 174, 20, "#f3faf7", GREEN, 0.9)
txt(615, 344, "+ λ (f(a,b)+f(b,c)+f(c,a))²", "sm", "middle")
add(f'<path d="M512,340 L524,340" stroke="{INK}" stroke-width="0.9" marker-end="url(#ar)"/>')

txt(16, 364, 'Ablation heads: u(z<tspan font-size="4.8" dy="1.4">b</tspan><tspan dy="-1.4">) – u(z</tspan>'
    '<tspan font-size="4.8" dy="1.4">a</tspan><tspan dy="-1.4">), loop-consistent by construction · </tspan>'
    '<tspan class="it">g</tspan>([z<tspan font-size="4.8" dy="1.4">a</tspan><tspan dy="-1.4">, z</tspan>'
    '<tspan font-size="4.8" dy="1.4">b</tspan><tspan dy="-1.4">]), no symmetry at all.</tspan>', "xs")
txt(16, 374, "Arms: stage 1 on SKEMPI then stage 2 on hBD-2, against a direct arm that skips stage 1. A latent-variable model,", "xs")
txt(16, 384, "Reptile meta-initialisation, LSTM/GRU baselines and generation share the same protocol.", "xs")

# ═════════════════════════════ d — attained rho ═════════════════════════════
txt(8, 396, "d", "pl")
X0, X1 = 108, 330
def xr(r): return X0 + (r + 0.2) / 1.2 * (X1 - X0)
TOP, BOT = 416, 508
add(f'<rect x="{xr(0.44):.1f}" y="{TOP}" width="{xr(0.71)-xr(0.44):.1f}" height="{BOT-TOP}" fill="#fdefe8"/>')
txt((xr(0.44) + xr(0.71)) / 2, 412, "attainable on hBD-2", "xs", "middle", "#9c4500")
add(f'<path d="M{xr(0):.1f},{TOP} L{xr(0):.1f},{BOT}" stroke="{SOFT}" stroke-width="0.9" stroke-dasharray="3 2"/>')

rows = [("SKEMPI 2.0, ESM-2", 0.327, 0.225, BLUE, 434),
        ("hBD-2, two-stage", 0.053, None, "#ffffff", 466),
        ("hBD-2, direct", 0.095, None, "#ffffff", 490)]
for name, val, sd, fill, y in rows:
    txt(104, y + 3, name, "sm", "end")
    if sd:
        add(f'<path d="M{xr(val-sd):.1f},{y} L{xr(val+sd):.1f},{y}" stroke="{INK}" stroke-width="1"/>')
        add(f'<path d="M{xr(val-sd):.1f},{y-4} L{xr(val-sd):.1f},{y+4} '
            f'M{xr(val+sd):.1f},{y-4} L{xr(val+sd):.1f},{y+4}" stroke="{INK}" stroke-width="1"/>')
    add(f'<circle cx="{xr(val):.1f}" cy="{y}" r="3.6" fill="{fill}" stroke="{INK}" stroke-width="1"/>')
    lab = f"+{val:.3f} ± {sd:.3f}" if sd else f"+{val:.3f}"
    txt(336, y + 3, lab, "xs")

add(f'<path d="M{X0},{BOT} L{X1},{BOT}" stroke="{INK}" stroke-width="0.9"/>')
for t in (-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0):
    add(f'<path d="M{xr(t):.1f},{BOT} L{xr(t):.1f},{BOT+3}" stroke="{INK}" stroke-width="0.9"/>')
    txt(xr(t), BOT + 13, f"{t:.1f}".replace("-", "\u2212"), "tk", "middle")
txt((X0 + X1) / 2, BOT + 27, "Pooled pair Spearman ρ", "sm", "middle")

# ═════════════════════════════ e — the ceiling ═════════════════════════════
txt(396, 396, "e", "pl")
PX0, PX1, PY0, PY1 = 466, 690, 416, 508
def ex(R): return PX0 + (R - 1) / 9 * (PX1 - PX0)
def ey(r): return PY1 - r * (PY1 - PY0)
curves = [((6.32, "6.3"), GREEN, [0.85, 0.93, 0.95, 0.97, 0.99]),
          ((8.45, "8.5"), BLUE,  [0.71, 0.87, 0.91, 0.95, 0.97]),
          ((10.79, "10.8"), VERM, [0.44, 0.77, 0.85, 0.92, 0.96])]
Rs = [1, 2, 3, 5, 10]
add(f'<path d="M{PX0},{PY0} L{PX0},{PY1} L{PX1},{PY1}" fill="none" stroke="{INK}" stroke-width="0.9"/>')
for v in (0, 0.25, 0.5, 0.75, 1.0):
    add(f'<path d="M{PX0-3},{ey(v):.1f} L{PX0},{ey(v):.1f}" stroke="{INK}" stroke-width="0.9"/>')
    txt(PX0 - 6, ey(v) + 2.4, f"{v:.2f}", "tk", "end")
for R in Rs:
    add(f'<path d="M{ex(R):.1f},{PY1} L{ex(R):.1f},{PY1+3}" stroke="{INK}" stroke-width="0.9"/>')
    txt(ex(R), PY1 + 13, str(R), "tk", "middle")
add(f'<path d="M{PX0},{ey(0.095):.1f} L{PX1},{ey(0.095):.1f}" stroke="{SOFT}" '
    f'stroke-width="0.9" stroke-dasharray="3 2"/>')
txt(PX1, ey(0.095) - 4, "attained today, ρ = 0.095", "xs", "end")
for (_, lab), col, ys in curves:
    pts = " ".join(f"{ex(R):.1f},{ey(v):.1f}" for R, v in zip(Rs, ys))
    add(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.4"/>')
    for R, v in zip(Rs, ys):
        add(f'<circle cx="{ex(R):.1f}" cy="{ey(v):.1f}" r="2.4" fill="{col}"/>')
txt(PX0 + 64, PY0 + 30, "σ", "xs")
txt(PX0 + 68, PY0 + 32, "within", "xs", extra='font-size="5"')
txt(PX0 + 86, PY0 + 30, "(kcal mol⁻¹)", "xs")
for i, ((_, lab), col, _) in enumerate(curves):
    y = PY0 + 40 + i * 9.5
    add(f'<line x1="{PX0+64}" y1="{y}" x2="{PX0+78}" y2="{y}" stroke="{col}" stroke-width="1.4"/>')
    add(f'<circle cx="{PX0+71}" cy="{y}" r="2.2" fill="{col}"/>')
    txt(PX0 + 83, y + 2.4, lab, "xs")
add(f'<text class="sm" x="436" y="{(PY0+PY1)/2:.0f}" text-anchor="middle" '
    f'transform="rotate(-90 436 {(PY0+PY1)/2:.0f})">Attainable ρ</text>')
txt((PX0 + PX1) / 2, PY1 + 27, "Replicate trajectories per peptide, <tspan class='it'>R</tspan>", "sm", "middle")

add("</svg>")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1-colour.svg")
open(out, "w").write("\n".join(o))
print("wrote", out)
