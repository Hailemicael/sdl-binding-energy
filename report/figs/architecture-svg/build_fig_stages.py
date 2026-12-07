#!/usr/bin/env python3
"""Figure 1 in the three-stage style: encode -> compare -> bound.

Structures are deposited PDB coordinates (ribbon.py); the numbers in stage 3
come from the project's own results files.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ribbon import ribbon_svg

PDB = "/tmp/claude-1000/s/414803775439/scratchpad/pdb/"
W, H = 1200, 712

NAVY, STEEL = "#2E5F8A", "#6B86B0"
CARD, EMB, BAR = "#DEE5F3", "#9FB4D8", "#CBD8EE"
ORANGE, ORANGEF = "#C2410C", "#FBE4D5"
INK, MID = "#111111", "#4a4f55"

o: list[str] = []
def add(s): o.append(s)

def rbox(x, y, w, h, r=10, fill="#ffffff", stroke=NAVY, sw=2.2, extra=""):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}" {extra}/>')

def txt(x, y, s, size=20, anchor="middle", fill=INK, weight="normal", style="normal"):
    add(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" '
        f'font-weight="{weight}" font-style="{style}">{s}</text>')

def up(x, y0, y1, col=INK, sw=2.6):
    add(f'<path d="M{x},{y0} L{x},{y1}" stroke="{col}" stroke-width="{sw}" '
        f'marker-end="url(#up)"/>')

add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    f'role="img" aria-label="Three stages. One, a protein language model encodes a peptide. '
    f'Two, an antisymmetric pairwise head turns two peptide embeddings into a predicted energy '
    f'difference. Three, the attainable correlation is bounded by the reliability of the labels.">')
add(f'''<defs>
<marker id="up" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="4.4" markerHeight="4.4" orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" fill="{INK}"/></marker>
<marker id="upo" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="4.4" markerHeight="4.4" orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" fill="{ORANGE}"/></marker>
<linearGradient id="za" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#bcd4ec"/><stop offset="100%" stop-color="#2E5F8A"/></linearGradient>
<linearGradient id="zb" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f9d6bd"/><stop offset="100%" stop-color="#C2410C"/></linearGradient>
</defs>''')
add('<style>text{font-family:"Times New Roman",Times,serif}</style>')
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

SEQ = ["V", "F", "C", "P", "R", "R", "…"]

# ══════════════ stage 1 — protein language model ══════════════
C1 = 200
xs = [56 + i * 42 for i in range(7)]
for x in xs:
    rbox(x, 540, 36, 40, 7)
    txt(x + 18, 569, SEQ[xs.index(x)], 23, weight="bold")
    up(x + 18, 536, 512)

add(f'<rect x="52" y="224" width="300" height="286" rx="22" fill="#c9d3ea" stroke="{STEEL}" stroke-width="2"/>')
add(f'<rect x="44" y="232" width="300" height="286" rx="22" fill="#d6ddf0" stroke="{STEEL}" stroke-width="2"/>')
add(f'<rect x="36" y="240" width="300" height="286" rx="22" fill="{CARD}" stroke="{STEEL}" stroke-width="2.4"/>')
rbox(60, 430, 252, 72, 14, "#ffffff", STEEL, 2)
txt(186, 475, "Multi-Head Attention", 23)
rbox(60, 280, 252, 72, 14, "#ffffff", STEEL, 2)
txt(186, 325, "Feed-Forward Network", 22)
for i in range(7):
    up(72 + i * 40, 424, 358)
txt(186, 266, "× 12 layers, lowest 4 frozen", 16, fill=MID, style="italic")

for x in xs:
    up(x + 18, 236, 206)
for x in xs:
    rbox(x, 160, 36, 40, 7, EMB, STEEL, 2)
txt(C1, 140, "one vector per residue", 17, fill=MID, style="italic")

# ══════════════ stage 2 — antisymmetric pairwise head ══════════════
C2 = 600
tx = [480 + i * 36 for i in range(7)]
for lab, y, mark, col in (("b", 540, 4, ORANGE), ("a", 478, None, NAVY)):
    for i, x in enumerate(tx):
        hl = (mark is not None and i == mark)
        rbox(x, y, 31, 34, 6, ORANGEF if hl else "#ffffff", ORANGE if hl else NAVY, 2.4 if hl else 2)
        ch = "A" if hl else SEQ[i]
        txt(x + 15.5, y + 25, ch, 20, weight="bold", fill=ORANGE if hl else INK)
    txt(462, y + 25, lab, 21, anchor="end", fill=col, style="italic")
    up(C2, y - 4, y - 24)
txt(740, 503, "peptide a", 16, anchor="start", fill=NAVY, style="italic")
txt(740, 565, "peptide b, one substitution", 16, anchor="start", fill=ORANGE, style="italic")

rbox(462, 400, 276, 48, 10, BAR, NAVY, 2.4)
txt(C2, 431, "ESM-2 encoder, shared weights", 20, weight="bold")

up(548, 396, 372); up(652, 396, 372)
add('<rect x="534" y="330" width="28" height="42" rx="5" fill="url(#za)" stroke="#1d4260" stroke-width="1.6"/>')
add('<rect x="638" y="330" width="28" height="42" rx="5" fill="url(#zb)" stroke="#7c2d06" stroke-width="1.6"/>')
txt(528, 358, "z<tspan font-size='14' dy='4'>a</tspan>", 21, anchor="end", fill=NAVY, style="italic")
txt(632, 358, "z<tspan font-size='14' dy='4'>b</tspan>", 21, anchor="end", fill=ORANGE, style="italic")
txt(690, 356, "mean-pooled,", 15, anchor="start", fill=MID, style="italic")
txt(690, 372, "480-d", 15, anchor="start", fill=MID, style="italic")

rbox(462, 248, 128, 44, 9, "#eaf0f9", NAVY, 2)
txt(526, 277, "[ z<tspan font-size='14' dy='4'>a</tspan><tspan dy='-4'> , z</tspan><tspan font-size='14' dy='4'>b</tspan><tspan dy='-4'> ]</tspan>", 20)
rbox(610, 248, 128, 44, 9, ORANGEF, ORANGE, 2)
txt(674, 277, "[ z<tspan font-size='14' dy='4'>b</tspan><tspan dy='-4'> , z</tspan><tspan font-size='14' dy='4'>a</tspan><tspan dy='-4'> ]</tspan>", 20)
add(f'<path d="M548,330 L548,312 M652,330 L652,312 M526,312 L674,312" '
    f'stroke="{INK}" stroke-width="2.2" fill="none"/>')
add(f'<circle cx="548" cy="312" r="3.4" fill="{INK}"/><circle cx="652" cy="312" r="3.4" fill="{INK}"/>')
up(526, 312, 296); up(674, 312, 296)
txt(600, 306, "both", 15, fill=MID, style="italic")

rbox(478, 178, 96, 42, 9, "#fdf4e3", "#B45309", 2)
txt(526, 207, "g", 24, style="italic")
rbox(626, 178, 96, 42, 9, "#fdf4e3", "#B45309", 2)
txt(674, 207, "g", 24, style="italic")
up(526, 244, 226); up(674, 244, 226)
add(f'<path d="M574,199 L626,199" stroke="{MID}" stroke-width="1.8" stroke-dasharray="6 4"/>')
add('<rect x="576" y="188" width="48" height="20" fill="#ffffff"/>')
txt(600, 204, "same", 15, fill=MID, style="italic")

add(f'<circle cx="{C2}" cy="130" r="22" fill="#ffffff" stroke="{INK}" stroke-width="2.4"/>')
txt(C2, 139, "–", 30)
add(f'<path d="M526,174 L526,152 L574,152 L574,136" stroke="{INK}" stroke-width="2.4" fill="none" marker-end="url(#up)"/>')
add(f'<path d="M674,174 L674,152 L626,152 L626,136" stroke="{INK}" stroke-width="2.4" fill="none" marker-end="url(#up)"/>')
txt(548, 146, "+", 20); txt(652, 146, "–", 20)

rbox(452, 44, 296, 48, 10, "#fdf4e3", "#B45309", 2.4)
txt(C2, 75, "f(a,b) = predicted ΔΔG", 22, weight="bold")
up(C2, 104, 96)
txt(C2, 30, "f(a,b) = – f(b,a)   and   f(a,a) = 0,  exactly", 17, fill=MID, style="italic")

# ══════════════ stage 3 — the ceiling ══════════════
C3 = 1000
rbd, meta = ribbon_svg(PDB + "6M0J.pdb", "E", (828, 48, 962, 182), (110, 126, 140),
                       width=2.6, fade=0.82)
SCALE = meta["scale"]
bd2, _ = ribbon_svg(PDB + "1FD3.pdb", "A", (0, 0, 0, 0), (46, 95, 138),
                    highlight=(18, 30), hl_rgb=(194, 65, 12), width=5.0, fade=0.70,
                    scale=SCALE, center=(1086, 118))
add(f"<g>{rbd}</g>")
add(f"<g>{bd2}</g>")
add(f'<path d="M972,124 L1000,124 M1034,124 L1050,124" stroke="{MID}" stroke-width="1.8" stroke-dasharray="5 4"/>')
txt(1017, 129, "binds", 16, fill=MID, style="italic")
txt(895, 205, "spike RBD", 18, fill="#55616b")
txt(895, 224, "6M0J", 14, fill=MID, style="italic")
txt(1086, 205, "hBD-2", 18, fill=NAVY)
txt(1086, 224, "1FD3, residues 18–30 varied", 14, fill=MID, style="italic")

PX0, PX1 = 900, 1170
def xr(r): return PX0 + (r + 0.2) / 1.2 * (PX1 - PX0)
TOP, BOT = 300, 470
add(f'<rect x="{xr(0.44):.1f}" y="{TOP}" width="{xr(0.71)-xr(0.44):.1f}" height="{BOT-TOP}" fill="{ORANGEF}"/>')
txt((xr(0.44)+xr(0.71))/2, 292, "attainable", 16, fill=ORANGE, style="italic")
add(f'<path d="M{xr(0):.1f},{TOP} L{xr(0):.1f},{BOT}" stroke="{MID}" stroke-width="1.6" stroke-dasharray="5 4"/>')
for name, val, sd, fill, y in (("SKEMPI 2.0", 0.327, 0.225, NAVY, 336),
                               ("hBD-2, two-stage", 0.053, None, "#ffffff", 392),
                               ("hBD-2, direct", 0.095, None, "#ffffff", 436)):
    txt(PX0 - 8, y + 6, name, 17, anchor="end", fill=MID)
    if sd:
        add(f'<path d="M{xr(val-sd):.1f},{y} L{xr(val+sd):.1f},{y}" stroke="{INK}" stroke-width="2"/>')
        add(f'<path d="M{xr(val-sd):.1f},{y-7} L{xr(val-sd):.1f},{y+7} M{xr(val+sd):.1f},{y-7} '
            f'L{xr(val+sd):.1f},{y+7}" stroke="{INK}" stroke-width="2"/>')
    add(f'<circle cx="{xr(val):.1f}" cy="{y}" r="7" fill="{fill}" stroke="{INK}" stroke-width="2"/>')
    if sd:
        txt(xr(val), y - 16, f"+{val:.3f}", 15, fill=MID)
    else:
        txt(xr(val) + 13, y + 5, f"+{val:.3f}", 15, anchor="start", fill=MID)
add(f'<path d="M{PX0},{BOT} L{PX1},{BOT}" stroke="{INK}" stroke-width="2"/>')
for t in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
    add(f'<path d="M{xr(t):.1f},{BOT} L{xr(t):.1f},{BOT+6}" stroke="{INK}" stroke-width="2"/>')
    txt(xr(t), BOT + 24, f"{t:.1f}".replace("-", "−"), 15)
txt((PX0+PX1)/2, BOT + 48, "pooled pair Spearman ρ", 18, fill=MID)
txt((PX0+PX1)/2, BOT + 72, "label noise caps ρ at 0.44 – 0.71", 17, fill=ORANGE, style="italic")

# ══════════════ stage plates ══════════════
PLATE = [(C1, "Protein Language Model", None),
         (C2, "Antisymmetric", "Pairwise Head"),
         (C3, "Reliability-Bounded", "Evaluation")]
for cx, l1, l2 in PLATE:
    rbox(cx - 174, 622, 348, 76, 14, "#ffffff", INK, 3)
    if l2:
        txt(cx, 654, l1, 26, weight="bold")
        txt(cx, 684, l2, 26, weight="bold")
    else:
        txt(cx, 669, l1, 26, weight="bold")
for x in (392, 792):
    add(f'<path d="M{x},646 L{x+22},646 L{x+22},636 L{x+44},660 L{x+22},684 L{x+22},674 '
        f'L{x},674 z" fill="#ffffff" stroke="{NAVY}" stroke-width="2.4" stroke-linejoin="round"/>')

add("</svg>")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1-stages.svg")
open(out, "w").write("\n".join(o))
print("wrote", out)
