"""Build the 15-slide presentation (python-pptx, native charts)."""
import math
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION

NAVY, TEAL, CORAL, GOLD = "0B1F3A", "14908A", "E4572E", "F2B134"
INK, MUTED, PALE, WHITE = "1B2733", "5C6B7A", "EEF3F6", "FFFFFF"
HEAD, BODY = "Cambria", "Calibri"
FIG = "/home/hailemicaelyimer/Pictures/sdl/report/figs/fig1_overview.png"
OUT = "/home/hailemicaelyimer/Pictures/sdl/report/slides/presentation.pptx"

def rgb(h): return RGBColor.from_string(h)
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
state = {"n": 0}

def bg(s, color):
    f = s.background.fill; f.solid(); f.fore_color.rgb = rgb(color)

def box(s, x, y, w, h, fill=None, shape=MSO_SHAPE.RECTANGLE, line=None, name=None, shadow=False):
    sp = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill: sp.fill.solid(); sp.fill.fore_color.rgb = rgb(fill)
    else: sp.fill.background()
    if line: sp.line.color.rgb = rgb(line); sp.line.width = Pt(1)
    else: sp.line.fill.background()
    if not shadow:
        from pptx.oxml.ns import qn
        sp._element.spPr.append(sp._element.makeelement(qn("a:effectLst"), {}))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: sp.adjustments[0] = 0.08
    if name: sp.name = name
    return sp

def text(s, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, space=0, name=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs if isinstance(runs, list) else [runs]
    for i, p_ in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if space: p.space_after = Pt(space)
        segs = p_ if isinstance(p_, list) else [p_]
        for seg in segs:
            t, o = (seg, {}) if isinstance(seg, str) else seg
            r = p.add_run(); r.text = t; f = r.font
            f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold); f.italic = o.get("italic", italic)
            f.name = o.get("font", font); f.color.rgb = rgb(o.get("color", color))
    if name: tb.name = name
    return tb

def slide(title=None, section=None, dark=False, notes=""):
    s = prs.slides.add_slide(BLANK); state["n"] += 1
    bg(s, NAVY if dark else WHITE)
    if title:
        text(s, 0.6, 0.55, 12.1, 0.9, title, size=32, bold=True, font=HEAD,
             color=WHITE if dark else NAVY, anchor=MSO_ANCHOR.MIDDLE, name="Title")
    if section:
        text(s, 0.6, 0.3, 8, 0.3, section.upper(), size=12, bold=True, color=TEAL if not dark else GOLD)
    text(s, 0.6, 7.05, 9, 0.3, "Few-label binding-energy prediction  |  NC A&T State University",
         size=10, color=MUTED if not dark else "9FB3C8")
    text(s, 12.1, 7.05, 0.65, 0.3, str(state["n"]), size=10, color=MUTED if not dark else "9FB3C8", align=PP_ALIGN.RIGHT)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s

def card(s, x, y, w, h, head, body, accent=TEAL, num=None, body_size=17):
    box(s, x, y, w, h, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    cx = x + 0.3
    if num is not None:
        c = box(s, cx, y + 0.3, 0.55, 0.55, fill=accent, shape=MSO_SHAPE.OVAL)
        tf = c.text_frame; tf.margin_left = tf.margin_right = 0
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = str(num); r.font.size = Pt(18); r.font.bold = True
        r.font.color.rgb = rgb(WHITE); r.font.name = BODY
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        hy = y + 1.05
    else: hy = y + 0.3
    text(s, cx, hy, w - 0.6, 0.45, head, size=19, bold=True, color=NAVY, font=HEAD)
    text(s, cx, hy + 0.55, w - 0.6, h - (hy - y) - 0.8, body, size=body_size, color=INK, space=8)

def stat(s, x, y, w, big, label, color=TEAL, big_size=54):
    text(s, x, y, w, 0.95, big, size=big_size, bold=True, font=HEAD, color=color)
    text(s, x, y + 1.0, w, 0.9, label, size=15, color=MUTED)

def style_chart(ch, legend=True, size=14):
    ch.font.size = Pt(size); ch.font.name = BODY; ch.font.color.rgb = rgb(INK)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)

def color_series(ch, colors):
    for ser, c in zip(ch.plots[0].series, colors):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(c)

def grid(ax):
    ax.has_major_gridlines = True
    ax.major_gridlines.format.line.color.rgb = rgb("DDE3E8"); ax.major_gridlines.format.line.width = Pt(0.75)
    ax.format.line.fill.background()

# ---------------------------------------------------------------- 1 title
s = slide(dark=True, notes="Introduce the topic: predicting how a mutation changes binding energy with very few labels. Mention the two parts: the SKEMPI benchmark and the SARS-CoV-2 peptide application.")
box(s, 8.6, -0.8, 6, 6, fill="12335A", shape=MSO_SHAPE.OVAL)
box(s, 10.2, 3.9, 4.4, 4.4, fill="0F2B4D", shape=MSO_SHAPE.OVAL)
text(s, 0.8, 1.2, 9.3, 0.4, "STATISTICAL DEEP LEARNING  |  FINAL PROJECT", size=14, bold=True, color=GOLD)
text(s, 0.8, 1.9, 9.6, 2.2, ["Few-Label Binding-Energy Prediction", "with Protein Language Models"],
     size=36, bold=True, font=HEAD, color=WHITE)
text(s, 0.8, 4.25, 9.4, 0.6, "From SKEMPI to SARS-CoV-2 peptides", size=26, color="BFE3E0", font=HEAD, italic=True)
text(s, 0.8, 5.7, 9, 1.0, [[("Hailemicael Lulseged Yimer", {"bold": True, "size": 18, "color": WHITE})],
     "Department of Computer Science, North Carolina A&T State University"],
     size=14, color="9FB3C8", space=4)

# ---------------------------------------------------------------- 2 problem
s = slide("Why predicting binding changes is hard", "The problem", notes="A mutation can make two proteins stick together more or less. Scoring variants from sequence alone is cheap, but labels are scarce (experiments) or noisy (simulations).")
card(s, 0.6, 1.9, 3.9, 3.7, "The goal", "Predict how a mutation changes binding energy, from sequence alone. No structure needed, so thousands of variants can be scored in seconds.", TEAL, 1)
card(s, 4.72, 1.9, 3.9, 3.7, "Labels are scarce", "Measured binding changes are expensive. SKEMPI 2.0, the main benchmark, has only 4,538 mutants across 154 protein complexes.", CORAL, 2)
card(s, 8.84, 1.9, 3.9, 3.7, "Labels can be noisy", "Simulated energies (MM-GBSA) are cheaper but unstable: repeating one simulation can change the answer by 8 to 11 kcal/mol.", GOLD, 3)

# ---------------------------------------------------------------- 3 questions
s = slide("Research questions and contributions", "Introduction", notes="Three questions. Q1 and Q2 are on SKEMPI, Q3 is the SARS-CoV-2 application. The contributions are the antisymmetric model, the systematic comparison, and the reliability ceiling.")
qs = [("Q1", "How well does a fine-tuned protein language model with an antisymmetric head predict binding changes, and when does pretraining beat training from scratch?"),
      ("Q2", "Do small-data methods (Gaussian process, LoRA, meta-learning, consistency penalty) improve on it?"),
      ("Q3", "Do the same tools work on 281 noisy SARS-CoV-2 peptide energies, and what limits them?")]
for i, (q, t) in enumerate(qs):
    y = 1.85 + i * 1.3
    box(s, 0.6, y, 7.4, 1.15, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    c = box(s, 0.85, y + 0.28, 0.65, 0.6, fill=TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, 0.85, y + 0.28, 0.65, 0.6, q, size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.7, y + 0.12, 6.1, 0.95, t, size=15, anchor=MSO_ANCHOR.MIDDLE)
box(s, 8.4, 1.85, 4.35, 3.75, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 8.7, 2.05, 3.8, 0.4, "What we contribute", size=19, bold=True, color=GOLD, font=HEAD)
text(s, 8.7, 2.6, 3.8, 2.9, ["An antisymmetric pairwise model on ESM-2", "A controlled comparison of six small-data methods", "A label-reliability ceiling from replicate simulations"],
     size=15, color=WHITE, space=10)

# ---------------------------------------------------------------- 4 related work
s = slide("Related work and how we differ", "Related work", notes="Protein language models, pairwise antisymmetry, small-data learning, and label noise. Our contribution is combining them in one controlled study and measuring the noise ceiling.")
rw = [("Protein language models", "ESM-1b and ESM-2 learn from huge unlabelled sequence sets. Zero-shot mutation scores already correlate with effects.", "Lin 2023, Rives 2021, Meier 2021"),
      ("Antisymmetric models", "Predicting the difference of two sequences with a sign-flip guarantee improves consistency.", "Benevenuta 2021"),
      ("Small-data learning", "Gaussian processes, LoRA, Reptile and MAML are standard when labels are few.", "Rasmussen 2006, Hu 2022, Finn 2017"),
      ("Noisy labels", "Robust losses, noise-aware weighting and multi-fidelity models handle unreliable labels.", "Huber 1964, Kennedy 2001")]
for i, (h, b, c) in enumerate(rw):
    x = 0.6 + (i % 2) * 6.15; y = 1.8 + (i // 2) * 2.45
    box(s, x, y, 5.95, 2.25, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x + 0.3, y + 0.25, 5.4, 0.4, h, size=19, bold=True, color=NAVY, font=HEAD)
    text(s, x + 0.3, y + 0.8, 5.4, 1.0, b, size=15)
    text(s, x + 0.3, y + 1.75, 5.4, 0.35, c, size=12, color=TEAL, bold=True)
text(s, 0.6, 6.55, 12, 0.35, "Our difference: a controlled comparison, a size-matched noisy test, and a measured noise ceiling.", size=14, italic=True, color=MUTED)

# ---------------------------------------------------------------- 5 data
s = slide("Two datasets: one clean, one noisy", "Data", notes="SKEMPI is split by complex so the test complexes are never seen. hBD-2 has 281 peptides, almost all single mutants of one parent, with one simulation run each for 265 of them.")
box(s, 0.6, 1.8, 6.0, 4.95, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 0.9, 2.0, 5.4, 0.45, "SKEMPI 2.0 (core)", size=22, bold=True, font=HEAD, color=NAVY)
text(s, 0.9, 2.5, 5.4, 0.4, "Measured binding changes, experimental", size=14, color=MUTED)
stat(s, 0.9, 3.0, 2.6, "4,538", "mutants")
stat(s, 3.6, 3.0, 2.6, "154", "complexes")
text(s, 0.9, 4.85, 5.4, 1.8, ["Split by complex: 100 / 23 / 31", "Label budgets: 3 or 8 per complex, or all", "Wild type scores 0 by definition"], size=15, space=6)
box(s, 6.75, 1.8, 6.0, 4.95, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 7.05, 2.0, 5.4, 0.45, "SARS-CoV-2 peptides", size=22, bold=True, font=HEAD, color=WHITE)
text(s, 7.05, 2.5, 5.4, 0.4, "Application data: MM-GBSA energies from simulations", size=14, color="9FB3C8")
stat(s, 7.05, 3.0, 2.6, "281", "13-mer peptides", color=GOLD)
stat(s, 9.75, 3.0, 2.8, "265", "have a single run", color=GOLD)
text(s, 7.05, 4.85, 5.4, 1.8, ["1 wild type + 247 single mutants + 33 blocks", "Split 183 / 42 / 56, over 10 random seeds", "Mean energy -20.9, SD 12.0 kcal/mol"], size=15, color=WHITE, space=6)

# ---------------------------------------------------------------- 6 architecture
s = slide("Model: antisymmetric pairwise head", "Method", notes="Walk through the figure left to right: language model, pairwise head, evaluation. The key idea is that swapping a and b flips the sign exactly, by construction.")
pic_w = 9.1; pic_h = pic_w * 2136 / 3600
s.shapes.add_picture(FIG, Inches((13.333 - pic_w) / 2), Inches(1.5), Inches(pic_w), Inches(pic_h))

# ---------------------------------------------------------------- 7 method detail
s = slide("Experimental setup and metrics", "Method", notes="The prediction is g of (za, zb) minus g of (zb, za), so f(a,b) = -f(b,a) and f(a,a) = 0 hold exactly. Main metric: pair Spearman, the rank correlation between predicted and true differences over all test pairs, pooled across held-out complexes. Also per-complex Spearman, MAE and RMSE in kcal/mol (on SKEMPI at 3 labels ESM-2 has MAE 2.00 against 2.45 for the GRU and 2.49 for the LSTM), RMSE against the predict-the-mean baseline, repeated 5-fold out-of-fold rho, and paired Wilcoxon tests with mean and SD over seeds.")
box(s, 0.6, 1.6, 12.15, 1.15, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 0.6, 1.6, 12.15, 1.15, [[("f(a, b)  =  g([z", {}), ("a", {"size": 14}), (", z", {}), ("b", {"size": 14}), ("])  \u2212  g([z", {}), ("b", {"size": 14}), (", z", {}), ("a", {"size": 14}), ("])", {})]],
     size=32, bold=True, font=HEAD, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
card(s, 0.6, 3.0, 3.9, 3.75, "Setup and training", [[("Splits: ", {"bold": True}), "by complex (SKEMPI), 183/42/56 peptides (hBD-2); 3 to 10 seeds"], [("Model: ", {"bold": True}), "ESM-2 35M, lowest 4 layers frozen, 2-layer MLP head, AdamW, squared error; best epoch on validation"]], TEAL, body_size=15)
card(s, 4.72, 3.0, 3.9, 3.75, "Compared against", "LSTM and GRU from scratch, ridge, Gaussian process, LoRA, Reptile, MAML, and a loop-consistency penalty. Same splits, seeds and head.", GOLD, body_size=15)
card(s, 8.84, 3.0, 3.9, 3.75, "Evaluation metrics", [[("Pair Spearman \u03c1 ", {"bold": True}), "(main): rank correlation of predicted vs true differences over test pairs"], [("MAE and RMSE ", {"bold": True}), "(kcal/mol), per-complex \u03c1, 5-fold out-of-fold \u03c1"], [("Mean \u00b1 SD over seeds, ", {"bold": True}), "paired Wilcoxon tests"]], CORAL, body_size=14)

# ---------------------------------------------------------------- 8 result 1
s = slide("Pretraining helps with very few labels", "Results on SKEMPI", notes="Pair Spearman on held-out complexes, three seeds. With 3 labels per complex the pretrained encoder beats the LSTM and GRU by about 0.10. With all labels the margin shrinks to 0.02, and the seed spread is large, so only the k=3 margin is one we would defend.")
cd = CategoryChartData(); cd.categories = ["3 labels / complex", "8 labels / complex", "All labels"]
cd.add_series("ESM-2 35M (fine-tuned)", (0.226, 0.388, 0.368)); cd.add_series("LSTM", (0.085, 0.362, 0.344)); cd.add_series("GRU", (0.123, 0.364, 0.323))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.6), Inches(8.2), Inches(5.3), cd); ch = gf.chart
style_chart(ch); color_series(ch, [TEAL, "9AA8B5", "C6CFD8"])
ch.plots[0].gap_width = 60; ch.plots[0].overlap = -5
ch.plots[0].has_data_labels = True; dl = ch.plots[0].data_labels; dl.number_format = '0.00'; dl.number_format_is_linked = False
dl.font.size = Pt(13); dl.position = XL_LABEL_POSITION.OUTSIDE_END
ch.value_axis.maximum_scale = 0.5; ch.value_axis.minimum_scale = 0; grid(ch.value_axis); ch.value_axis.tick_labels.font.size = Pt(13)
ch.value_axis.has_title = True; ch.value_axis.axis_title.text_frame.text = "pair Spearman ρ"
ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
stat(s, 9.3, 1.9, 3.4, "+0.10", "ESM-2 edge over the better scratch model at 3 labels", color=TEAL)
stat(s, 9.3, 4.1, 3.4, "+0.02", "edge once all labels are used: pretraining buys label efficiency, not a higher ceiling", color=CORAL)

# ---------------------------------------------------------------- 9 learning curve
s = slide("A GP on frozen features is hard to beat", "Results on SKEMPI", notes="Learning curve on SKEMPI with frozen ESM-2 features. GP is ahead of ridge at every size and reaches 0.46 with all labels, as good as or better than fine-tuning (0.37).")
labels = ["25", "50", "100", "183", "400", "800", "1,600", "3,118"]
cd = CategoryChartData(); cd.categories = labels
cd.add_series("Gaussian process", (0.12, 0.17, 0.25, 0.27, 0.37, 0.41, 0.43, 0.46))
cd.add_series("Ridge", (0.07, 0.09, 0.20, 0.17, 0.27, 0.32, 0.35, 0.38))
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.6), Inches(8.4), Inches(5.3), cd); ch = gf.chart
style_chart(ch)
for ser, c in zip(ch.plots[0].series, [TEAL, CORAL]):
    ser.format.line.color.rgb = rgb(c); ser.format.line.width = Pt(3.5); ser.smooth = False
    ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = rgb(c); ser.marker.format.line.color.rgb = rgb(c); ser.marker.size = 9
ch.value_axis.maximum_scale = 0.6; ch.value_axis.minimum_scale = 0; grid(ch.value_axis)
ch.value_axis.has_title = True; ch.value_axis.axis_title.text_frame.text = "pair Spearman ρ"; ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.category_axis.has_title = True; ch.category_axis.axis_title.text_frame.text = "number of training labels"; ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
stat(s, 9.4, 1.9, 3.4, "0.46", "GP with all labels, versus 0.37 for fine-tuned ESM-2", color=TEAL)
stat(s, 9.4, 4.1, 3.4, "0.1 → 0.46", "ρ grows steadily as labels go from 25 to 3,118", color=CORAL, big_size=40)

# ---------------------------------------------------------------- 10 nothing else
s = slide("Meta-learning and LoRA add little", "Results on SKEMPI", notes="Per-complex Spearman for the meta-learning arms. MAML minus fine-tuned is +0.01, p=0.69, so no reliable win. LoRA is unstable. The consistency penalty satisfies the constraint but costs 0.107 accuracy. The VAE does not beat raw features.")
cd = CategoryChartData(); cd.categories = ["Fine-tuned", "Fine-tuned + adapt", "Reptile", "Reptile + adapt", "MAML", "MAML + adapt"]
cd.add_series("k = 3 labels", (0.08, 0.19, 0.19, 0.18, 0.19, 0.22)); cd.add_series("k = 8 labels", (0.21, 0.24, 0.23, 0.23, 0.19, 0.22))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.6), Inches(7.7), Inches(5.3), cd); ch = gf.chart
style_chart(ch, size=13); color_series(ch, [TEAL, GOLD]); ch.plots[0].gap_width = 70
ch.plots[0].has_data_labels = True; dl = ch.plots[0].data_labels; dl.number_format = '0.00'; dl.number_format_is_linked = False; dl.font.size = Pt(12); dl.position = XL_LABEL_POSITION.OUTSIDE_END
ch.value_axis.maximum_scale = 0.3; ch.value_axis.minimum_scale = 0; grid(ch.value_axis)
ch.category_axis.tick_labels.font.size = Pt(12)
rows = [("MAML vs fine-tuned", "+0.01, p = 0.69"), ("MAML vs Reptile", "+0.02, p = 0.56"), ("Consistency penalty", "−0.107, p = 0.039"), ("LoRA (183 labels)", "0.27, spread −0.22 to +0.59")]
for i, (a, b) in enumerate(rows):
    y = 1.85 + i * 1.2
    box(s, 8.65, y, 4.1, 1.05, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, 8.9, y + 0.12, 3.7, 0.4, a, size=15, bold=True, color=NAVY)
    text(s, 8.9, y + 0.55, 3.7, 0.4, b, size=15, color=CORAL if "−" in b else INK)

# ---------------------------------------------------------------- 11 control
s = slide("The same tools stall on SARS-CoV-2", "Application", notes="Every method gets about 0.1 on hBD-2. The size-matched control is the key: SKEMPI cut to the same 183 labels gives 0.27, about three times higher. So the problem is not that 281 peptides is too few.")
cd = CategoryChartData(); cd.categories = ["Ridge", "Gaussian process", "LoRA"]
cd.add_series("hBD-2 (183 labels)", (0.10, 0.09, 0.08)); cd.add_series("SKEMPI (same 183 labels)", (0.17, 0.27, 0.27)); cd.add_series("SKEMPI (all labels)", (0.38, 0.46, 0.30))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.6), Inches(8.2), Inches(5.3), cd); ch = gf.chart
style_chart(ch); color_series(ch, [CORAL, TEAL, "9AA8B5"]); ch.plots[0].gap_width = 60
ch.plots[0].has_data_labels = True; dl = ch.plots[0].data_labels; dl.number_format = '0.00'; dl.number_format_is_linked = False; dl.font.size = Pt(13); dl.position = XL_LABEL_POSITION.OUTSIDE_END
ch.value_axis.maximum_scale = 0.55; ch.value_axis.minimum_scale = 0; grid(ch.value_axis)
stat(s, 9.3, 1.9, 3.5, "≈ 0.1", "every method on hBD-2, no better than predicting the mean (MAE 9.8 vs 9.9 kcal/mol)", color=CORAL, big_size=48)
stat(s, 9.3, 4.2, 3.5, "0.27", "SKEMPI with the same 183 labels: size is not the main problem", color=TEAL, big_size=48)

# ---------------------------------------------------------------- 12 noise ceiling
s = slide("The labels cap how well any model can do", "Application", notes="The same peptide simulated again can differ by 8 to 11 kcal/mol, while peptides differ from each other by only 12. That caps the correlation a perfect model could reach at 0.44 to 0.71 for one run, and more replicates raise it. Noise grows with binding strength (rho 0.84).")
def ceil(sw, R, sb=12.01):
    t2 = sb ** 2 - sw ** 2; return math.sqrt(t2 / (t2 + sw ** 2 / R))
cd = CategoryChartData(); cd.categories = [str(r) for r in range(1, 11)]
for sw, nm in ((6.32, "σw = 6.3 (low noise)"), (8.45, "σw = 8.5"), (10.79, "σw = 10.8 (high noise)")):
    cd.add_series(nm, [round(ceil(sw, r), 3) for r in range(1, 11)])
cd.add_series("What our models reach", [0.10] * 10)
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(0.6), Inches(1.6), Inches(8.2), Inches(5.3), cd); ch = gf.chart
style_chart(ch, size=13)
for ser, c in zip(ch.plots[0].series, [TEAL, NAVY, GOLD, CORAL]):
    ser.format.line.color.rgb = rgb(c); ser.format.line.width = Pt(3.5); ser.smooth = False
ch.plots[0].series[3].format.line.dash_style = 4
ch.value_axis.maximum_scale = 1.0; ch.value_axis.minimum_scale = 0; grid(ch.value_axis)
ch.value_axis.has_title = True; ch.value_axis.axis_title.text_frame.text = "ceiling on ρ"; ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.category_axis.has_title = True; ch.category_axis.axis_title.text_frame.text = "replicate runs averaged"; ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
stat(s, 9.3, 1.9, 3.5, "0.44–0.71", "attainable ρ with one run per peptide", color=CORAL, big_size=44)
stat(s, 9.3, 4.2, 3.5, "0.65–0.94", "with three replicate runs, so replication matters more than a bigger model", color=TEAL, big_size=44)

# ---------------------------------------------------------------- 13 noise-aware
s = slide("Noise-aware modelling helps only slightly", "Application", notes="Modelling noise that grows with binding strength is the only variant that consistently lifts the GP, from -0.02 to 0.12 at 650M (p=0.027). Huber loss, in-run SD weights and physics scores do nothing, partly because 265 of 281 peptides have a single run.")
names = ["Ridge", "Huber loss", "Weighted ridge, in-run SD", "Weighted ridge, |y|", "GP, constant noise", "GP, in-run SD", "GP, noise by |y|", "Physics scores only", "Physics + ESM-2 (delta GP)"]
cd = CategoryChartData(); cd.categories = names[::-1]
cd.add_series("ESM-2 35M", (0.10, 0.07, 0.09, 0.13, 0.09, 0.10, 0.13, 0.01, 0.11)[::-1]); cd.add_series("ESM-2 650M", (0.13, 0.05, 0.12, 0.13, -0.02, 0.01, 0.12, 0.01, 0.09)[::-1])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.6), Inches(8.4), Inches(5.3), cd); ch = gf.chart
style_chart(ch, size=13); color_series(ch, [TEAL, "9AA8B5"]); ch.plots[0].gap_width = 45
ch.value_axis.maximum_scale = 0.2; ch.value_axis.minimum_scale = -0.05; grid(ch.value_axis); ch.value_axis.tick_labels.number_format = '0.00'; ch.value_axis.tick_labels.number_format_is_linked = False
ch.category_axis.tick_labels.font.size = Pt(12)
from pptx.enum.chart import XL_TICK_LABEL_POSITION
ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
stat(s, 9.4, 1.9, 3.4, "+0.14", "GP at 650M gains from −0.02 to +0.12 with noise by |y| (p = 0.027)", color=TEAL, big_size=48)
text(s, 9.4, 4.0, 3.4, 2.6, ["Active learning: no rule beats random by 180 labels", "Multi-fidelity: physics scores correlate |ρ| ≤ 0.09, so they add nothing"], size=15, color=INK, space=10)

# ---------------------------------------------------------------- 14 discussion
s = slide("What it means, and its limits", "Discussion", notes="Pretraining buys label efficiency. For noisy simulation labels, estimate reliability from replicates before comparing models. Limitations: three seeds on SKEMPI, 19 replicated peptides for the noise model, sequence-only models, a single-parent scan.")
card(s, 0.6, 1.8, 3.9, 3.9, "Key insights", "Pretraining helps when labels are scarce. Frozen features with a GP are competitive. On noisy labels, the data is the limit, not the model.", TEAL, body_size=16)
card(s, 4.72, 1.8, 3.9, 3.9, "Limitations", "Three SKEMPI seeds and large spread. Noise model rests on 19 replicated peptides. Sequence-only models. Noise ceiling (0.44–0.71) is above the 0.1 we reach, so noise is not the only limit.", CORAL, body_size=15)
card(s, 8.84, 1.8, 3.9, 3.9, "Practical meaning", "Check label reliability from replicates before model search. Re-simulate the strongest binders, where the noise is largest, instead of scaling up the model.", GOLD, body_size=15)

# ---------------------------------------------------------------- 15 conclusion
s = slide("Conclusion and next steps", None, dark=True, notes="Close with the three takeaways and the repository link. Invite questions.")
text(s, 0.6, 0.3, 8, 0.3, "CONCLUSION", size=12, bold=True, color=GOLD)
pts = [("1", "Pretraining pays off when labels are scarce", "+0.10 ρ at 3 labels per complex, only +0.02 with all labels."),
       ("2", "Simple frozen-feature methods are enough", "A GP reaches ρ = 0.46 on SKEMPI; meta-learning and LoRA add nothing reliable."),
       ("3", "On noisy labels, measure reliability first", "Run-to-run noise of 8–11 kcal/mol caps ρ at 0.44–0.71. Replicate the strongest binders.")]
for i, (n, h, b) in enumerate(pts):
    y = 1.7 + i * 1.35
    c = box(s, 0.6, y + 0.1, 0.75, 0.75, fill=TEAL, shape=MSO_SHAPE.OVAL)
    text(s, 0.6, y + 0.1, 0.75, 0.75, n, size=22, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.65, y, 7.2, 0.45, h, size=21, bold=True, font=HEAD, color=WHITE)
    text(s, 1.65, y + 0.5, 7.2, 0.7, b, size=15, color="BFD0E0")
box(s, 9.3, 1.7, 3.45, 3.9, fill="12335A", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 9.55, 1.9, 3.0, 0.4, "Next steps", size=19, bold=True, color=GOLD, font=HEAD)
text(s, 9.55, 2.45, 3.0, 3.1, ["Replicate top hBD-2 binders", "Use MM-GBSA energy terms as a cheap signal", "Structure-aware encoders"], size=15, color=WHITE, space=10)
text(s, 0.6, 5.95, 8, 0.5, "Thank you. Questions?", size=30, bold=True, font=HEAD, color=WHITE)
tb = text(s, 0.6, 6.5, 9, 0.35, "Code and paper: github.com/Hailemicael/sdl-binding-energy", size=14, color="BFE3E0")
tb.click_action.hyperlink.address = "https://github.com/Hailemicael/sdl-binding-energy"

prs.save(OUT); print("saved", OUT, state["n"], "slides")
