"""Draws the report figures (vector PDF + PNG) into figures/.
   python3 scripts/make_figures.py      (needs matplotlib; writes figures/)"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

BLUE, GREEN, ORANGE, GREY, PURPLE = "#dbe8f6", "#dff0d8", "#fde7cf", "#eeeeee", "#e8def5"
EDGE = "#333333"


def box(ax, x, y, w, h, text, fc, bold=False, fs=9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=EDGE, lw=0.9))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal",
            linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, label=None, lx=0, ly=0, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10,
                                 lw=0.9, color=EDGE, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="center",
                fontsize=7.5, style="italic", color="#444444")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- 1. pipeline
fig, ax = plt.subplots(figsize=(7.2, 2.6))
ax.set_xlim(0, 18); ax.set_ylim(0, 6.4); ax.axis("off")
y, h, fs = 4.6, 2.3, 7.2
top = [(1.7, 3.0, "GSMArena\nspecification\npages\n(released 2026)", GREY),
       (5.2, 3.0, "English JSON\ntables\n(290 tables;\n201/44/45 split)", BLUE),
       (8.75, 3.2, "Prompt\nconstruction\n(granularity,\nmasking,\nreasoning)", ORANGE),
       (12.2, 3.0, "Open LLM\nQwen3.5-9B or\nGemma 4 12B\n(llama.cpp, 4-bit)", PURPLE),
       (15.95, 3.7, "Post-processing\n(JSON parsing,\nplaceholder\nrestoration,\nsection merging)", ORANGE)]
for x, w, t, c in top:
    box(ax, x, y, w, h, t, c, fs=fs)
for (x1, w1, *_), (x2, w2, *_) in zip(top, top[1:]):
    arrow(ax, x1 + w1 / 2, y, x2 - w2 / 2, y)
yb = 1.3
box(ax, 15.9, yb, 3.4, 1.7, "Translated table\n(Telugu / Hindi)", GREEN, bold=True, fs=fs)
arrow(ax, 15.9, y - h / 2, 15.9, yb + 0.85)
box(ax, 9.0, yb, 9.6, 1.7, "Reference-free evaluation\nstructure, content preservation, translation coverage,\nround-trip chrF++, cost, bootstrap significance tests", GREY, fs=fs)
arrow(ax, 14.2, yb, 13.8, yb)
save(fig, "pipeline")

# ---------------------------------------------------------------- 2. ablation tree
fig, ax = plt.subplots(figsize=(7.2, 3.3))
ax.set_xlim(-2.1, 14.4); ax.set_ylim(0.1, 6.3); ax.axis("off")
for yy, lab in [(4.6, "Granularity"), (3.3, "Masking"), (2.1, "Reasoning"), (0.85, "Setting")]:
    ax.text(-2.0, yy, lab, fontsize=8, weight="bold", color="#555555", va="center")
box(ax, 7.2, 5.75, 4.4, 0.7, "English source table", BLUE, bold=True, fs=8.5)
box(ax, 4.2, 4.6, 3.0, 0.8, "Whole table\n(one request)", ORANGE, fs=8)
box(ax, 11.4, 4.6, 4.2, 0.8, "Section by section\n(one request per section)", ORANGE, fs=7.5)
arrow(ax, 6.3, 5.4, 4.8, 5.0); arrow(ax, 8.1, 5.4, 10.9, 5.0)
m = {"wn": (2.3, "No masking"), "wm": (6.1, "Placeholder\nmasking"),
     "sn": (9.9, "No masking"), "sm": (12.9, "Placeholder\nmasking")}
for k, (x, t) in m.items():
    box(ax, x, 3.3, 2.4, 0.8, t, GREY, fs=8)
arrow(ax, 3.6, 4.2, 2.6, 3.7); arrow(ax, 4.8, 4.2, 5.8, 3.7)
arrow(ax, 10.9, 4.2, 10.1, 3.7); arrow(ax, 11.9, 4.2, 12.7, 3.7)
leaves = [(1.2, 2.3, "off", "S1", "Base"), (3.2, 2.3, "on", "S5", "Think"),
          (5.2, 6.1, "off", "S3", "Mask"), (7.2, 6.1, "on", "S6", "Mask + Think"),
          (9.9, 9.9, "off", "S2", "Section"), (12.9, 12.9, "off", "S4", "Section + Mask")]
for x, px, r, sid, name in leaves:
    box(ax, x, 2.1, 1.7, 0.6, r.capitalize(), PURPLE, fs=8)
    arrow(ax, px + (x - px) * 0.3, 2.9, x, 2.4)
    box(ax, x, 0.85, 1.7, 0.9, f"{sid}\n" + name.replace(" + ", " +\n"), GREEN, bold=True, fs=6.8)
    arrow(ax, x, 1.8, x, 1.3)
save(fig, "ablation")

# ---------------------------------------------------------------- 3. untranslated values
import csv, random
from collections import defaultdict
per = defaultdict(list)
with open(Path(__file__).resolve().parent.parent / "results" / "per_table_test.csv", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        if r["untranslated"]:
            per[(r["model"], r["lang"], r["setting"])].append(100 * float(r["untranslated"]))

def ci(xs, b=1000, seed=0):
    rng = random.Random(seed)
    ms = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(b))
    return sum(xs) / len(xs), ms[int(0.025 * b)], ms[int(0.975 * b) - 1]

SETS = ["S1_base", "S2_section", "S3_mask", "S4_section_mask", "S5_think", "S6_mask_think"]
SLAB = ["S1\nBase", "S2\nSection", "S3\nMask", "S4\nSec.+Mask", "S5\nThink", "S6\nMask+Think"]
MODELS = [("qwen3.5-9b", "Qwen3.5-9B", "#2f6fa7"), ("gemma4-12b", "Gemma 4 12B", "#b8731f")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
bw = 0.38
for ax, (lang, lname) in zip(axes, [("te", "Telugu"), ("hi", "Hindi")]):
    for mi, (mk, mname, col) in enumerate(MODELS):
        for si, s in enumerate(SETS):
            x = si + (mi - 0.5) * (bw + 0.02)
            xs = per.get((mk, lang, s))
            if mk == "gemma4-12b" and s in ("S5_think", "S6_mask_think"):
                ax.text(x, 1.5, "not run", rotation=90, ha="center", va="bottom", fontsize=6, color="#777777")
                continue
            m, lo, hi = ci(xs)
            ax.bar(x, m, bw, color=col, label=mname if si == 0 else None, zorder=2)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="#333333", elinewidth=0.8, capsize=1.5, zorder=3)
    ax.set_title(lname, fontsize=9)
    ax.set_xticks(range(len(SETS)))
    ax.set_xticklabels(SLAB, fontsize=6.5)
    ax.axvline(3.5, color="#bbbbbb", lw=0.6, ls=":", zorder=1)
    ax.tick_params(axis="y", labelsize=7, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5, zorder=0)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.set_ylim(0, 70)
axes[0].set_ylabel("Untranslated values (%)", fontsize=8)
axes[0].legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
fig.tight_layout(w_pad=1.0)
save(fig, "results_untranslated")
for f in OUT.glob("results_placeholder.*"):
    f.unlink()
print("written:", sorted(p.name for p in OUT.iterdir()))
