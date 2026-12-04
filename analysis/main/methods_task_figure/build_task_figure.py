"""Assemble Fig 1 (task displays) from the tiles in this folder.

    python build_task_figure.py

Writes figures/main/fig1_task_displays.pdf, .svg, and .png (600 dpi). Everything is laid
out in inches on one full-figure axes, so spacing can be tuned with the
constants below.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "figures" / "main"
OUT.mkdir(parents=True, exist_ok=True)

# ── sizes (inches) and type (pt) ────────────────────────────────────────────
S      = 1.25    # tile side
GAP_V  = 0.25    # vertical gap between stacked tiles
GAP_H  = 0.20    # gap between the two test columns
ARROW  = 0.55    # horizontal space holding a sequence arrow
MARGIN = 0.50
FRAME  = 1.6     # tile border, pt
F_LABEL = 9

W = MARGIN + S + ARROW + S + ARROW + S + GAP_H + S + MARGIN + 0.75
# Match the decoding figures (decoding_all_ldc.ipynb): those are 12.5 in wide with
# panel letters at 30 pt and figure titles at round(25 * 1.35) = 34 pt (not bold),
# and every figure is placed at DOC_WIDTH_IN = 6.9 in on the page. Scale this
# figure's sizes so they print identically when it is also placed at 6.9 in.
DOC_WIDTH_IN = 6.9
_REF_SCALE   = DOC_WIDTH_IN / 12.5            # decoding figures' print scale
_THIS_SCALE  = DOC_WIDTH_IN / W               # this figure's print scale
F_LETTER = 30 * _REF_SCALE / _THIS_SCALE      # prints at ~16.6 pt
F_TITLE  = 34 * _REF_SCALE / _THIS_SCALE      # prints at ~18.8 pt
X_MEM  = MARGIN
X_DEL  = X_MEM + S + ARROW
X_T1   = X_DEL + S + ARROW
X_T2   = X_T1 + S + GAP_H
TILES_H = 2 * S + GAP_V

# vertical budget per panel
TITLE_H = 0.55   # letter + title row
ABOVE_A = 0.40   # room for "Large changes"
BELOW_A = 0.45   # room for "Small changes"
ABOVE_B = 0.45   # room for "One feature"
BELOW_B = 0.55   # timing labels
PANEL_GAP = 0.30

H = (TITLE_H + ABOVE_A + TILES_H + BELOW_A + PANEL_GAP
     + TITLE_H + ABOVE_B + TILES_H + BELOW_B)

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")


def tile(name, x, y):
    """Place pieces/{name}.png with its lower-left corner at (x, y)."""
    im = np.asarray(Image.open(HERE / f"{name}.png").convert("RGB"))
    ax.imshow(im, extent=(x, x + S, y, y + S), interpolation="lanczos", zorder=1)
    ax.add_patch(Rectangle((x, y), S, S, fill=False, ec="black", lw=FRAME, zorder=2))


def seq_arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=12,
                                 lw=1.5, color="black", zorder=3))


def curved(p0, p1, rad, both=True, z=3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<|-|>" if both else "-|>",
                                 connectionstyle=f"arc3,rad={rad}", mutation_scale=10,
                                 lw=1.3, color="black", zorder=z))


def header(letter, title, y_top):
    """Bold panel letter in the left margin; title aligned with the first tile column."""
    ax.text(0.04, y_top, letter, fontsize=F_LETTER, fontweight="bold",
            va="top", ha="left")
    ax.text(X_MEM, y_top - 0.01, title, fontsize=F_TITLE,
            va="top", ha="left")      # not bold, matching the decoding figures' titles


# ── Panel A: dot clouds ────────────────────────────────────────────────────
yA_top = H - 0.05
header("A", "Dot Cloud Change Detection Task", yA_top)
yA_hi = yA_top - TITLE_H - ABOVE_A - S          # upper tile row (lower edge)
yA_lo = yA_hi - GAP_V - S                       # lower tile row
yA_mid = (yA_lo + yA_hi + S) / 2

tile("clouds_ss1", X_MEM, yA_hi)
tile("clouds_ss2", X_MEM, yA_lo)
tile("delay", X_DEL, yA_mid - S / 2)
seq_arrow(X_MEM + S + 0.08, X_DEL - 0.08, yA_mid)
seq_arrow(X_DEL + S + 0.08, X_T1 - 0.08, yA_mid)
tile("test_cloud_loc_large", X_T1, yA_hi)
tile("test_cloud_extent_large", X_T2, yA_hi)
tile("test_cloud_loc_small", X_T1, yA_lo)
tile("test_cloud_extent_small", X_T2, yA_lo)

cx1, cx2 = X_T1 + S * 0.62, X_T2 + S * 0.38
curved((cx1, yA_hi + S + 0.04), (cx2, yA_hi + S + 0.04), rad=-0.35)
ax.text((cx1 + cx2) / 2, yA_hi + S + 0.30, "Large changes", fontsize=F_LABEL,
        fontweight="bold", ha="center", va="bottom")
curved((cx1, yA_lo - 0.04), (cx2, yA_lo - 0.04), rad=0.35)
ax.text((cx1 + cx2) / 2, yA_lo - 0.30, "Small changes", fontsize=F_LABEL,
        fontweight="bold", ha="center", va="top")

# ── Panel B: split discs ───────────────────────────────────────────────────
yB_top = yA_lo - BELOW_A - PANEL_GAP
header("B", "Split Disc Change Detection Task", yB_top)
yB_hi = yB_top - TITLE_H - ABOVE_B - S
yB_lo = yB_hi - GAP_V - S
yB_mid = (yB_lo + yB_hi + S) / 2

tile("discs_ss1", X_MEM, yB_hi)
tile("discs_ss2", X_MEM, yB_lo)
tile("delay", X_DEL, yB_mid - S / 2)
seq_arrow(X_MEM + S + 0.08, X_DEL - 0.08, yB_mid)
seq_arrow(X_DEL + S + 0.08, X_T1 - 0.08, yB_mid)
tile("test_colour", X_T1, yB_hi)
tile("test_orient", X_T1, yB_lo)
tile("test_size", X_T2, yB_mid - S / 2)

# "Single-feature": the original loop arrow and label from drawing.svg, rendered
# to single_feature_arrow.png and placed at the same position relative to the tile.
# single_feature_arrow.json holds its edges in units of the tile (0 = tile's
# left/top inner edge, 1 = right/bottom), measured on the original figure.
import json
g = json.load(open(HERE / "single_feature_arrow.json"))
arr = np.asarray(Image.open(HERE / "single_feature_arrow.png"))
tx, ttop = X_T1, yB_hi + S
ax.imshow(arr, extent=(tx + g["left"] * S, tx + g["right"] * S,
                       ttop - g["bottom"] * S, ttop - g["top"] * S),
          interpolation="antialiased", zorder=3)

# "Any feature": arc from the top tile to the bottom tile, around the right tile
p0 = (X_T1 + S + 0.05, yB_hi + S * 0.75); p1 = (X_T1 + S + 0.05, yB_lo + S * 0.25)
RAD = -1.9
curved(p0, p1, rad=RAD, z=0.5)   # passes behind the size-change tile
ax_x = p0[0] + 0.5 * abs(RAD) * (p0[1] - p1[1])      # rightmost point of the arc
ax.text(ax_x + 0.08, yB_mid, "Multi-feature", fontsize=F_LABEL, fontweight="bold",
        rotation=-90, ha="left", va="center")

# timing labels under panel B
ly = yB_lo - 0.12
for x, txt in ((X_MEM + S / 2, "Stimulus array\n200 ms"),
               (X_DEL + S / 2, "Delay Period\n800 ms"),
               ((X_T1 + X_T2 + S) / 2, "Single-item test probe\nUntil response")):
    ax.text(x, ly, txt, fontsize=F_LABEL, fontweight="bold", ha="center", va="top",
            linespacing=1.25)

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"fig1_task_displays.{ext}", dpi=600, facecolor="white")
print("wrote figures/main/fig1_task_displays.{pdf,svg,png}", f"({W:.2f} x {H:.2f} in)",
      f"letters {F_LETTER:.1f} pt, titles {F_TITLE:.1f} pt in-figure")
