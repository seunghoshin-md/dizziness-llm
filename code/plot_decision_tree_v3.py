#!/usr/bin/env python3
"""Figure 2: Pattern-first decision tree for syndrome_category assignment.

PATCH v3:
- All arrows originate from their parent box CENTER bottom (single anchor
  per parent), eliminating fan-out misalignment.
- Edge labels placed EXACTLY at the geometric midpoint of each arrow,
  with a small white bbox so the label sits unambiguously on its own
  arrow path. This eliminates the label-to-arrow association ambiguity
  observed in prior versions.
- Arrow endpoints corrected with BOX_EDGE_OFFSET to land precisely on
  target box top edges.
- No in-figure footer (TiTrATE attribution lives in the manuscript body).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

GRAY = "#e8e8e8"
TEAL = "#7fcdcd"
CORAL = "#f4a582"
PURPLE = "#c2a5cf"
RED_BOX = "#ffcccc"

BOX_EDGE_OFFSET = 0.05

fig, ax = plt.subplots(figsize=(13, 9))
ax.set_xlim(0, 13)
ax.set_ylim(0, 9)
ax.axis("off")


def draw_node(x, y, w, h, label_top, label_bottom="", color=GRAY):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.05,rounding_size=0.15",
                          facecolor=color, edgecolor="black", linewidth=1.2)
    ax.add_patch(rect)
    if label_bottom:
        ax.text(x, y + 0.16, label_top, ha="center", va="center",
                fontsize=11, fontweight="bold")
        ax.text(x, y - 0.20, label_bottom, ha="center", va="center",
                fontsize=9, style="italic", color="#444")
    else:
        ax.text(x, y, label_top, ha="center", va="center",
                fontsize=11, fontweight="bold")


def labeled_arrow(x1, y1, x2, y2, label):
    """Draw arrow and place label at EXACT midpoint with white bbox.
    The label visually sits ON the arrow line, so there is no ambiguity
    about which arrow a label belongs to.
    """
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle="->", mutation_scale=15,
                          color="#555", linewidth=1.2)
    ax.add_patch(arr)

    mx = (x1 + x2) / 2.0
    my = (y1 + y2) / 2.0
    ax.text(mx, my, label, ha="center", va="center",
            fontsize=9, color="#222", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white",
                      edgecolor="#999", linewidth=0.5),
            zorder=5)


# Tier 1: Step 1
S1_X, S1_Y, S1_W, S1_H = 6.5, 8.0, 3.2, 0.9
S1_BOTTOM = S1_Y - S1_H/2 - BOX_EDGE_OFFSET
draw_node(S1_X, S1_Y, S1_W, S1_H, "Step 1", "Examine PATTERN")

# Tier 2
TIER2_Y = 6.0
TIER2_H = 0.9
TIER2_TOP = TIER2_Y + TIER2_H/2 + BOX_EDGE_OFFSET
TIER2_BOTTOM = TIER2_Y - TIER2_H/2 - BOX_EDGE_OFFSET

CVS_X = 1.5
S2_X = 4.5
S3_X = 8.5
S4_X = 11.5

draw_node(CVS_X, TIER2_Y, 2.4, TIER2_H, "CVS", "PPPD-like", color=TEAL)
draw_node(S2_X, TIER2_Y, 2.4, TIER2_H, "Step 2 \u2014 AVS", "Branch on trigger")
draw_node(S3_X, TIER2_Y, 2.4, TIER2_H, "Step 3 \u2014 EVS", "Branch on trigger")
draw_node(S4_X, TIER2_Y, 1.8, TIER2_H, "Step 4", "Fallback")

labeled_arrow(S1_X, S1_BOTTOM, CVS_X, TIER2_TOP, "chronic")
labeled_arrow(S1_X, S1_BOTTOM, S2_X, TIER2_TOP, "persistent")
labeled_arrow(S1_X, S1_BOTTOM, S3_X, TIER2_TOP, "episodic")
labeled_arrow(S1_X, S1_BOTTOM, S4_X, TIER2_TOP, "not_mentioned")

# Tier 3
TIER3_Y = 4.0
TIER3_H = 0.9
TIER3_TOP = TIER3_Y + TIER3_H/2 + BOX_EDGE_OFFSET

TAVS_X = 3.2
SAVS_X = 5.8
TEVS_X = 8.5
SEVS_X = 11.5

draw_node(TAVS_X, TIER3_Y, 2.3, TIER3_H, "t-AVS", "Trauma-induced", color=CORAL)
draw_node(SAVS_X, TIER3_Y, 2.3, TIER3_H, "s-AVS", "Neuritis or stroke", color=CORAL)
draw_node(TEVS_X, TIER3_Y, 2.4, TIER3_H, "t-EVS", "BPPV pattern", color=PURPLE)
draw_node(SEVS_X, TIER3_Y, 2.4, TIER3_H, "s-EVS", "M\u00e9ni\u00e8re or VM", color=PURPLE)

labeled_arrow(S2_X, TIER2_BOTTOM, TAVS_X, TIER3_TOP, "trauma/drug")
labeled_arrow(S2_X, TIER2_BOTTOM, SAVS_X, TIER3_TOP, "otherwise")
labeled_arrow(S3_X, TIER2_BOTTOM, TEVS_X, TIER3_TOP, "positional + seconds")
labeled_arrow(S3_X, TIER2_BOTTOM, SEVS_X, TIER3_TOP, "otherwise")

# Anti-patterns
AP_Y = 1.8
AP_H = 1.5
AP_W = 5.8

ax.text(0.4, 2.9, "Anti-patterns (must not violate)",
        fontsize=11, fontweight="bold", color="#a00000", ha="left")

ap_a = FancyBboxPatch((0.4, AP_Y - AP_H/2), AP_W, AP_H,
                      boxstyle="round,pad=0.08,rounding_size=0.15",
                      facecolor=RED_BOX, edgecolor="#a00000", linewidth=1.5)
ax.add_patch(ap_a)
ax.text(0.6, AP_Y + 0.45, "Anti-pattern A",
        fontsize=10, fontweight="bold", color="#a00000")
ax.text(0.6, AP_Y + 0.10, "Acute onset + continuous for 3 days",
        fontsize=9, color="#333")
ax.text(0.6, AP_Y - 0.25, "\u2192 s-AVS, never CVS",
        fontsize=9, color="#333", fontweight="bold")

ap_b = FancyBboxPatch((6.8, AP_Y - AP_H/2), AP_W, AP_H,
                      boxstyle="round,pad=0.08,rounding_size=0.15",
                      facecolor=RED_BOX, edgecolor="#a00000", linewidth=1.5)
ax.add_patch(ap_b)
ax.text(7.0, AP_Y + 0.45, "Anti-pattern B",
        fontsize=10, fontweight="bold", color="#a00000")
ax.text(7.0, AP_Y + 0.10, "Longstanding + positional seconds",
        fontsize=9, color="#333")
ax.text(7.0, AP_Y - 0.25, "\u2192 t-EVS, never s-EVS or CVS",
        fontsize=9, color="#333", fontweight="bold")

out_dir = Path("figures")
out_dir.mkdir(exist_ok=True)
for ext in ["png", "pdf"]:
    out_path = out_dir / f"figure2_decision_tree.{ext}"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_path}")
plt.close()
