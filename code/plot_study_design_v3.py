#!/usr/bin/env python3
"""Figure 1: Study design schematic (5-stage pipeline including v3 holdout).

PATCH v3:
- Stage 2 split into 2a (v2 prompt-development cohort) and 2b (v3 held-out test set).
- Stage 3 explicitly notes that v5 prompt was frozen after iteration on v2.
- Stage 4 indicates that all reported primary analyses are on v3 holdout.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

COLOR_S1 = '#fce5cd'
COLOR_S2 = '#cfe2f3'
COLOR_S2B = '#a9d5ec'
COLOR_S3 = '#d9ead3'
COLOR_S4 = '#fff2cc'

TITLE_FONT_PAD = 0.55
DETAIL_LINE_PAD = 0.32
BOTTOM_PAD = 0.35

# FancyBboxPatch visual offset due to pad + rounding
BOX_EDGE_OFFSET = 0.05

def box_height(n_details):
    return TITLE_FONT_PAD + 0.45 + n_details * DETAIL_LINE_PAD + BOTTOM_PAD

H1 = box_height(2)
H2 = box_height(3)
H3 = box_height(3)
H4 = box_height(3)
ARROW_GAP = 0.6
TOP_MARGIN = 0.4
BOTTOM_MARGIN = 0.4

total_h = (TOP_MARGIN + H1 + ARROW_GAP + H2 + ARROW_GAP + H3 + ARROW_GAP + H4
           + BOTTOM_MARGIN)

YLIM_MAX = total_h
fig_h_inches = total_h
fig_w_inches = 14
fig, ax = plt.subplots(figsize=(fig_w_inches, fig_h_inches))
ax.set_xlim(0, 14)
ax.set_ylim(0, YLIM_MAX)
ax.axis('off')


def draw_stage(x_center, y_center, width, height, stage_label, title, details, color,
               title_fontsize=12, detail_fontsize=9, stage_label_fontsize=10):
    rect = FancyBboxPatch((x_center - width/2, y_center - height/2),
                          width, height,
                          boxstyle="round,pad=0.05,rounding_size=0.2",
                          facecolor=color, edgecolor='black', linewidth=1.4)
    ax.add_patch(rect)
    top_y = y_center + height/2
    ax.text(x_center - width/2 + 0.25, top_y - 0.25, stage_label,
            fontsize=stage_label_fontsize, fontweight='bold', color='#555',
            va='top', ha='left')
    title_y = top_y - 0.55
    ax.text(x_center, title_y, title, ha='center', va='top',
            fontsize=title_fontsize, fontweight='bold')
    detail_start_y = title_y - 0.50
    for i, line in enumerate(details):
        ax.text(x_center, detail_start_y - i * DETAIL_LINE_PAD,
                line, ha='center', va='top',
                fontsize=detail_fontsize, color='#333')


def big_arrow(x1, y1, x2, y2):
    """Draw arrow accounting for FancyBboxPatch visual edge offset.
    The arrow is rendered between (x1, y1) and (x2, y2); arrowstyle '-|>'
    draws the arrowhead at (x2, y2).
    """
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle='-|>', mutation_scale=22,
                          color='#333', linewidth=2.0)
    ax.add_patch(arr)


# Y centers
Y1 = YLIM_MAX - TOP_MARGIN - H1/2
Y2 = Y1 - H1/2 - ARROW_GAP - H2/2
Y3 = Y2 - H2/2 - ARROW_GAP - H3/2
Y4 = Y3 - H3/2 - ARROW_GAP - H4/2

# Box edges (accounting for visual pad)
S1_BOTTOM = Y1 - H1/2 - BOX_EDGE_OFFSET
S2_TOP = Y2 + H2/2 + BOX_EDGE_OFFSET
S2_BOTTOM = Y2 - H2/2 - BOX_EDGE_OFFSET
S2_LEFT_RIGHT_EDGE = 3.8 + 6.0/2 + BOX_EDGE_OFFSET   # right edge of 2a
S2_RIGHT_LEFT_EDGE = 10.2 - 6.0/2 - BOX_EDGE_OFFSET  # left edge of 2b
S3_TOP = Y3 + H3/2 + BOX_EDGE_OFFSET
S3_BOTTOM = Y3 - H3/2 - BOX_EDGE_OFFSET
S4_TOP = Y4 + H4/2 + BOX_EDGE_OFFSET

# Stage 1
draw_stage(7.0, Y1, 12, H1, 'Stage 1', 'Expression Bank Curation',
      ['Senior author (board-certified ENT, 20+ years tertiary practice)',
       'Approx. 250 Korean / English / abbreviation phrasings across 14 codebook slots'],
      COLOR_S1)

# Stage 1 -> Stage 2a (arrow ends at top edge of 2a)
big_arrow(5.0, S1_BOTTOM, 3.8, S2_TOP)
# Stage 1 -> Stage 2b
big_arrow(9.0, S1_BOTTOM, 10.2, S2_TOP)

# Stage 2a
draw_stage(3.8, Y2, 6.0, H2, 'Stage 2a',
      'Synthetic v2: prompt-development cohort',
      ['Deterministic Python (seed = 20260423)',
       'n=200; Low CMB 68 / Med 60 / High 72',
       'Used for v1-v5 prompt iteration'],
      COLOR_S2, title_fontsize=11, detail_fontsize=8.5)

# Stage 2b
draw_stage(10.2, Y2, 6.0, H2, 'Stage 2b',
      'Synthetic v3: held-out test set',
      ['SAME deterministic generator (seed = 20260424)',
       'n=200; Low CMB 68 / Med 61 / High 71',
       'Generated AFTER v5 prompt was frozen'],
      COLOR_S2B, title_fontsize=11, detail_fontsize=8.5)

# 2a -> 2b temporal arrow (edge to edge)
big_arrow(S2_LEFT_RIGHT_EDGE, Y2, S2_RIGHT_LEFT_EDGE, Y2)

# 2a/2b -> Stage 3 (arrow ends at top of S3)
big_arrow(3.8, S2_BOTTOM, 5.5, S3_TOP)
big_arrow(10.2, S2_BOTTOM, 8.5, S3_TOP)

# Stage 3
draw_stage(7.0, Y3, 12, H3, 'Stage 3',
      'Cross-Model Inference (frozen v5 prompt)',
      ['Prompt iteration: v1-v5 on Stage 2a (n=200) only',
       'Primary evaluation: frozen v5 prompt on Stage 2b (n=200)',
       '6 configurations x 200 holdout cases = 1,200 inferences; MacBook Pro M5 Max + MLX'],
      COLOR_S3)

# Stage 3 -> Stage 4
big_arrow(7.0, S3_BOTTOM, 7.0, S4_TOP)

# Stage 4
draw_stage(7.0, Y4, 12, H4, 'Stage 4', 'Evaluation on v3 Held-Out Set',
      ['Per-slot accuracy / F1, syndromic accuracy, CMB-stratified analysis',
       'Bootstrap 95% CIs (1,000 resamples) on all headline metrics',
       'Paired bootstrap for cross-configuration differences + 2 prompt ablations'],
      COLOR_S4)

out_dir = Path('figures')
out_dir.mkdir(exist_ok=True)
for ext in ['png', 'pdf']:
    out_path = out_dir / f'figure1_study_design_v3.{ext}'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.close()
