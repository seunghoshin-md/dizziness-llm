#!/usr/bin/env python3
"""Figure 2: Pattern-first decision tree for syndrome_category assignment.

PATCH v2:
- Figure renumbered from Figure 1 -> Figure 2 (so that study-design overview
  precedes the decision-tree detail in body callouts).
- Removed embedded title text. The "Figure 2. Pattern-first decision tree..."
  caption is now provided exclusively in the manuscript body, per standard
  journal practice.
- Output filename changed: figure1_decision_tree.* -> figure2_decision_tree.*
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

# Colors
GRAY = '#e8e8e8'
TEAL = '#7fcdcd'     # CVS
CORAL = '#f4a582'    # AVS
PURPLE = '#c2a5cf'   # EVS
RED_BOX = '#ffcccc'  # Anti-pattern

fig, ax = plt.subplots(figsize=(13, 8.5))
ax.set_xlim(0, 13)
ax.set_ylim(0, 8.5)
ax.axis('off')

def box(x, y, w, h, label_top, label_bottom='', color=GRAY, edge='black', bold=True):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.05,rounding_size=0.15",
                          facecolor=color, edgecolor=edge, linewidth=1.2)
    ax.add_patch(rect)
    if label_bottom:
        ax.text(x, y + 0.15, label_top, ha='center', va='center',
                fontsize=11, fontweight='bold' if bold else 'normal')
        ax.text(x, y - 0.20, label_bottom, ha='center', va='center',
                fontsize=9, style='italic', color='#444')
    else:
        ax.text(x, y, label_top, ha='center', va='center',
                fontsize=11, fontweight='bold' if bold else 'normal')

def arrow(x1, y1, x2, y2, label='', label_offset=(0, 0)):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle='->', mutation_scale=15,
                          color='#555', linewidth=1.2)
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1]
        ax.text(mx, my, label, ha='center', va='center', fontsize=9,
                color='#222',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                          edgecolor='none', alpha=0.85))

# NOTE: in-figure title removed. Caption appears only in manuscript body.

# Step 1
box(6.5, 7.6, 3.2, 0.8, 'Step 1', 'Examine PATTERN', color=GRAY)

# Branch labels
arrow(5.3, 7.2, 1.5, 6.4, 'chronic',           label_offset=(0, 0.15))
arrow(6.0, 7.2, 4.5, 6.4, 'persistent',        label_offset=(0, 0.15))
arrow(7.0, 7.2, 8.5, 6.4, 'episodic',          label_offset=(0, 0.15))
arrow(7.7, 7.2, 11.5, 6.4,'not_mentioned',     label_offset=(0, 0.15))

# Step 2/3/4 boxes and CVS
box(1.5, 6.0, 2.5, 0.8, 'CVS', 'PPPD-like', color=TEAL)
box(4.5, 6.0, 2.5, 0.8, 'Step 2 \u2014 AVS', 'Branch on trigger', color=GRAY)
box(8.5, 6.0, 2.5, 0.8, 'Step 3 \u2014 EVS', 'Branch on trigger', color=GRAY)
box(11.5, 6.0, 1.8, 0.8, 'Step 4', 'Fallback', color=GRAY)

# Step 2 outputs
arrow(3.8, 5.6, 2.7, 4.8, 'trauma/drug', label_offset=(0, 0.18))
arrow(5.2, 5.6, 6.3, 4.8, 'otherwise',   label_offset=(0, 0.18))
box(2.7, 4.4, 2.4, 0.8, 't-AVS', 'Trauma-induced', color=CORAL)
box(6.3, 4.4, 2.4, 0.8, 's-AVS', 'Neuritis or stroke', color=CORAL)

# Step 3 outputs
arrow(7.8, 5.6, 8.5, 3.3, 'positional + seconds', label_offset=(-0.3, 0.0))
arrow(9.2, 5.6, 11.5, 3.3, 'otherwise',           label_offset=(0.3, 0.05))
box(8.5, 2.9, 2.4, 0.8, 't-EVS', 'BPPV pattern', color=PURPLE)
box(11.5, 2.9, 2.4, 0.8, 's-EVS', 'M\u00e9ni\u00e8re or VM', color=PURPLE)

# Anti-patterns
ax.text(0.2, 2.0, 'Anti-patterns (must not violate)',
        fontsize=11, fontweight='bold', color='#a00000', ha='left')

rect_a = FancyBboxPatch((0.2, 0.55), 6.0, 1.3,
                       boxstyle="round,pad=0.08,rounding_size=0.15",
                       facecolor=RED_BOX, edgecolor='#a00000', linewidth=1.5)
ax.add_patch(rect_a)
ax.text(0.4, 1.45, 'Anti-pattern A', fontsize=10, fontweight='bold', color='#a00000')
ax.text(0.4, 1.10, 'Acute onset + continuous for 3 days', fontsize=9, color='#333')
ax.text(0.4, 0.80, '\u2192 s-AVS, never CVS', fontsize=9, color='#333', fontweight='bold')

rect_b = FancyBboxPatch((6.8, 0.55), 6.0, 1.3,
                       boxstyle="round,pad=0.08,rounding_size=0.15",
                       facecolor=RED_BOX, edgecolor='#a00000', linewidth=1.5)
ax.add_patch(rect_b)
ax.text(7.0, 1.45, 'Anti-pattern B', fontsize=10, fontweight='bold', color='#a00000')
ax.text(7.0, 1.10, 'Longstanding + positional seconds', fontsize=9, color='#333')
ax.text(7.0, 0.80, '\u2192 t-EVS, never s-EVS or CVS', fontsize=9, color='#333', fontweight='bold')

# Footer
ax.text(0.2, 0.15,
        'Onset duration does not alter Step 3. Pattern is the primary classification axis (TiTrATE framework, Newman-Toker & Edlow, 2015).',
        fontsize=8.5, color='#666', style='italic')

out_dir = Path('figures')
out_dir.mkdir(exist_ok=True)
for ext in ['png', 'pdf']:
    out_path = out_dir / f'figure2_decision_tree.{ext}'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.close()
