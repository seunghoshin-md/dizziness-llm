#!/usr/bin/env python3
"""Figure 1: Study design schematic (4-stage pipeline).

PATCH v2:
- Figure renumbered from Figure 2 -> Figure 1 (so that study-design overview
  precedes the decision-tree detail in body callouts).
- Removed embedded title text. The "Figure 1. Study design schematic..." caption
  is now provided exclusively in the manuscript body (Figure 1 legend in §X),
  per standard journal practice.
- Output filename changed: figure2_study_design.* -> figure1_study_design.*
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

# Colors per stage
COLOR_S1 = '#fce5cd'  # Stage 1 (peach) — clinician work
COLOR_S2 = '#cfe2f3'  # Stage 2 (blue) — data construction
COLOR_S3 = '#d9ead3'  # Stage 3 (green) — model inference
COLOR_S4 = '#fff2cc'  # Stage 4 (yellow) — evaluation

fig, ax = plt.subplots(figsize=(13, 8.5))
ax.set_xlim(0, 13)
ax.set_ylim(0, 8.5)
ax.axis('off')

def stage(x, y, w, h, stage_label, title, details, color):
    """Draw a stage box."""
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.05,rounding_size=0.2",
                          facecolor=color, edgecolor='black', linewidth=1.4)
    ax.add_patch(rect)
    ax.text(x - w/2 + 0.2, y + h/2 - 0.3, stage_label,
            fontsize=10, fontweight='bold', color='#555', va='top')
    ax.text(x, y + h/4, title, ha='center', va='center',
            fontsize=12, fontweight='bold')
    for i, line in enumerate(details):
        ax.text(x, y - 0.1 - i*0.25, line, ha='center', va='center',
                fontsize=9, color='#333')

def big_arrow(x1, y1, x2, y2):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle='-|>', mutation_scale=22,
                          color='#333', linewidth=2.0)
    ax.add_patch(arr)

# NOTE: in-figure title removed. Caption appears only in manuscript body.

# Stage 1 — Expression bank
stage(6.5, 7.3, 11, 1.2, 'Stage 1', 'Expression Bank Curation',
      ['Senior author (board-certified ENT, 10+ years tertiary practice)',
       'Approx. 250 Korean / English / abbreviation phrasings across 14 codebook slots'],
      COLOR_S1)

big_arrow(6.5, 6.6, 6.5, 6.2)

# Stage 2 — Synthetic v2
stage(6.5, 5.4, 11, 1.2, 'Stage 2', 'Programmatic Note Assembly (Synthetic v2)',
      ['Deterministic Python script (seed = 20260423); no generative LM used',
       'n=200, stratified: Low CMB 68 / Medium CMB 60 / High CMB 72; 7 syndromes'],
      COLOR_S2)

big_arrow(6.5, 4.7, 6.5, 4.3)

# Stage 3 — Inference
stage(6.5, 3.5, 11, 1.2, 'Stage 3', 'Cross-Model Inference (v5 prompt)',
      ['6 configurations × 200 cases = 1,200 inferences',
       'MacBook Pro M5 Max (128 GB) + MLX framework; ~4 hours total wall time'],
      COLOR_S3)

big_arrow(6.5, 2.8, 6.5, 2.4)

# Stage 4 — Evaluation
stage(6.5, 1.6, 11, 1.2, 'Stage 4', 'Evaluation',
      ['Per-slot accuracy / F1, syndromic accuracy, CMB-stratified analysis',
       'Bootstrap 95% CIs (1,000 resamples) on all headline metrics'],
      COLOR_S4)

# Footer
ax.text(0.2, 0.3,
        'No real patient records or identifiable clinical data were used at any stage.  '
        'Real-EMR validation is the explicit subject of a planned follow-up study (\u00a72.1).',
        fontsize=8.5, color='#666', style='italic')

out_dir = Path('figures')
out_dir.mkdir(exist_ok=True)
for ext in ['png', 'pdf']:
    out_path = out_dir / f'figure1_study_design.{ext}'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.close()
