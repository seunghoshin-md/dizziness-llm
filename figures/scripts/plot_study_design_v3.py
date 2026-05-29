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

fig, ax = plt.subplots(figsize=(14, 11))
ax.set_xlim(0, 14)
ax.set_ylim(0, 11)
ax.axis('off')

def wide_stage(x, y, w, h, stage_label, title, details, color):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.05,rounding_size=0.2",
                          facecolor=color, edgecolor='black', linewidth=1.4)
    ax.add_patch(rect)
    ax.text(x - w/2 + 0.25, y + h/2 - 0.25, stage_label,
            fontsize=10, fontweight='bold', color='#555', va='top', ha='left')
    # Title higher
    ax.text(x, y + h/2 - 0.6, title, ha='center', va='top',
            fontsize=12, fontweight='bold')
    # Details below title, properly inside box
    n_details = len(details)
    detail_start_y = y + h/2 - 1.0
    for i, line in enumerate(details):
        ax.text(x, detail_start_y - i*0.30, line, ha='center', va='top',
                fontsize=9, color='#333')

def narrow_stage(x, y, w, h, stage_label, title, details, color):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.05,rounding_size=0.2",
                          facecolor=color, edgecolor='black', linewidth=1.4)
    ax.add_patch(rect)
    # Stage label above box
    ax.text(x - w/2, y + h/2 + 0.18, stage_label,
            fontsize=10, fontweight='bold', color='#555', va='bottom', ha='left')
    # Title centered
    ax.text(x, y + h/2 - 0.35, title, ha='center', va='top',
            fontsize=11, fontweight='bold')
    detail_start_y = y + h/2 - 0.75
    for i, line in enumerate(details):
        ax.text(x, detail_start_y - i*0.30, line, ha='center', va='top',
                fontsize=8.5, color='#333')

def big_arrow(x1, y1, x2, y2):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle='-|>', mutation_scale=22,
                          color='#333', linewidth=2.0)
    ax.add_patch(arr)

# Stage 1 - Expression bank (wide)
wide_stage(7.0, 9.9, 12, 1.6, 'Stage 1', 'Expression Bank Curation',
      ['Senior author (board-certified ENT, 10+ years tertiary practice)',
       'Approx. 250 Korean / English / abbreviation phrasings across 14 codebook slots'],
      COLOR_S1)

big_arrow(7.0, 9.0, 7.0, 8.85)

# Stage 2a (narrow) - v2 prompt-development
narrow_stage(3.8, 7.9, 6.0, 1.6, 'Stage 2a', 'Synthetic v2: prompt-development cohort',
      ['Deterministic Python (seed = 20260423)',
       'n=200; Low CMB 68 / Med 60 / High 72',
       'Used for v1-v5 prompt iteration'],
      COLOR_S2)

# Stage 2b (narrow) - v3 holdout
narrow_stage(10.2, 7.9, 6.0, 1.6, 'Stage 2b', 'Synthetic v3: held-out test set',
      ['SAME deterministic generator (seed = 20260424)',
       'n=200; Low CMB 68 / Med 61 / High 71',
       'Generated AFTER v5 prompt was frozen'],
      COLOR_S2B)

# Temporal arrow from 2a to 2b
big_arrow(6.85, 7.9, 7.15, 7.9)

big_arrow(3.8, 7.1, 5.5, 6.2)
big_arrow(10.2, 7.1, 8.5, 6.2)

# Stage 3 (wide)
wide_stage(7.0, 5.3, 12, 1.8, 'Stage 3', 'Cross-Model Inference (frozen v5 prompt)',
      ['Prompt iteration: v1-v5 on Stage 2a (n=200) only',
       'Primary evaluation: frozen v5 prompt on Stage 2b (n=200)',
       '6 configurations x 200 holdout cases = 1,200 inferences; MacBook Pro M5 Max + MLX'],
      COLOR_S3)

big_arrow(7.0, 4.4, 7.0, 3.95)

# Stage 4 (wide)
wide_stage(7.0, 2.9, 12, 1.8, 'Stage 4', 'Evaluation on v3 Held-Out Set',
      ['Per-slot accuracy / F1, syndromic accuracy, CMB-stratified analysis',
       'Bootstrap 95% CIs (1,000 resamples) on all headline metrics',
       'Paired bootstrap for cross-configuration differences (5 comparisons) + 2 prompt ablations'],
      COLOR_S4)

# Footer
ax.text(0.3, 1.2,
        'No real patient records or identifiable clinical data were used at any stage.',
        fontsize=8.5, color='#666', style='italic')
ax.text(0.3, 0.7,
        'Held-out v3 test set design eliminates the test-set leakage risk inherent in single-cohort prompt iteration;',
        fontsize=8.5, color='#666', style='italic')
ax.text(0.3, 0.35,
        'real-EMR validation is the subject of a planned follow-up study.',
        fontsize=8.5, color='#666', style='italic')

out_dir = Path('figures')
out_dir.mkdir(exist_ok=True)
for ext in ['png', 'pdf']:
    out_path = out_dir / f'figure1_study_design_v3.{ext}'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.close()
