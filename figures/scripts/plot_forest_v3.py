#!/usr/bin/env python3
"""
Figure 3: Cross-model forest plot.
Reads ci_*_v5_holdout.txt files (v3 holdout), extracts macro and syndrome with 95% CIs,
and produces a two-panel forest plot.

Output: figures/figure3_forest.png and .pdf
"""
import re
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Models in display order (bottom to top in forest plot)
MODELS = [
    ('Llama 3.3 70B 4-bit',   'ci_llama33_70b_4bit_v5_holdout.txt',   '#999999'),  # gray (English-centric)
    ('Qwen 3 14B 8-bit',      'ci_qwen3_14b_8bit_v5_holdout.txt',     '#1f77b4'),  # blue (multilingual)
    ('Gemma 3 12B 8-bit',     'ci_gemma3_12b_8bit_v5_holdout.txt',    '#999999'),  # gray
    ('MedGemma 4B bf16',      'ci_medgemma_4b_bf16_v5_holdout.txt',      '#ff7f0e'),  # orange (medical)
    ('MedGemma 4B 8-bit',     'ci_medgemma_4b_8bit_v5_holdout.txt',      '#ff7f0e'),
    ('MedGemma 4B 4-bit',     'ci_medgemma_4b_4bit_v5_holdout.txt',      '#ff7f0e'),
]

def parse_ci_file(path):
    """Extract macro and syndrome_category point estimates and 95% CIs."""
    text = open(path).read()
    out = {}
    for slot in ['macro', 'syndrome_category']:
        m = re.search(rf'{slot}\s+([\d.]+)\s+\[([\d.]+),\s*([\d.]+)\]', text)
        if m:
            out[slot] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    return out

# Load data
data = []
for label, fname, color in MODELS:
    path = Path('results') / fname
    if not path.exists():
        print(f"WARNING: {path} not found, skipping")
        continue
    parsed = parse_ci_file(path)
    data.append((label, parsed, color))

# Figure with two panels
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
plt.subplots_adjust(left=0.18, right=0.96, top=0.88, bottom=0.12, wspace=0.15)

# Y positions
n = len(data)
y_positions = list(range(n))

for ax_idx, (slot, title, xlim) in enumerate([
    ('macro',              'A. Macro score',           (0.74, 0.95)),
    ('syndrome_category',  'B. Syndrome accuracy',     (0.80, 1.02)),
]):
    ax = axes[ax_idx]
    for y, (label, parsed, color) in zip(y_positions, data):
        if slot not in parsed:
            continue
        est, lo, hi = parsed[slot]
        # Horizontal CI line
        ax.plot([lo, hi], [y, y], color=color, linewidth=2.5, solid_capstyle='round')
        # Point
        ax.plot(est, y, 'o', color=color, markersize=10,
                markeredgecolor='black', markeredgewidth=0.8, zorder=3)
        # Annotation: estimate value
        ax.text(hi + (xlim[1]-xlim[0])*0.025, y, f'{est:.3f}',
                va='center', ha='left', fontsize=9, color='#333')
    
    ax.set_yticks(y_positions)
    if ax_idx == 0:
        ax.set_yticklabels([d[0] for d in data], fontsize=10)
    ax.set_title(title, fontsize=12, loc='left', pad=12, fontweight='bold')
    ax.set_xlim(xlim)
    ax.set_xlabel('Score (95% bootstrap CI, n=200, 1000 resamples)', fontsize=9)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # Reference line
    if slot == 'syndrome_category':
        ax.axvline(0.975, color='lightcoral', linestyle=':', linewidth=1, alpha=0.6, zorder=0)

# Legend
legend_elements = [
    mpatches.Patch(color='#ff7f0e', label='Medical-specialized (MedGemma 1.5)'),
    mpatches.Patch(color='#1f77b4', label='Multilingual general-purpose (Qwen 3)'),
    mpatches.Patch(color='#999999', label='Other general-purpose'),
]
fig.legend(handles=legend_elements, loc='upper center', ncol=3,
           bbox_to_anchor=(0.5, 0.99), frameon=False, fontsize=10)

# Save
out_dir = Path('figures')
out_dir.mkdir(exist_ok=True)
for ext in ['png', 'pdf']:
    out_path = out_dir / f'figure3_forest_v3.{ext}'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.close()
