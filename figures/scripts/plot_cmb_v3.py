#!/usr/bin/env python3
"""Figure 4: CMB-stratified macro and syndrome accuracy.

PATCH v3: Updated to v3 held-out test set values.
- CMB stratum n: Low=68, Medium=61, High=71 (v3; v2 was 68/60/72)
- All macro and syndrome values from v3 evaluation reports
- Annotations updated to reflect v3 Medium-CMB ordering
"""
import matplotlib.pyplot as plt
from pathlib import Path

# v3 holdout values (from eval_*_v5_holdout_report.txt)
DATA = {
    'MedGemma 4B 4-bit':   {'macro': [0.787, 0.795, 0.837], 'syndrome': [0.926, 0.836, 0.887], 'color': '#ffb37a', 'style': '--'},
    'MedGemma 4B 8-bit':   {'macro': [0.816, 0.853, 0.863], 'syndrome': [0.956, 1.000, 0.972], 'color': '#ff7f0e', 'style': '-'},
    'MedGemma 4B bf16':    {'macro': [0.825, 0.844, 0.860], 'syndrome': [0.956, 1.000, 0.972], 'color': '#ff5500', 'style': ':'},
    'Gemma 3 12B 8-bit':   {'macro': [0.869, 0.903, 0.908], 'syndrome': [0.912, 0.951, 0.930], 'color': '#999999', 'style': '-'},
    'Qwen 3 14B 8-bit':    {'macro': [0.868, 0.916, 0.906], 'syndrome': [0.971, 1.000, 0.972], 'color': '#1f77b4', 'style': '-'},
    'Llama 3.3 70B 4-bit': {'macro': [0.815, 0.842, 0.886], 'syndrome': [0.971, 0.967, 1.000], 'color': '#444444', 'style': '-'},
}

STRATA = ['Low\n(n=68; 0.6% Eng)', 'Medium\n(n=61; 33.9% Eng)', 'High\n(n=71; 91.6% Eng)']
X = [0, 1, 2]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
plt.subplots_adjust(left=0.08, right=0.78, top=0.88, bottom=0.16, wspace=0.22)

for ax_idx, (metric, title, ylim) in enumerate([
    ('macro',    'A. Macro score by CMB stratum',       (0.75, 0.94)),
    ('syndrome', 'B. Syndrome accuracy by CMB stratum', (0.80, 1.03)),
]):
    ax = axes[ax_idx]
    for model, info in DATA.items():
        values = info[metric]
        lw = 3 if 'Qwen' in model or 'Llama' in model else 1.8
        markersize = 10 if 'Qwen' in model or 'Llama' in model else 7
        ax.plot(X, values, color=info['color'], linestyle=info['style'],
                linewidth=lw, marker='o', markersize=markersize,
                markeredgecolor='black', markeredgewidth=0.6,
                label=model, zorder=3)
    ax.set_xticks(X)
    ax.set_xticklabels(STRATA, fontsize=9.5)
    ax.set_ylim(ylim)
    ax.set_ylabel('Score', fontsize=10)
    ax.set_title(title, fontsize=12, loc='left', pad=10, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # In v3, Low-CMB is the most difficult stratum on macro (not Medium as in v2),
    # so we do not shade Medium. We add a note instead.

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='center right', bbox_to_anchor=(0.99, 0.5),
           frameon=True, fontsize=9, title='Model', title_fontsize=10)

fig.text(0.08, 0.02,
         'v3 held-out test set (n = 200). On v3, CMB strata show smaller and less monotonic differences than the v2 cohort; '
         'continuous English-percentage correlations remain weak (Supplementary Table S4). '
         'Bold lines: Qwen 3 14B 8-bit (multilingual) and Llama 3.3 70B 4-bit (English-centric).',
         fontsize=8.5, color='#666', ha='left', wrap=True)

out_dir = Path('figures')
out_dir.mkdir(exist_ok=True)
for ext in ['png', 'pdf']:
    out_path = out_dir / f'figure4_cmb_v3.{ext}'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.close()
