#!/usr/bin/env python3
"""Figure 4: CMB-stratified macro and syndrome accuracy."""
import matplotlib.pyplot as plt
from pathlib import Path

DATA = {
    'MedGemma 4B 4-bit':   {'macro': [0.814, 0.730, 0.825], 'syndrome': [0.926, 0.833, 0.889], 'color': '#ffb37a', 'style': '--'},
    'MedGemma 4B 8-bit':   {'macro': [0.836, 0.784, 0.835], 'syndrome': [0.971, 1.000, 0.986], 'color': '#ff7f0e', 'style': '-'},
    'MedGemma 4B bf16':    {'macro': [0.838, 0.780, 0.836], 'syndrome': [0.971, 1.000, 0.986], 'color': '#ff5500', 'style': ':'},
    'Gemma 3 12B 8-bit':   {'macro': [0.894, 0.830, 0.898], 'syndrome': [0.882, 0.983, 0.944], 'color': '#999999', 'style': '-'},
    'Qwen 3 14B 8-bit':    {'macro': [0.902, 0.843, 0.899], 'syndrome': [0.985, 1.000, 0.986], 'color': '#1f77b4', 'style': '-'},
    'Llama 3.3 70B 4-bit': {'macro': [0.876, 0.766, 0.896], 'syndrome': [1.000, 0.983, 0.986], 'color': '#444444', 'style': '-'},
}

STRATA = ['Low\n(0.6% Eng)', 'Medium\n(33.9% Eng)', 'High\n(91.6% Eng)']
X = [0, 1, 2]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
plt.subplots_adjust(left=0.08, right=0.78, top=0.88, bottom=0.14, wspace=0.22)

for ax_idx, (metric, title, ylim) in enumerate([
    ('macro',    'A. Macro score by CMB stratum',       (0.70, 0.94)),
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
    ax.axvspan(0.5, 1.5, alpha=0.06, color='red', zorder=0)
    ax.set_xticks(X)
    ax.set_xticklabels(STRATA, fontsize=10)
    ax.set_ylim(ylim)
    ax.set_ylabel('Score', fontsize=10)
    ax.set_title(title, fontsize=12, loc='left', pad=10, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if metric == 'macro':
        ax.annotate('Llama 70B: 0.766\n(lowest across\nall models)',
                    xy=(1, 0.766), xytext=(1.55, 0.74),
                    fontsize=8.5, color='#444444',
                    arrowprops=dict(arrowstyle='->', color='#444444', lw=1))

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='center right', bbox_to_anchor=(0.99, 0.5),
           frameon=True, fontsize=9, title='Model', title_fontsize=10)

fig.text(0.08, 0.02,
         'Red-shaded region: Medium CMB (universally the hardest stratum). '
         'Bold lines: Qwen 3 14B 8-bit (multilingual) and Llama 3.3 70B 4-bit (English-centric).',
         fontsize=8.5, color='#666', ha='left')

out_dir = Path('figures')
out_dir.mkdir(exist_ok=True)
for ext in ['png', 'pdf']:
    out_path = out_dir / f'figure4_cmb.{ext}'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.close()
