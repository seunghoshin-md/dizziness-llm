#!/usr/bin/env python3
"""Figure 5: Cost-accuracy Pareto frontier.

PATCH v3: Updated to v3 held-out test set values.
- macro and syndrome columns updated from v3 evaluation reports
- Pareto frontier annotation updated (Qwen still dominates Llama, more strongly)
- Hardware columns (time, memory) unchanged (same MacBook Pro M5 Max + MLX)
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from pathlib import Path

# Cost-accuracy data (v3 holdout)
MODELS = [
    # (label, time_sec, macro, syndrome, peak_memory_GB, color, family)
    ('MedGemma 4B 4-bit',   1.31, 0.808, 0.885,  2.44, '#ffb37a', 'medical'),
    ('MedGemma 4B 8-bit',   2.20, 0.843, 0.975,  4.56, '#ff7f0e', 'medical'),
    ('MedGemma 4B bf16',    3.21, 0.844, 0.975,  8.52, '#ff5500', 'medical'),
    ('Gemma 3 12B 8-bit',   8.08, 0.894, 0.930, 12.76, '#999999', 'general'),
    ('Qwen 3 14B 8-bit',    8.20, 0.895, 0.980, 14.68, '#1f77b4', 'multilingual'),
    ('Llama 3.3 70B 4-bit',27.35, 0.850, 0.980, 37.10, '#444444', 'general'),
]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
plt.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.13, wspace=0.22)

for ax_idx, (metric_idx, title, ylim, ylabel) in enumerate([
    (2, 'A. Macro score vs inference time',       (0.78, 0.92),  'Macro score'),
    (3, 'B. Syndrome accuracy vs inference time', (0.86, 1.01),  'Syndrome accuracy'),
]):
    ax = axes[ax_idx]
    
    for label, time, macro, syn, mem, color, family in MODELS:
        y = (macro, syn)[metric_idx - 2]
        size = mem * 35
        ax.scatter(time, y, s=size, color=color, alpha=0.75,
                   edgecolors='black', linewidths=1.2, zorder=3)
        
        if 'MedGemma 4B 4-bit' in label:
            xytext, ha = (1.31, y - 0.012), 'center'
        elif 'MedGemma 4B 8-bit' in label:
            xytext, ha = (2.2, y + 0.016), 'center'
        elif 'MedGemma 4B bf16' in label:
            xytext, ha = (3.21, y - 0.014), 'center'
        elif 'Gemma' in label:
            xytext, ha = (7.0, y - 0.018), 'right'
        elif 'Qwen' in label:
            xytext, ha = (9.5, y + 0.014), 'left'
        elif 'Llama' in label:
            xytext, ha = (27.35, y - 0.018), 'center'
        
        ax.annotate(label, xy=(time, y), xytext=xytext,
                    fontsize=8.5, ha=ha, color='#222', fontweight='bold')
    
    if metric_idx == 2:
        # v3 macro frontier: MedGemma 8-bit -> Gemma 12B -> Qwen 14B
        frontier = [(2.2, 0.843), (8.08, 0.894), (8.20, 0.895)]
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(fx, fy, '--', color='#2ca02c', linewidth=1.8, alpha=0.7,
                label='Pareto frontier', zorder=2)
        
        ax.annotate('Pareto-dominated\n(by Qwen 14B)',
                    xy=(27.35, 0.850), xytext=(20, 0.795),
                    fontsize=9, color='#c0392b', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.5))
    
    if metric_idx == 3:
        # v3 syndrome frontier: MedGemma 8-bit -> Qwen 14B (Llama ties Qwen here)
        frontier = [(2.2, 0.975), (8.20, 0.980)]
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(fx, fy, '--', color='#2ca02c', linewidth=1.8, alpha=0.7,
                label='Pareto frontier', zorder=2)
    
    ax.set_xscale('log')
    ax.set_xlim(1, 40)
    ax.set_ylim(ylim)
    ax.set_xlabel('Inference time per case (seconds, log scale)', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=12, loc='left', pad=10, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='lower right', fontsize=9, frameon=True)

fig.text(0.5, 0.94, 'Bubble size \u221d peak GPU memory  |  v3 held-out test set (n=200)',
         fontsize=9, color='#666', ha='center', style='italic')

fig.text(0.07, 0.02,
         'Pareto frontier (green dashed): configurations not dominated on both inference time and accuracy. '
         'On v3, Llama 3.3 70B 4-bit is Pareto-dominated by Qwen 3 14B 8-bit on macro (0.895 vs 0.850, 3.3x faster) '
         'and ties Qwen on syndrome accuracy (0.980 each, overlapping CIs).',
         fontsize=8.5, color='#666', ha='left', wrap=True)

out_dir = Path('figures')
out_dir.mkdir(exist_ok=True)
for ext in ['png', 'pdf']:
    out_path = out_dir / f'figure5_pareto_v3.{ext}'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.close()
