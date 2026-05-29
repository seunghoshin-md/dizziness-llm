#!/usr/bin/env python3
"""Figure 5: Cost-accuracy Pareto frontier.
PATCH v2: Gemma 12B values updated to strict-denominator (200) canonical:
macro 0.898->0.897, syndrome 0.944->0.935.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from pathlib import Path

# Cost-accuracy data
MODELS = [
    # (label, time_sec, macro, syndrome, peak_memory_GB, color, family)
    ('MedGemma 4B 4-bit',   1.31, 0.807, 0.885,  2.44, '#ffb37a', 'medical'),
    ('MedGemma 4B 8-bit',   2.20, 0.832, 0.985,  4.56, '#ff7f0e', 'medical'),
    ('MedGemma 4B bf16',    3.21, 0.832, 0.985,  8.52, '#ff5500', 'medical'),
    ('Gemma 3 12B 8-bit',   8.08, 0.897, 0.935, 12.76, '#999999', 'general'),
    ('Qwen 3 14B 8-bit',    8.20, 0.902, 0.990, 14.68, '#1f77b4', 'multilingual'),
    ('Llama 3.3 70B 4-bit',27.35, 0.873, 0.990, 37.10, '#444444', 'general'),
]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
plt.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.13, wspace=0.22)

for ax_idx, (metric_idx, title, ylim, ylabel) in enumerate([
    (2, 'A. Macro score vs inference time',       (0.78, 0.93),  'Macro score'),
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
        # Frontier: MedGemma 8-bit -> Gemma 12B -> Qwen 14B
        frontier = [(2.2, 0.832), (8.08, 0.897), (8.20, 0.902)]
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(fx, fy, '--', color='#2ca02c', linewidth=1.8, alpha=0.7,
                label='Pareto frontier', zorder=2)
        
        ax.annotate('Pareto-dominated\n(by Qwen 14B)',
                    xy=(27.35, 0.873), xytext=(20, 0.815),
                    fontsize=9, color='#c0392b', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.5))
    
    if metric_idx == 3:
        frontier = [(2.2, 0.985), (8.20, 0.990)]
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

fig.text(0.5, 0.94, 'Bubble size \u221d peak GPU memory',
         fontsize=9, color='#666', ha='center', style='italic')

fig.text(0.07, 0.02,
         'Pareto frontier (green dashed): configurations that are not dominated on '
         'both inference time and accuracy. Llama 3.3 70B 4-bit is Pareto-dominated '
         'by Qwen 3 14B 8-bit on macro score.',
         fontsize=8.5, color='#666', ha='left')

out_dir = Path('figures')
out_dir.mkdir(exist_ok=True)
for ext in ['png', 'pdf']:
    out_path = out_dir / f'figure5_pareto.{ext}'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.close()
