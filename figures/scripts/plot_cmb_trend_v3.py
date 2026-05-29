#!/usr/bin/env python3
"""
Continuous CMB trend analysis (v3 holdout).
PATCH v3: Updated to v3 held-out test set.
Treats English content % as continuous predictor of per-case correctness.

Outputs:
  - figures/figure_s6_cmb_trend.png and .pdf
  - results/cmb_trend_correlation.txt
"""
import csv
import json
import sys
from pathlib import Path

print("Starting CMB trend analysis...", flush=True)

try:
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as e:
    print(f"ERROR: missing module - {e}", flush=True)
    print("Run: pip install matplotlib numpy", flush=True)
    sys.exit(1)

MODELS = [
    ('MedGemma 4B 4-bit',   'results/pred_medgemma_4b_4bit_v5_holdout.jsonl',     '#ffb37a'),
    ('MedGemma 4B 8-bit',   'results/pred_medgemma_4b_8bit_v5_holdout.jsonl',     '#ff7f0e'),
    ('Gemma 3 12B 8-bit',   'results/pred_gemma3_12b_8bit_v5_holdout.jsonl',   '#999999'),
    ('Qwen 3 14B 8-bit',    'results/pred_qwen3_14b_8bit_v5_holdout.jsonl',    '#1f77b4'),
    ('Llama 3.3 70B 4-bit', 'results/pred_llama33_70b_4bit_v5_holdout.jsonl',  '#444444'),
]

SCHEMA = {
    'onset': 'enum', 'onset_precision': 'enum', 'duration_per_episode': 'enum',
    'pattern': 'enum', 'trigger': 'enum', 'positional_provocation': 'enum',
    'auditory_hearing_loss': 'tristate', 'auditory_tinnitus': 'tristate',
    'auditory_fullness': 'tristate', 'migraine_features': 'list',
    'neuro_red_flags': 'list', 'nausea_vomiting': 'tristate',
    'vascular_rf': 'list', 'syndrome_category': 'enum',
}


def english_pct(text):
    eng = sum(1 for c in text if c.isascii() and c.isalpha())
    total = sum(1 for c in text if c.isalnum())
    return eng / total if total else 0


def normalize(value, stype):
    if stype == 'tristate':
        if value is True:
            return 'true'
        if value is False:
            return 'false'
        return str(value)
    if stype == 'list':
        return frozenset(value or [])
    return str(value) if value is not None else 'None'


def per_case_score(pred, gold):
    if not pred.get('predicted'):
        return 0.0
    scores = []
    for slot, stype in SCHEMA.items():
        if stype == 'list':
            p_items = set(pred['predicted'].get(slot, []) or [])
            g_items = set(gold['gold_label'].get(slot, []) or [])
            tp = len(p_items & g_items)
            fp = len(p_items - g_items)
            fn = len(g_items - p_items)
            denom = 2 * tp + fp + fn
            scores.append((2 * tp) / denom if denom else 0)
        else:
            if slot not in pred['predicted'] or slot not in gold['gold_label']:
                scores.append(0)
                continue
            ok = normalize(pred['predicted'][slot], stype) == normalize(gold['gold_label'][slot], stype)
            scores.append(1.0 if ok else 0.0)
    return sum(scores) / len(scores)


def spearman(x, y):
    n = len(x)
    if n < 2:
        return 0
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    d2 = np.sum((rx - ry) ** 2)
    return 1 - 6 * d2 / (n * (n ** 2 - 1))


def loess_smooth(x, y, frac=0.4):
    n = len(x)
    if n == 0:
        return np.array([]), np.array([])
    order = np.argsort(x)
    xs = np.array(x)[order]
    ys = np.array(y)[order]
    window = max(int(frac * n), 5)
    grid = np.linspace(xs.min(), xs.max(), 60)
    smoothed = []
    for xq in grid:
        d = np.abs(xs - xq)
        idx = np.argsort(d)[:window]
        dmax = d[idx].max()
        if dmax > 0:
            w = (1 - (d[idx] / dmax) ** 3) ** 3
        else:
            w = np.ones(len(idx))
        smoothed.append(np.average(ys[idx], weights=w))
    return grid, np.array(smoothed)


def main():
    # Load gold
    gold_path = Path('data/synthetic_v3_holdout_gold.jsonl')
    if not gold_path.exists():
        print(f"ERROR: {gold_path} not found", flush=True)
        sys.exit(1)
    with open(gold_path) as f:
        gold_list = [json.loads(l) for l in f]
    g_by_id = {g['case_id']: g for g in gold_list}
    print(f"Loaded {len(g_by_id)} gold labels", flush=True)

    # Load notes
    notes_path = Path('data/synthetic_v3_holdout_input.csv')
    if not notes_path.exists():
        print(f"ERROR: {notes_path} not found", flush=True)
        sys.exit(1)
    notes = {}
    with open(notes_path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            notes[row['case_id']] = row['note_text']
    print(f"Loaded {len(notes)} notes", flush=True)

    eng_pct = {cid: english_pct(text) for cid, text in notes.items()}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    plt.subplots_adjust(left=0.06, right=0.78, top=0.88, bottom=0.13, wspace=0.18)

    print()
    print("=" * 70, flush=True)
    print("Continuous CMB trend - Spearman correlation", flush=True)
    print("=" * 70, flush=True)
    print(f"{'Model':<25s} {'Spearman rho (macro)':>22s} {'Spearman rho (syn)':>20s}", flush=True)
    print("-" * 70, flush=True)

    correlations = []
    found_any = False

    for label, path, color in MODELS:
        p_path = Path(path)
        if not p_path.exists():
            print(f"WARNING: {path} not found, skipping", flush=True)
            continue
        found_any = True
        with open(p_path) as f:
            preds = [json.loads(l) for l in f]
        p_by_id = {p['case_id']: p for p in preds}
        common = sorted(set(p_by_id) & set(g_by_id))

        x = [eng_pct[c] * 100 for c in common]
        y_macro = [per_case_score(p_by_id[c], g_by_id[c]) for c in common]
        y_syn = []
        for c in common:
            p_syn = (p_by_id[c].get('predicted') or {}).get('syndrome_category', '')
            g_syn = g_by_id[c]['gold_label']['syndrome_category']
            y_syn.append(1.0 if p_syn == g_syn else 0.0)

        rho_m = spearman(x, y_macro)
        rho_s = spearman(x, y_syn)
        correlations.append((label, rho_m, rho_s))
        print(f"{label:<25s} {rho_m:>+22.3f} {rho_s:>+20.3f}", flush=True)

        gx, gy = loess_smooth(x, y_macro, frac=0.4)
        lw = 2.8 if 'Qwen' in label or 'Llama' in label else 1.6
        axes[0].plot(gx, gy, color=color, linewidth=lw, label=label, zorder=3)

        gx, gy = loess_smooth(x, y_syn, frac=0.4)
        axes[1].plot(gx, gy, color=color, linewidth=lw, label=label, zorder=3)

    print("=" * 70, flush=True)

    if not found_any:
        print("ERROR: no prediction files found, cannot create plot", flush=True)
        sys.exit(1)

    for ax in axes:
        ax.axvline(20, color='lightgray', linestyle=':', alpha=0.6, zorder=0)
        ax.axvline(40, color='lightgray', linestyle=':', alpha=0.6, zorder=0)

    axes[0].set_title('A. Per-case macro score vs English content %',
                      fontsize=12, loc='left', pad=12, fontweight='bold')
    axes[0].set_xlabel('English content (%)', fontsize=10)
    axes[0].set_ylabel('Per-case macro score (LOESS-smoothed)', fontsize=10)
    axes[0].set_ylim(0.55, 1.0)
    axes[0].grid(linestyle='--', alpha=0.4)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    axes[1].set_title('B. Per-case syndrome correctness vs English content %',
                      fontsize=12, loc='left', pad=12, fontweight='bold')
    axes[1].set_xlabel('English content (%)', fontsize=10)
    axes[1].set_ylabel('Per-case syndrome correctness (LOESS-smoothed)', fontsize=10)
    axes[1].set_ylim(0.7, 1.05)
    axes[1].grid(linestyle='--', alpha=0.4)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center right', bbox_to_anchor=(0.99, 0.5),
               frameon=True, fontsize=9, title='Model', title_fontsize=10)

    fig.text(0.06, 0.02,
             'Dotted vertical lines: a priori stratum cutoffs at 20% and 40% English content.',
             fontsize=8.5, color='#666')

    out_dir = Path('figures')
    out_dir.mkdir(exist_ok=True)
    for ext in ['png', 'pdf']:
        out_path = out_dir / f'figure_s5_cmb_trend_v3.{ext}'
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {out_path}", flush=True)
    plt.close()

    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / 'cmb_trend_correlation_v3.txt', 'w') as f:
        f.write("Continuous CMB trend - Spearman correlation\n\n")
        f.write(f"{'Model':<25s} {'rho_macro':>12s} {'rho_syn':>12s}\n")
        for label, rho_m, rho_s in correlations:
            f.write(f"{label:<25s} {rho_m:>+12.3f} {rho_s:>+12.3f}\n")
    print("Saved: results/cmb_trend_correlation.txt", flush=True)
    print("DONE", flush=True)


if __name__ == '__main__':
    main()
