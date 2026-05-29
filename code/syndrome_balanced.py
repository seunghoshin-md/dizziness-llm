#!/usr/bin/env python3
"""
Syndrome balanced accuracy and macro-F1 across non-empty classes.
Addresses class imbalance concern (BPPV 60 / s-EVS 60 / s-AVS 45 / CVS 25 / unclassifiable 10 / t-AVS 0).

Usage:
  python code/syndrome_balanced.py
"""
import json
from pathlib import Path
from collections import defaultdict


MODELS = [
    ('MedGemma 4B 4-bit',   'results/pred_medgemma_4bit_v5_full.jsonl'),
    ('MedGemma 4B 8-bit',   'results/pred_medgemma_8bit_v5_full.jsonl'),
    ('MedGemma 4B bf16',    'results/pred_medgemma_bf16_v5_full.jsonl'),
    ('Gemma 3 12B 8-bit',   'results/pred_gemma3_12b_8bit_v5_full.jsonl'),
    ('Qwen 3 14B 8-bit',    'results/pred_qwen3_14b_8bit_v5_full.jsonl'),
    ('Llama 3.3 70B 4-bit', 'results/pred_llama33_70b_4bit_v5_full.jsonl'),
]

# Non-empty syndrome classes (t-AVS has 0 gold cases)
NONEMPTY = ['t-EVS', 's-EVS', 's-AVS', 'CVS', 'unclassifiable']


def load_gold():
    g_by_id = {}
    with open('data/synthetic_v2_gold.jsonl') as f:
        for line in f:
            g = json.loads(line)
            g_by_id[g['case_id']] = g['gold_label']['syndrome_category']
    return g_by_id


def load_pred(path):
    p_by_id = {}
    with open(path) as f:
        for line in f:
            p = json.loads(line)
            if p.get('predicted'):
                p_by_id[p['case_id']] = p['predicted'].get('syndrome_category', 'unknown')
    return p_by_id


def compute_balanced(gold_by_id, pred_by_id):
    """Compute: overall acc, balanced acc, macro-F1 (non-empty classes only)."""
    common = sorted(set(gold_by_id) & set(pred_by_id))
    
    # Per-class TP, FP, FN
    counts = {c: {'tp': 0, 'fp': 0, 'fn': 0, 'support': 0} for c in NONEMPTY}
    correct = 0
    for cid in common:
        g, p = gold_by_id[cid], pred_by_id[cid]
        if g not in NONEMPTY:
            continue
        counts[g]['support'] += 1
        if g == p:
            counts[g]['tp'] += 1
            correct += 1
        else:
            counts[g]['fn'] += 1
            if p in counts:
                counts[p]['fp'] += 1
    
    # Per-class recall and F1
    per_class = {}
    for c in NONEMPTY:
        s = counts[c]['support']
        tp, fp, fn = counts[c]['tp'], counts[c]['fp'], counts[c]['fn']
        recall = tp / s if s > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[c] = {'support': s, 'recall': recall, 'precision': precision, 'f1': f1}
    
    overall_acc = correct / len(common)
    balanced_acc = sum(per_class[c]['recall'] for c in NONEMPTY) / len(NONEMPTY)
    macro_f1 = sum(per_class[c]['f1'] for c in NONEMPTY) / len(NONEMPTY)
    macro_recall_safety = per_class['s-AVS']['recall']  # clinically critical
    
    return {
        'overall_acc': overall_acc,
        'balanced_acc': balanced_acc,
        'macro_f1': macro_f1,
        's_avs_recall': macro_recall_safety,
        'per_class': per_class,
    }


def main():
    gold_by_id = load_gold()
    
    print("=" * 100)
    print("Syndrome Classification — Balanced Metrics (addresses class imbalance)")
    print(f"Non-empty classes: {NONEMPTY}")
    print(f"t-AVS excluded (0 gold cases by design)")
    print("=" * 100)
    print(f"{'Model':<25s} {'Overall Acc':>12s} {'Balanced Acc':>14s} {'Macro-F1':>11s} {'s-AVS Recall':>14s}")
    print("-" * 100)
    
    all_results = {}
    for label, path in MODELS:
        if not Path(path).exists():
            print(f"WARNING: {path} not found")
            continue
        pred_by_id = load_pred(path)
        r = compute_balanced(gold_by_id, pred_by_id)
        all_results[label] = r
        print(f"{label:<25s} {r['overall_acc']:>12.3f} {r['balanced_acc']:>14.3f} "
              f"{r['macro_f1']:>11.3f} {r['s_avs_recall']:>14.3f}")
    
    print("=" * 100)
    
    # Per-class detail for the best models
    print()
    print("Per-class detail (F1 per non-empty syndrome class):")
    print(f"{'Model':<25s}", end='')
    for c in NONEMPTY:
        print(f" {c:>14s}", end='')
    print()
    print("-" * 100)
    for label, r in all_results.items():
        print(f"{label:<25s}", end='')
        for c in NONEMPTY:
            print(f" {r['per_class'][c]['f1']:>14.3f}", end='')
        print()
    
    # Save report
    out_path = Path('results/syndrome_balanced_metrics.txt')
    with open(out_path, 'w') as f:
        f.write("Syndrome classification — balanced metrics\n")
        f.write(f"Non-empty classes (t-AVS excluded, 0 gold): {NONEMPTY}\n\n")
        f.write(f"{'Model':<25s} {'Overall':>10s} {'BalancedAcc':>13s} {'MacroF1':>10s} {'s-AVS Rec':>11s}\n")
        for label, r in all_results.items():
            f.write(f"{label:<25s} {r['overall_acc']:>10.3f} {r['balanced_acc']:>13.3f} "
                    f"{r['macro_f1']:>10.3f} {r['s_avs_recall']:>11.3f}\n")
        f.write("\nPer-class F1 (non-empty classes only):\n")
        f.write(f"{'Model':<25s}")
        for c in NONEMPTY:
            f.write(f" {c:>14s}")
        f.write("\n")
        for label, r in all_results.items():
            f.write(f"{label:<25s}")
            for c in NONEMPTY:
                f.write(f" {r['per_class'][c]['f1']:>14.3f}")
            f.write("\n")
    print(f"\nSaved to: {out_path}")


if __name__ == '__main__':
    main()
