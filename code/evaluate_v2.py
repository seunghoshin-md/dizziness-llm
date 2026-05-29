#!/usr/bin/env python3
"""
evaluate.py — Compare LLM predictions against gold labels

PATCH (v2): Missing or unparseable predictions are now counted as
misclassifications (wrong answers) rather than excluded from the denominator.
This unifies the per-slot denominator to the full aligned-case count for all
configurations, eliminating model-specific denominator variation that arose
when a model failed to emit a particular slot.

Concretely:
  - If gold has no value for a slot, the case is skipped for that slot (legitimate).
  - If gold has a value but prediction is None or missing the slot, the case is
    counted in `total` and marked incorrect (and recorded in confusion as
    g_val -> "__MISSING__" for enum/tristate slots).
  - For list slots, a missing prediction is treated as an empty set: every gold
    item becomes a false negative.

Usage:
  python code/evaluate.py \
      --pred results/pred_medgemma_4bit_full.jsonl \
      --gold data/synthetic_v2_gold.jsonl \
      --report results/eval_medgemma_4bit_report.txt
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


SCHEMA = {
    'onset': {'type': 'enum', 'values': ['acute', 'subacute', 'chronic', 'not_mentioned']},
    'onset_precision': {'type': 'enum', 'values': ['exact_date', 'approximate', 'vague', 'not_mentioned']},
    'duration_per_episode': {'type': 'enum', 'values': ['seconds', 'minutes', 'hours', 'days', 'continuous', 'not_mentioned']},
    'pattern': {'type': 'enum', 'values': ['episodic', 'persistent', 'chronic', 'not_mentioned']},
    'trigger': {'type': 'enum', 'values': ['positional', 'spontaneous', 'Valsalva', 'visual', 'mixed', 'none', 'not_mentioned']},
    'positional_provocation': {'type': 'enum', 'values': ['none', 'aggravation', 'pure', 'not_mentioned']},
    'auditory_hearing_loss': {'type': 'tristate'},
    'auditory_tinnitus': {'type': 'tristate'},
    'auditory_fullness': {'type': 'tristate'},
    'migraine_features': {'type': 'list', 'values': ['headache', 'photophobia', 'phonophobia', 'aura']},
    'neuro_red_flags': {'type': 'list', 'values': ['diplopia', 'dysarthria', 'dysphagia', 'weakness', 'numbness', 'severe_HA', 'neck_pain']},
    'nausea_vomiting': {'type': 'tristate'},
    'vascular_rf': {'type': 'list', 'values': ['HTN', 'DM', 'AF', 'smoking', 'prior_stroke', 'hyperlipidemia']},
    'syndrome_category': {'type': 'enum', 'values': ['t-EVS', 's-EVS', 't-AVS', 's-AVS', 'CVS', 'unclassifiable']},
}


def normalize(value, slot_type):
    """Normalize value for comparison."""
    if slot_type == 'tristate':
        if value is True: return 'true'
        if value is False: return 'false'
        return str(value)
    if slot_type == 'list':
        if value is None: return frozenset()
        return frozenset(value)
    return str(value) if value is not None else 'None'


def compute_per_slot_accuracy(preds, golds):
    """For each slot, compute exact match accuracy and details.

    PATCH v2: Missing predictions are counted as wrong (not skipped).
    A prediction is 'missing' if predicted is None or the slot key is absent.
    Such cases are added to `total`, not added to `correct`, and recorded as
    '__MISSING__' in the confusion matrix (for non-list slots).
    """
    results = {}
    for slot, spec in SCHEMA.items():
        total = 0
        correct = 0
        confusion = defaultdict(lambda: defaultdict(int))

        for p_case, g_case in zip(preds, golds):
            # If gold lacks this slot we cannot grade — legitimate skip.
            if slot not in g_case['gold_label']:
                continue

            g_val = normalize(g_case['gold_label'][slot], spec['type'])

            # Missing prediction → count as wrong answer.
            if p_case['predicted'] is None or slot not in p_case['predicted']:
                total += 1
                if spec['type'] != 'list':
                    confusion[g_val]['__MISSING__'] += 1
                # `correct` stays at current value (i.e., this case is wrong).
                continue

            p_val = normalize(p_case['predicted'][slot], spec['type'])

            total += 1
            if p_val == g_val:
                correct += 1

            if spec['type'] != 'list':
                confusion[g_val][p_val] += 1

        acc = correct / total if total > 0 else 0.0
        results[slot] = {
            'accuracy': acc,
            'correct': correct,
            'total': total,
            'type': spec['type'],
            'confusion': dict(confusion) if spec['type'] != 'list' else None,
        }
    return results


def list_overlap_f1(preds, golds, slot):
    """For list slots, compute item-level micro-F1 (set overlap).

    PATCH v2: Missing predictions are treated as empty sets, so every gold
    item is a false negative (preserving the 200-case denominator behavior).
    """
    tp = fp = fn = 0
    for p_case, g_case in zip(preds, golds):
        g_items = set(g_case['gold_label'].get(slot, []) or [])
        if p_case['predicted'] is None:
            p_items = set()
        else:
            p_items = set(p_case['predicted'].get(slot, []) or [])
        tp += len(p_items & g_items)
        fp += len(p_items - g_items)
        fn += len(g_items - p_items)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn}


def confusion_matrix_str(confusion, values):
    """Format confusion matrix as readable string."""
    all_vals = set(values)
    for g, row in confusion.items():
        all_vals.add(g)
        for p in row:
            all_vals.add(p)
    ordered = [v for v in values if v in all_vals]
    extras = sorted(all_vals - set(values))
    ordered.extend(extras)

    lines = []
    header = "  Gold \\ Pred  " + "  ".join(f"{v[:10]:>10s}" for v in ordered)
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for g in ordered:
        row = confusion.get(g, {})
        cells = "  ".join(f"{row.get(p, 0):>10d}" for p in ordered)
        lines.append(f"  {g[:12]:<12s}  {cells}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', required=True, help='Predictions JSONL')
    p.add_argument('--gold', required=True, help='Gold labels JSONL')
    p.add_argument('--report', help='Output text report')
    args = p.parse_args()

    with open(args.pred) as f:
        preds = [json.loads(l) for l in f]
    with open(args.gold) as f:
        golds = [json.loads(l) for l in f]

    g_by_id = {g['case_id']: g for g in golds}
    aligned_preds = []
    aligned_golds = []
    for p_case in preds:
        if p_case['case_id'] in g_by_id:
            aligned_preds.append(p_case)
            aligned_golds.append(g_by_id[p_case['case_id']])

    n = len(aligned_preds)

    lines = []
    lines.append("=" * 75)
    lines.append(f"Evaluation Report (v2 — strict denominator)")
    lines.append("=" * 75)
    lines.append(f"Predictions: {args.pred}")
    lines.append(f"Gold:        {args.gold}")
    lines.append(f"Aligned cases: {n}")
    lines.append(f"Scoring rule: missing or unparseable predictions counted as wrong")
    lines.append("")

    parse_errors = sum(1 for p in aligned_preds if p['parse_error'])
    lines.append(f"Parse errors: {parse_errors}/{n} ({100*parse_errors/n:.1f}%)")

    # Also count cases with missing syndrome slot
    missing_syndrome = sum(
        1 for p in aligned_preds
        if p['predicted'] is None or 'syndrome_category' not in p.get('predicted', {})
    )
    lines.append(f"Missing syndrome_category in predicted: {missing_syndrome}/{n}")
    lines.append("")

    accuracy_results = compute_per_slot_accuracy(aligned_preds, aligned_golds)

    lines.append("=" * 75)
    lines.append("Per-slot Performance")
    lines.append("=" * 75)
    lines.append(f"  {'Slot':<28s} {'Type':<10s} {'Accuracy':>12s} {'Correct/Total':>16s}")
    lines.append("  " + "-" * 70)

    accs = []
    for slot, spec in SCHEMA.items():
        r = accuracy_results[slot]
        if spec['type'] == 'list':
            f1_data = list_overlap_f1(aligned_preds, aligned_golds, slot)
            lines.append(f"  {slot:<28s} {spec['type']:<10s} "
                         f"F1={f1_data['f1']:.3f}    "
                         f"  P={f1_data['precision']:.3f} R={f1_data['recall']:.3f}")
            accs.append(f1_data['f1'])
        else:
            acc = r['accuracy']
            lines.append(f"  {slot:<28s} {spec['type']:<10s} "
                         f"{acc:>10.3f}  {r['correct']:>5d}/{r['total']:<5d}")
            accs.append(acc)

    macro_score = sum(accs) / len(accs) if accs else 0.0
    lines.append("  " + "-" * 70)
    lines.append(f"  {'MACRO score (mean)':<28s} {'':<10s} {macro_score:>10.3f}")
    lines.append("")

    lines.append("=" * 75)
    lines.append("Syndrome Category Confusion Matrix")
    lines.append("=" * 75)
    lines.append(confusion_matrix_str(
        accuracy_results['syndrome_category']['confusion'],
        SCHEMA['syndrome_category']['values']
    ))
    lines.append("")

    if golds and 'actual_cmb' in golds[0]:
        lines.append("=" * 75)
        lines.append("Performance by Code-Mix Burden (CMB) Stratum")
        lines.append("=" * 75)

        for cmb in ['Low', 'Medium', 'High']:
            cmb_idx = [i for i, g in enumerate(aligned_golds) if g.get('actual_cmb') == cmb]
            if not cmb_idx:
                continue

            sub_preds = [aligned_preds[i] for i in cmb_idx]
            sub_golds = [aligned_golds[i] for i in cmb_idx]
            sub_acc = compute_per_slot_accuracy(sub_preds, sub_golds)

            sub_accs = []
            for slot, spec in SCHEMA.items():
                if spec['type'] == 'list':
                    f1_data = list_overlap_f1(sub_preds, sub_golds, slot)
                    sub_accs.append(f1_data['f1'])
                else:
                    sub_accs.append(sub_acc[slot]['accuracy'])
            macro = sum(sub_accs) / len(sub_accs)
            syn_acc = sub_acc['syndrome_category']['accuracy']

            lines.append(f"  CMB = {cmb:<8s} (n={len(cmb_idx)}):  "
                         f"Macro={macro:.3f}, Syndrome acc={syn_acc:.3f}")
        lines.append("")

    lines.append("=" * 75)
    lines.append("Per-Syndrome Recall (Gold-stratified)")
    lines.append("=" * 75)

    syn_groups = defaultdict(list)
    for i, g in enumerate(aligned_golds):
        syn = g['gold_label'].get('syndrome_category', 'unknown')
        syn_groups[syn].append(i)

    for syn in SCHEMA['syndrome_category']['values']:
        idx = syn_groups.get(syn, [])
        if not idx:
            continue
        sub_preds = [aligned_preds[i] for i in idx]
        sub_golds = [aligned_golds[i] for i in idx]
        sub_acc = compute_per_slot_accuracy(sub_preds, sub_golds)
        syn_acc = sub_acc['syndrome_category']['accuracy']
        sub_accs = []
        for slot, spec in SCHEMA.items():
            if spec['type'] == 'list':
                f1_data = list_overlap_f1(sub_preds, sub_golds, slot)
                sub_accs.append(f1_data['f1'])
            else:
                sub_accs.append(sub_acc[slot]['accuracy'])
        macro = sum(sub_accs) / len(sub_accs)
        lines.append(f"  {syn:<20s} (n={len(idx):>3d}):  "
                     f"Macro={macro:.3f}, Syndrome correct={syn_acc:.3f}  "
                     f"({sub_acc['syndrome_category']['correct']}/{sub_acc['syndrome_category']['total']})")

    lines.append("")
    lines.append("=" * 75)

    report = "\n".join(lines)
    print(report)

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\nReport saved to: {args.report}")


if __name__ == '__main__':
    main()
