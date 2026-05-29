#!/usr/bin/env python3
"""
Bootstrap 95% CI for per-slot and overall metrics.
1000 resamples with replacement, percentile method.

PATCH (v2): Missing or unparseable predictions are counted as wrong answers
rather than excluded from the denominator. This matches evaluate_v2.py.

Usage:
  python code/bootstrap_ci_v2.py \
      --pred results/pred_gemma3_12b_8bit_v5_full.jsonl \
      --gold data/synthetic_v2_gold.jsonl \
      --n-bootstrap 1000 \
      --output results/ci_gemma3_12b_8bit_v5_v2.txt
"""

import argparse
import json
import random
from collections import defaultdict


SCHEMA = {
    'onset': {'type': 'enum'},
    'onset_precision': {'type': 'enum'},
    'duration_per_episode': {'type': 'enum'},
    'pattern': {'type': 'enum'},
    'trigger': {'type': 'enum'},
    'positional_provocation': {'type': 'enum'},
    'auditory_hearing_loss': {'type': 'tristate'},
    'auditory_tinnitus': {'type': 'tristate'},
    'auditory_fullness': {'type': 'tristate'},
    'migraine_features': {'type': 'list'},
    'neuro_red_flags': {'type': 'list'},
    'nausea_vomiting': {'type': 'tristate'},
    'vascular_rf': {'type': 'list'},
    'syndrome_category': {'type': 'enum'},
}


def normalize(value, slot_type):
    if slot_type == 'tristate':
        if value is True: return 'true'
        if value is False: return 'false'
        return str(value)
    if slot_type == 'list':
        if value is None: return frozenset()
        return frozenset(value)
    return str(value) if value is not None else 'None'


def compute_metrics(preds, golds):
    """Compute per-slot metric + macro for a given bootstrap sample.

    PATCH v2: missing predictions counted as wrong, not skipped.
    """
    out = {}

    for slot, spec in SCHEMA.items():
        if spec['type'] == 'list':
            tp = fp = fn = 0
            for p, g in zip(preds, golds):
                g_items = set(g['gold_label'].get(slot, []) or [])
                if not p.get('predicted'):
                    # Missing prediction: empty set; all gold items become FN
                    p_items = set()
                else:
                    p_items = set(p['predicted'].get(slot, []) or [])
                tp += len(p_items & g_items)
                fp += len(p_items - g_items)
                fn += len(g_items - p_items)
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
            out[slot] = f1
        else:
            correct = total = 0
            for p, g in zip(preds, golds):
                # If gold lacks this slot, legitimate skip
                if slot not in g['gold_label']:
                    continue
                total += 1
                # Missing prediction or missing slot → wrong
                if not p.get('predicted') or slot not in p['predicted']:
                    continue
                if normalize(p['predicted'][slot], spec['type']) == \
                   normalize(g['gold_label'][slot], spec['type']):
                    correct += 1
            out[slot] = correct / total if total > 0 else 0

    out['macro'] = sum(out[s] for s in SCHEMA) / 14
    return out


def bootstrap_ci(preds, golds, n_bootstrap=1000, alpha=0.05, seed=20260423):
    """Compute 95% bootstrap CI for each metric."""
    rng = random.Random(seed)
    n = len(preds)

    bootstrap_metrics = defaultdict(list)

    print(f"Running {n_bootstrap} bootstrap iterations...")
    for b in range(n_bootstrap):
        idx = [rng.randint(0, n - 1) for _ in range(n)]
        boot_preds = [preds[i] for i in idx]
        boot_golds = [golds[i] for i in idx]
        m = compute_metrics(boot_preds, boot_golds)
        for k, v in m.items():
            bootstrap_metrics[k].append(v)
        if (b + 1) % 100 == 0:
            print(f"  {b + 1}/{n_bootstrap}")

    ci = {}
    for k, vals in bootstrap_metrics.items():
        vals_sorted = sorted(vals)
        lo = vals_sorted[int(n_bootstrap * alpha / 2)]
        hi = vals_sorted[int(n_bootstrap * (1 - alpha / 2))]
        ci[k] = (lo, hi)

    return ci


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', required=True)
    p.add_argument('--gold', required=True)
    p.add_argument('--n-bootstrap', type=int, default=1000)
    p.add_argument('--output')
    p.add_argument('--label', help='Model label for output')
    args = p.parse_args()

    with open(args.pred) as f:
        preds = [json.loads(l) for l in f]
    with open(args.gold) as f:
        golds = [json.loads(l) for l in f]

    g_by_id = {g['case_id']: g for g in golds}
    aligned_p = []
    aligned_g = []
    for p_case in preds:
        if p_case['case_id'] in g_by_id:
            aligned_p.append(p_case)
            aligned_g.append(g_by_id[p_case['case_id']])

    point = compute_metrics(aligned_p, aligned_g)
    ci = bootstrap_ci(aligned_p, aligned_g, n_bootstrap=args.n_bootstrap)

    lines = []
    lines.append("=" * 80)
    lines.append(f"Bootstrap 95% CI ({args.n_bootstrap} iterations, seed=20260423)")
    lines.append(f"Scoring rule (v2): missing predictions counted as wrong")
    lines.append(f"Predictions: {args.pred}")
    lines.append(f"Aligned cases: {len(aligned_p)}")
    if args.label:
        lines.append(f"Model: {args.label}")
    lines.append("=" * 80)
    lines.append(f"{'Slot':<30s} {'Estimate':>10s} {'95% CI':>22s}")
    lines.append("-" * 80)

    for slot in list(SCHEMA.keys()) + ['macro']:
        est = point[slot]
        lo, hi = ci[slot]
        ci_str = f"[{lo:.3f}, {hi:.3f}]"
        marker = ""
        if slot == 'syndrome_category':
            marker = " ★"
        if slot == 'macro':
            marker = " ★★"
        lines.append(f"{slot:<30s} {est:>10.3f} {ci_str:>22s}{marker}")

    lines.append("=" * 80)

    report = "\n".join(lines)
    print(report)

    if args.output:
        with open(args.output, 'w') as f:
            f.write(report)
        print(f"\nSaved to: {args.output}")


if __name__ == '__main__':
    main()
