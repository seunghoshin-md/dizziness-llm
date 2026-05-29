#!/usr/bin/env python3
"""
Paired bootstrap difference CI for model comparisons (PATCH v2).
Uses the SAME case-id resampling for both models to preserve pairing.

PATCH v2: missing predictions counted as wrong (strict denominator) to match
evaluate_v2.py and bootstrap_ci_v2.py.

Usage:
  python code/paired_bootstrap.py \
      --pred-a results/pred_qwen3_14b_8bit_v5_full.jsonl \
      --pred-b results/pred_llama33_70b_4bit_v5_full.jsonl \
      --gold data/synthetic_v2_gold.jsonl \
      --label-a "Qwen 3 14B 8-bit" \
      --label-b "Llama 3.3 70B 4-bit" \
      --output results/paired_qwen_vs_llama.txt
"""
import argparse
import json
import random
from collections import defaultdict


SCHEMA = {
    'onset': 'enum', 'onset_precision': 'enum', 'duration_per_episode': 'enum',
    'pattern': 'enum', 'trigger': 'enum', 'positional_provocation': 'enum',
    'auditory_hearing_loss': 'tristate', 'auditory_tinnitus': 'tristate',
    'auditory_fullness': 'tristate', 'migraine_features': 'list',
    'neuro_red_flags': 'list', 'nausea_vomiting': 'tristate',
    'vascular_rf': 'list', 'syndrome_category': 'enum',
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
    """Compute per-slot accuracy/F1 and macro for a sample.

    PATCH v2: missing or unparseable predictions counted as wrong, not skipped.
    Matches the strict-denominator scoring used in evaluate_v2.py and
    bootstrap_ci_v2.py.
    """
    out = {}
    for slot, stype in SCHEMA.items():
        if stype == 'list':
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
            out[slot] = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        else:
            correct = total = 0
            for p, g in zip(preds, golds):
                # If gold lacks this slot, legitimate skip
                if slot not in g['gold_label']:
                    continue
                total += 1
                # Missing prediction or missing slot -> wrong (do not increment correct)
                if not p.get('predicted') or slot not in p['predicted']:
                    continue
                if normalize(p['predicted'][slot], stype) == \
                   normalize(g['gold_label'][slot], stype):
                    correct += 1
            out[slot] = correct / total if total > 0 else 0
    out['macro'] = sum(out[s] for s in SCHEMA) / 14
    return out


def paired_bootstrap_difference(preds_a, golds_a, preds_b, golds_b,
                                n_bootstrap=1000, alpha=0.05, seed=20260423):
    """
    Paired bootstrap: resample case indices once, apply to both models.
    Returns: dict of {metric: {est_diff, ci_low, ci_high, p_a_better}}
    """
    rng = random.Random(seed)
    n = len(preds_a)
    
    diffs = defaultdict(list)
    print(f"Running {n_bootstrap} paired bootstrap iterations (preserving case-id pairing)...")
    
    for b in range(n_bootstrap):
        idx = [rng.randint(0, n - 1) for _ in range(n)]
        sample_a_preds = [preds_a[i] for i in idx]
        sample_a_golds = [golds_a[i] for i in idx]
        sample_b_preds = [preds_b[i] for i in idx]
        sample_b_golds = [golds_b[i] for i in idx]
        
        m_a = compute_metrics(sample_a_preds, sample_a_golds)
        m_b = compute_metrics(sample_b_preds, sample_b_golds)
        
        for slot in m_a:
            diffs[slot].append(m_a[slot] - m_b[slot])
        
        if (b + 1) % 200 == 0:
            print(f"  {b + 1}/{n_bootstrap}")
    
    # Compute CI and p-value for each metric
    results = {}
    for slot, vals in diffs.items():
        vals_sorted = sorted(vals)
        lo = vals_sorted[int(n_bootstrap * alpha / 2)]
        hi = vals_sorted[int(n_bootstrap * (1 - alpha / 2))]
        # Point estimate from original (not bootstrap mean)
        m_a_orig = compute_metrics(preds_a, golds_a)
        m_b_orig = compute_metrics(preds_b, golds_b)
        est = m_a_orig[slot] - m_b_orig[slot]
        # Proportion of bootstrap reps where A > B
        p_a_better = sum(1 for v in vals if v > 0) / len(vals)
        results[slot] = {'est': est, 'lo': lo, 'hi': hi, 'p_a_better': p_a_better}
    
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred-a', required=True)
    p.add_argument('--pred-b', required=True)
    p.add_argument('--gold', required=True)
    p.add_argument('--label-a', default='Model A')
    p.add_argument('--label-b', default='Model B')
    p.add_argument('--n-bootstrap', type=int, default=1000)
    p.add_argument('--output')
    args = p.parse_args()
    
    with open(args.pred_a) as f:
        preds_a_all = [json.loads(l) for l in f]
    with open(args.pred_b) as f:
        preds_b_all = [json.loads(l) for l in f]
    with open(args.gold) as f:
        golds = [json.loads(l) for l in f]
    g_by_id = {g['case_id']: g for g in golds}
    
    # Align by case_id intersection
    a_by_id = {p['case_id']: p for p in preds_a_all}
    b_by_id = {p['case_id']: p for p in preds_b_all}
    common_ids = sorted(set(a_by_id) & set(b_by_id) & set(g_by_id))
    
    preds_a = [a_by_id[c] for c in common_ids]
    preds_b = [b_by_id[c] for c in common_ids]
    golds_aligned = [g_by_id[c] for c in common_ids]
    
    print(f"Aligned cases: {len(common_ids)}")
    print(f"Model A: {args.label_a}")
    print(f"Model B: {args.label_b}")
    print()
    
    results = paired_bootstrap_difference(preds_a, golds_aligned, preds_b, golds_aligned,
                                          n_bootstrap=args.n_bootstrap)
    
    # Report
    lines = []
    lines.append("=" * 90)
    lines.append(f"Paired Bootstrap Difference (v2 strict denominator): {args.label_a} − {args.label_b}")
    lines.append(f"n={len(common_ids)}, {args.n_bootstrap} iterations, seed=20260423")
    lines.append("=" * 90)
    lines.append(f"{'Slot':<30s} {'Δ (A − B)':>12s} {'95% CI':>22s} {'P(A > B)':>12s}  Verdict")
    lines.append("-" * 90)
    
    for slot in list(SCHEMA.keys()) + ['macro']:
        r = results[slot]
        ci_str = f"[{r['lo']:+.3f}, {r['hi']:+.3f}]"
        # Verdict: A better with CI not crossing 0
        if r['lo'] > 0:
            verdict = "★ A better (CI > 0)"
        elif r['hi'] < 0:
            verdict = "★ B better (CI < 0)"
        else:
            verdict = "  inconclusive"
        lines.append(f"{slot:<30s} {r['est']:>+12.3f} {ci_str:>22s} {r['p_a_better']:>11.3f}  {verdict}")
    
    lines.append("=" * 90)
    lines.append(f"Verdict legend: ★ = 95% paired bootstrap CI does not cross zero")
    
    report = "\n".join(lines)
    print(report)
    
    if args.output:
        with open(args.output, 'w') as f:
            f.write(report)
        print(f"\nSaved to: {args.output}")


if __name__ == '__main__':
    main()
