#!/usr/bin/env python3
"""
Macro definition sensitivity analysis.
Compares main macro to alternatives to defend composite-metric design.

Alternatives:
  A. Main:                   14 slots, mixed accuracy + F1, equal weight (default)
  B. 13 primary only:        Excludes syndrome_category
  C. Categorical only:       11 enum/tristate slots, accuracy only
  D. All-F1:                 14 slots, all converted to F1 (treat enum as multi-class F1)
"""
import json
from pathlib import Path
from collections import defaultdict

SCHEMA = {
    'onset': 'enum', 'onset_precision': 'enum', 'duration_per_episode': 'enum',
    'pattern': 'enum', 'trigger': 'enum', 'positional_provocation': 'enum',
    'auditory_hearing_loss': 'tristate', 'auditory_tinnitus': 'tristate',
    'auditory_fullness': 'tristate', 'migraine_features': 'list',
    'neuro_red_flags': 'list', 'nausea_vomiting': 'tristate',
    'vascular_rf': 'list', 'syndrome_category': 'enum',
}

CATEGORICAL = [s for s, t in SCHEMA.items() if t != 'list']
LIST_SLOTS = [s for s, t in SCHEMA.items() if t == 'list']
PRIMARY_13 = [s for s in SCHEMA if s != 'syndrome_category']

MODELS = [
    ('MedGemma 4B 4-bit',   'results/pred_medgemma_4bit_v5_full.jsonl'),
    ('MedGemma 4B 8-bit',   'results/pred_medgemma_8bit_v5_full.jsonl'),
    ('MedGemma 4B bf16',    'results/pred_medgemma_bf16_v5_full.jsonl'),
    ('Gemma 3 12B 8-bit',   'results/pred_gemma3_12b_8bit_v5_full.jsonl'),
    ('Qwen 3 14B 8-bit',    'results/pred_qwen3_14b_8bit_v5_full.jsonl'),
    ('Llama 3.3 70B 4-bit', 'results/pred_llama33_70b_4bit_v5_full.jsonl'),
]


def normalize(value, stype):
    if stype == 'tristate':
        if value is True: return 'true'
        if value is False: return 'false'
        return str(value)
    if stype == 'list':
        return frozenset(value or [])
    return str(value) if value is not None else 'None'


def slot_accuracy(preds, golds, slot):
    correct = total = 0
    for p, g in zip(preds, golds):
        if not p.get('predicted'):
            continue
        if slot in p['predicted'] and slot in g['gold_label']:
            if normalize(p['predicted'][slot], SCHEMA[slot]) == normalize(g['gold_label'][slot], SCHEMA[slot]):
                correct += 1
            total += 1
    return correct / total if total else 0


def slot_list_f1(preds, golds, slot):
    tp = fp = fn = 0
    for p, g in zip(preds, golds):
        if not p.get('predicted'):
            continue
        p_items = set(p['predicted'].get(slot, []) or [])
        g_items = set(g['gold_label'].get(slot, []) or [])
        tp += len(p_items & g_items)
        fp += len(p_items - g_items)
        fn += len(g_items - p_items)
    return (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0


def slot_macro_f1(preds, golds, slot):
    """Multi-class macro-F1 for enum/tristate slots."""
    # Collect all classes that appear in gold or pred
    classes = set()
    for p, g in zip(preds, golds):
        if not p.get('predicted'):
            continue
        if slot in g['gold_label']:
            classes.add(normalize(g['gold_label'][slot], SCHEMA[slot]))
        if slot in p['predicted']:
            classes.add(normalize(p['predicted'][slot], SCHEMA[slot]))
    
    f1_per_class = []
    for c in classes:
        tp = fp = fn = 0
        for p, g in zip(preds, golds):
            if not p.get('predicted'):
                continue
            if slot not in p['predicted'] or slot not in g['gold_label']:
                continue
            pv = normalize(p['predicted'][slot], SCHEMA[slot])
            gv = normalize(g['gold_label'][slot], SCHEMA[slot])
            if pv == c and gv == c: tp += 1
            elif pv == c and gv != c: fp += 1
            elif pv != c and gv == c: fn += 1
        if (2 * tp + fp + fn) > 0:
            f1_per_class.append((2 * tp) / (2 * tp + fp + fn))
        else:
            f1_per_class.append(0)
    return sum(f1_per_class) / len(f1_per_class) if f1_per_class else 0


def compute_variants(preds, golds):
    scores = {}
    for slot, stype in SCHEMA.items():
        if stype == 'list':
            scores[slot + '_F1'] = slot_list_f1(preds, golds, slot)
            scores[slot + '_macroF1'] = scores[slot + '_F1']  # same for list
        else:
            scores[slot + '_acc'] = slot_accuracy(preds, golds, slot)
            scores[slot + '_macroF1'] = slot_macro_f1(preds, golds, slot)
    
    # Variant A: Main (current)
    A = sum(scores[s + ('_F1' if SCHEMA[s] == 'list' else '_acc')] for s in SCHEMA) / 14
    # Variant B: 13 primary only (exclude syndrome_category)
    B = sum(scores[s + ('_F1' if SCHEMA[s] == 'list' else '_acc')] for s in PRIMARY_13) / 13
    # Variant C: Categorical only (11 slots)
    C = sum(scores[s + '_acc'] for s in CATEGORICAL) / len(CATEGORICAL)
    # Variant D: All-F1 (uniform metric)
    D = sum(scores[s + ('_F1' if SCHEMA[s] == 'list' else '_macroF1')] for s in SCHEMA) / 14
    
    return {'A_main': A, 'B_13primary': B, 'C_categorical': C, 'D_all_f1': D}


def main():
    with open('data/synthetic_v2_gold.jsonl') as f:
        gold_list = [json.loads(l) for l in f]
    g_by_id = {g['case_id']: g for g in gold_list}
    
    print("=" * 100)
    print("Macro Score — Sensitivity to Definition")
    print("=" * 100)
    print("Variants:")
    print("  A. Main      : 14 slots, mixed metric (acc for enum/tristate + F1 for list)")
    print("  B. 13 primary: Excludes syndrome_category (tests if syndrome inflates macro)")
    print("  C. Cat only  : 11 enum/tristate slots, accuracy only")
    print("  D. All-F1    : 14 slots, all uniformly converted to macro-F1")
    print()
    print(f"{'Model':<25s} {'A. Main':>10s} {'B. 13 prim':>12s} {'C. Cat only':>13s} {'D. All-F1':>11s}")
    print("-" * 100)
    
    all_results = {}
    for label, path in MODELS:
        if not Path(path).exists():
            print(f"WARNING: {path} not found")
            continue
        with open(path) as f:
            preds = [json.loads(l) for l in f]
        p_by_id = {p['case_id']: p for p in preds}
        common = sorted(set(p_by_id) & set(g_by_id))
        preds_aligned = [p_by_id[c] for c in common]
        golds_aligned = [g_by_id[c] for c in common]
        
        v = compute_variants(preds_aligned, golds_aligned)
        all_results[label] = v
        print(f"{label:<25s} {v['A_main']:>10.3f} {v['B_13primary']:>12.3f} "
              f"{v['C_categorical']:>13.3f} {v['D_all_f1']:>11.3f}")
    
    print("=" * 100)
    
    # Rank stability check
    print("\nModel ranking under each definition (best → worst):")
    for variant_key, variant_name in [
        ('A_main', 'A. Main'),
        ('B_13primary', 'B. 13 primary'),
        ('C_categorical', 'C. Cat only'),
        ('D_all_f1', 'D. All-F1'),
    ]:
        ranked = sorted(all_results.items(), key=lambda x: -x[1][variant_key])
        print(f"  {variant_name:<15s}: " + " > ".join(m[0].replace(' 8-bit', '8').replace(' 4-bit', '4').replace(' bf16', 'bf') for m in ranked))
    
    out_path = Path('results/macro_sensitivity.txt')
    with open(out_path, 'w') as f:
        f.write("Macro definition sensitivity analysis\n\n")
        f.write(f"{'Model':<25s} {'A.Main':>10s} {'B.13prim':>10s} {'C.CatOnly':>11s} {'D.AllF1':>9s}\n")
        for label, v in all_results.items():
            f.write(f"{label:<25s} {v['A_main']:>10.3f} {v['B_13primary']:>10.3f} "
                    f"{v['C_categorical']:>11.3f} {v['D_all_f1']:>9.3f}\n")
    print(f"\nSaved to: {out_path}")


if __name__ == '__main__':
    main()
