#!/usr/bin/env python3
"""
verify_canonical_values.py
Compute true canonical values from raw prediction files to resolve
the R1/R4/R4b/R5 numeric conflicts in the manuscript.

Place this file at ~/research/dizziness-llm/ and run:
  cd ~/research/dizziness-llm
  python3 verify_canonical_values.py
"""

import json
import os
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path.home() / "research" / "dizziness-llm"
GOLD_PATH = DATA_DIR / "data" / "synthetic_v2_gold.jsonl"
RESULTS_DIR = DATA_DIR / "results"

CONFIGS = [
    ("MedGemma 4B 4-bit",   "pred_medgemma_4bit_v5_full.jsonl"),
    ("MedGemma 4B 8-bit",   "pred_medgemma_8bit_v5_full.jsonl"),
    ("MedGemma 4B bf16",    "pred_medgemma_bf16_v5_full.jsonl"),
    ("Gemma 3 12B 8-bit",   "pred_gemma3_12b_8bit_v5_full.jsonl"),
    ("Qwen 3 14B 8-bit",    "pred_qwen3_14b_8bit_v5_full.jsonl"),
    ("Llama 3.3 70B 4-bit", "pred_llama33_70b_4bit_v5_full.jsonl"),
]

GOLD_CLASSES_ORDER = ["t-EVS", "s-EVS", "t-AVS", "s-AVS", "CVS", "unclassifiable"]


def load_gold():
    g = {}
    with open(GOLD_PATH) as f:
        for line in f:
            r = json.loads(line)
            g[r["case_id"]] = r["gold_label"]["syndrome_category"]
    return g


def load_pred(path):
    p = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("predicted"):
                p[r["case_id"]] = r["predicted"].get("syndrome_category", "MISSING")
            else:
                p[r["case_id"]] = "MISSING"
    return p


def compute(gold, pred):
    """Return dict of metrics."""
    common = sorted(set(gold) & set(pred))
    n_total = len(common)
    n_correct = sum(1 for cid in common if pred[cid] == gold[cid])
    overall_acc = n_correct / n_total if n_total else 0.0

    # Per-class recall
    by_gold = defaultdict(lambda: {"total": 0, "correct": 0})
    for cid in common:
        g = gold[cid]
        by_gold[g]["total"] += 1
        if pred[cid] == g:
            by_gold[g]["correct"] += 1

    per_class_recall = {}
    for cls in GOLD_CLASSES_ORDER:
        d = by_gold[cls]
        if d["total"] > 0:
            per_class_recall[cls] = (d["correct"], d["total"],
                                      d["correct"] / d["total"])

    # Balanced accuracy (mean per-class recall, non-empty classes only)
    recalls = [v[2] for v in per_class_recall.values()]
    balanced_acc = sum(recalls) / len(recalls) if recalls else 0.0

    # Per-class precision and F1 for macro-F1
    by_pred = defaultdict(lambda: {"total": 0, "correct": 0})
    for cid in common:
        p = pred[cid]
        by_pred[p]["total"] += 1
        if pred[cid] == gold[cid]:
            by_pred[p]["correct"] += 1

    f1_per_class = []
    f1_breakdown = {}
    for cls in GOLD_CLASSES_ORDER:
        if cls not in per_class_recall:
            continue
        rec = per_class_recall[cls][2]
        prec_d = by_pred[cls]
        prec = prec_d["correct"] / prec_d["total"] if prec_d["total"] else 0.0
        if rec + prec == 0:
            f1 = 0.0
        else:
            f1 = 2 * rec * prec / (rec + prec)
        f1_per_class.append(f1)
        f1_breakdown[cls] = (prec, rec, f1)

    macro_f1 = sum(f1_per_class) / len(f1_per_class) if f1_per_class else 0.0

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "overall_acc": overall_acc,
        "per_class_recall": per_class_recall,
        "balanced_acc": balanced_acc,
        "macro_f1": macro_f1,
        "f1_breakdown": f1_breakdown,
    }


def main():
    if not GOLD_PATH.exists():
        print(f"ERROR: gold not found at {GOLD_PATH}")
        return
    if not RESULTS_DIR.exists():
        print(f"ERROR: results dir not found at {RESULTS_DIR}")
        return

    gold = load_gold()
    print(f"Loaded {len(gold)} gold labels.\n")
    print("=" * 80)
    print(f"{'Config':<22} {'OverallAcc':>11} {'BalancedAcc':>12} {'MacroF1':>9} {'sAVS recall':>13}")
    print("=" * 80)

    all_results = {}
    for label, fname in CONFIGS:
        path = RESULTS_DIR / fname
        if not path.exists():
            print(f"{label:<22}  [file not found: {fname}]")
            continue
        pred = load_pred(path)
        m = compute(gold, pred)
        all_results[label] = m

        savs = m["per_class_recall"].get("s-AVS", (0, 0, 0))
        savs_str = f"{savs[0]}/{savs[1]}={savs[2]:.4f}"
        print(f"{label:<22} {m['overall_acc']:>11.4f} "
              f"{m['balanced_acc']:>12.4f} {m['macro_f1']:>9.4f} {savs_str:>13}")

    # Detail Gemma + MedGemma 4-bit
    print("\n" + "=" * 80)
    print("DETAILED PER-CLASS RECALL (for resolving R1/R4/R4b/R5 conflicts)")
    print("=" * 80)
    for label in ["MedGemma 4B 4-bit", "Gemma 3 12B 8-bit"]:
        if label not in all_results:
            continue
        m = all_results[label]
        print(f"\n{label}:")
        print(f"  Overall syndrome accuracy: {m['n_correct']}/{m['n_total']} "
              f"= {m['overall_acc']:.4f}")
        print(f"  Balanced accuracy: {m['balanced_acc']:.4f}")
        print(f"  Macro-F1 (5 non-empty classes): {m['macro_f1']:.4f}")
        print(f"  Per-class recall:")
        for cls, (c, t, r) in m["per_class_recall"].items():
            print(f"    {cls:<16} {c}/{t} = {r:.4f}")
        print(f"  Per-class precision/recall/F1:")
        for cls, (p, r, f) in m["f1_breakdown"].items():
            print(f"    {cls:<16} P={p:.4f}  R={r:.4f}  F1={f:.4f}")

    # Cross-check with what's in the manuscript
    print("\n" + "=" * 80)
    print("CROSS-CHECK vs MANUSCRIPT VALUES (v014 assumptions)")
    print("=" * 80)
    if "Gemma 3 12B 8-bit" in all_results:
        m = all_results["Gemma 3 12B 8-bit"]
        savs = m["per_class_recall"].get("s-AVS", (0, 0, 0))
        print(f"Gemma 12B overall syndrome acc:")
        print(f"  R1 manuscript value: 0.944")
        print(f"  R4b (was 0.935, v014 set to) 0.944")
        print(f"  TRUE from raw data:  {m['overall_acc']:.4f}")
        print(f"")
        print(f"Gemma 12B s-AVS recall:")
        print(f"  R4 manuscript value: 1.000 (45/45)")
        print(f"  R4b (was 0.978, v014 set to) 1.000")
        print(f"  TRUE from raw data:  {savs[0]}/{savs[1]} = {savs[2]:.4f}")
        print(f"")
        print(f"Gemma 12B balanced accuracy:")
        print(f"  R4b manuscript value: 0.899")
        print(f"  TRUE from raw data:   {m['balanced_acc']:.4f}")
        print(f"")
        print(f"Gemma 12B macro-F1:")
        print(f"  R4b manuscript value: 0.919")
        print(f"  TRUE from raw data:   {m['macro_f1']:.4f}")

    if "MedGemma 4B 4-bit" in all_results:
        m = all_results["MedGemma 4B 4-bit"]
        savs = m["per_class_recall"].get("s-AVS", (0, 0, 0))
        print(f"\nMedGemma 4B 4-bit overall syndrome acc:")
        print(f"  R1 manuscript value: 0.885")
        print(f"  TRUE from raw data:  {m['overall_acc']:.4f}")
        print(f"")
        print(f"MedGemma 4B 4-bit s-AVS recall:")
        print(f"  R4b manuscript value: 0.711")
        print(f"  R5 manuscript value (was 0.911, v014 set to) 0.711")
        print(f"  TRUE from raw data:   {savs[0]}/{savs[1]} = {savs[2]:.4f}")
        print(f"")
        print(f"MedGemma 4B 4-bit balanced accuracy:")
        print(f"  R4b manuscript value: 0.909")
        print(f"  TRUE from raw data:   {m['balanced_acc']:.4f}")


if __name__ == "__main__":
    main()
