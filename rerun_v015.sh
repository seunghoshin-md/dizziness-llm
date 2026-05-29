#!/bin/bash
# rerun_v015.sh — Re-evaluate all 6 configurations with the strict-denominator
# evaluate.py (v2). Generates *_v2.txt reports alongside the existing v5 reports,
# then prints a side-by-side comparison for the key conflicted values.
#
# Usage (from ~/research/dizziness-llm):
#   bash rerun_v015.sh
#
# Assumes:
#   - code/evaluate_v2.py is the patched evaluator (saved alongside evaluate.py)
#   - data/synthetic_v2_gold.jsonl exists
#   - results/pred_*_v5_full.jsonl exist for all 6 configurations

set -e
cd "$(dirname "$0")"

EVAL=code/evaluate_v2.py
GOLD=data/synthetic_v2_gold.jsonl

if [ ! -f "$EVAL" ]; then
  echo "ERROR: $EVAL not found. Place evaluate_v2.py at code/evaluate_v2.py first."
  exit 1
fi

declare -a CONFIGS=(
  "medgemma_4bit_v5"
  "medgemma_8bit_v5"
  "medgemma_bf16_v5"
  "gemma3_12b_8bit_v5"
  "qwen3_14b_8bit_v5"
  "llama33_70b_4bit_v5"
)

echo "================================================================"
echo "Re-evaluating 6 configurations with strict denominator (200)"
echo "================================================================"

for cfg in "${CONFIGS[@]}"; do
  PRED=results/pred_${cfg}_full.jsonl
  OUT=results/eval_${cfg}_v2_report.txt

  if [ ! -f "$PRED" ]; then
    echo "  [skip] $PRED not found"
    continue
  fi

  echo ""
  echo "--- Evaluating: $cfg ---"
  python3 "$EVAL" --pred "$PRED" --gold "$GOLD" --report "$OUT" > /dev/null
  echo "  → $OUT"
done

echo ""
echo "================================================================"
echo "DIFF SUMMARY — syndrome_category accuracy and s-AVS recall"
echo "================================================================"
echo ""
printf "%-22s %-22s %-22s\n" "Configuration" "v1 (old) syndrome_acc" "v2 (new) syndrome_acc"
echo "----------------------------------------------------------------"

for cfg in "${CONFIGS[@]}"; do
  OLD=results/eval_${cfg}_report.txt
  NEW=results/eval_${cfg}_v2_report.txt

  if [ ! -f "$OLD" ] || [ ! -f "$NEW" ]; then
    continue
  fi

  OLD_ACC=$(grep -E "syndrome_category " "$OLD" | head -1 | awk '{print $(NF-1)}')
  NEW_ACC=$(grep -E "syndrome_category " "$NEW" | head -1 | awk '{print $(NF-1)}')
  OLD_DEN=$(grep -E "syndrome_category " "$OLD" | head -1 | awk '{print $NF}')
  NEW_DEN=$(grep -E "syndrome_category " "$NEW" | head -1 | awk '{print $NF}')

  printf "%-22s %-22s %-22s\n" "$cfg" "${OLD_ACC} (${OLD_DEN})" "${NEW_ACC} (${NEW_DEN})"
done

echo ""
echo "----------------------------------------------------------------"
echo "Per-syndrome recall comparison (s-AVS):"
echo "----------------------------------------------------------------"
printf "%-22s %-22s %-22s\n" "Configuration" "v1 s-AVS recall" "v2 s-AVS recall"

for cfg in "${CONFIGS[@]}"; do
  OLD=results/eval_${cfg}_report.txt
  NEW=results/eval_${cfg}_v2_report.txt

  if [ ! -f "$OLD" ] || [ ! -f "$NEW" ]; then
    continue
  fi

  OLD_SAVS=$(grep "s-AVS " "$OLD" | grep "Syndrome correct" | head -1 | grep -oE "Syndrome correct=[0-9.]+")
  NEW_SAVS=$(grep "s-AVS " "$NEW" | grep "Syndrome correct" | head -1 | grep -oE "Syndrome correct=[0-9.]+")

  printf "%-22s %-22s %-22s\n" "$cfg" "$OLD_SAVS" "$NEW_SAVS"
done

echo ""
echo "================================================================"
echo "Done. Review results/eval_*_v2_report.txt for full numbers."
echo "================================================================"
echo ""
echo "Next steps:"
echo "  1. Send these v2 reports to Claude for v015 manuscript update"
echo "  2. Re-run bootstrap CIs:"
echo "       python3 code/bootstrap_ci.py [args]   # for affected configs"
echo "  3. Re-run paired bootstrap:"
echo "       python3 code/paired_bootstrap.py [args]"
