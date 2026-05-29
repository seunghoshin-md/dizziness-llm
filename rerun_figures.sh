#!/bin/bash
# rerun_figures.sh — Re-generate Figure 3, 4, 5, S6 with strict-denominator
# (v2) values for Gemma 3 12B 8-bit. Other models are unchanged.
#
# Usage (from ~/research/dizziness-llm):
#   bash rerun_figures.sh
#
# Requires:
#   - code/plot_forest.py            (UNCHANGED — reads ci_*.txt)
#   - code/plot_cmb.py               (PATCHED — Gemma Low values updated)
#   - code/plot_pareto.py            (PATCHED — Gemma macro/syndrome updated)
#   - code/plot_confusion_matrices.py (UNCHANGED — reads pred jsonl directly)
#   - results/ci_gemma3_12b_8bit_v5_v2.txt  (new bootstrap CI for Gemma)

set -e
cd "$(dirname "$0")"

echo "===================================================="
echo "Re-generating figures with strict-denominator values"
echo "===================================================="

# Step 1: Overwrite Gemma's ci file with the v2 version so plot_forest reads
# the strict-denominator values. Keep a backup first.
if [ -f results/ci_gemma3_12b_8bit_v5_v2.txt ]; then
    echo ""
    echo "Step 1: Updating Gemma ci file..."
    cp results/ci_gemma3_12b_8bit_v5.txt results/ci_gemma3_12b_8bit_v5_old_backup.txt
    cp results/ci_gemma3_12b_8bit_v5_v2.txt results/ci_gemma3_12b_8bit_v5.txt
    echo "  ci_gemma3_12b_8bit_v5.txt <- v2 (old saved as _old_backup.txt)"
else
    echo "WARN: ci_gemma3_12b_8bit_v5_v2.txt not found — skipping Step 1"
    echo "  Make sure to run bootstrap_ci_v2.py for Gemma first"
fi

echo ""
echo "Step 2: Regenerating Figure 3 (forest plot)..."
python3 code/plot_forest.py

echo ""
echo "Step 3: Regenerating Figure 4 (CMB stratified)..."
python3 code/plot_cmb.py

echo ""
echo "Step 4: Regenerating Figure 5 (Pareto)..."
python3 code/plot_pareto.py

echo ""
echo "Step 5: Regenerating Figure S6 (confusion matrices)..."
python3 code/plot_confusion_matrices.py

echo ""
echo "===================================================="
echo "Done. Updated figures:"
echo "  figures/figure3_forest.{png,pdf}"
echo "  figures/figure4_cmb.{png,pdf}"
echo "  figures/figure5_pareto.{png,pdf}"
echo "  figures/figure_s5_confusion_matrices.{png,pdf}"
echo "                ^^"
echo "  (note: this file is referenced as 'Figure S6' in the main manuscript;"
echo "   the filename inside plot_confusion_matrices.py is figure_s5_*)"
echo "===================================================="
