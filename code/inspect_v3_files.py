"""Inspect v3 input CSV and per-case result file structure.

Run this FIRST to identify the correct column names before computing
Spearman correlations. Copy the printed output and send it back.

Usage:
    cd ~/research/dizziness-llm
    python3 code/inspect_v3_files.py
"""
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------
# 1) Inspect v3 input file
# ---------------------------------------------------------------------
v3_input_path = 'data/synthetic_v3_holdout_input.csv'
print(f"=== {v3_input_path} ===")
try:
    v3_in = pd.read_csv(v3_input_path)
    print(f"Shape: {v3_in.shape}")
    print(f"Columns: {list(v3_in.columns)}")
    print(f"First row:")
    print(v3_in.iloc[0])
    print()
except FileNotFoundError:
    print(f"NOT FOUND: {v3_input_path}")
    print("Looking in data/ for similar files:")
    for p in Path('data').glob('*v3*'):
        print(f"  {p}")
    print()

# ---------------------------------------------------------------------
# 2) Inspect per-case result files
# ---------------------------------------------------------------------
print("=== results/ — per-case files for v3 ===")
results_dir = Path('results')
per_case_candidates = list(results_dir.glob('per_case_*v3*')) + \
                      list(results_dir.glob('per_case_*holdout*')) + \
                      list(results_dir.glob('*per_case*'))

if per_case_candidates:
    # Show structure of the first one
    sample = per_case_candidates[0]
    print(f"Sample file: {sample}")
    df = pd.read_csv(sample)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  First row:")
    print(df.iloc[0])
    print()
    print(f"All matching files ({len(per_case_candidates)}):")
    for p in sorted(per_case_candidates):
        print(f"  {p}")
else:
    print("No per_case_*v3* or per_case_*holdout* files found.")
    print("Listing all files in results/:")
    for p in sorted(results_dir.iterdir()):
        print(f"  {p.name}")

# ---------------------------------------------------------------------
# 3) Inspect raw prediction file (jsonl) — to see if per-case scoring
#    was done elsewhere
# ---------------------------------------------------------------------
print()
print("=== results/ — raw prediction jsonl files for v3 ===")
pred_candidates = list(results_dir.glob('pred_*v5_holdout*')) + \
                  list(results_dir.glob('pred_*v3*'))
for p in sorted(pred_candidates):
    print(f"  {p}")
