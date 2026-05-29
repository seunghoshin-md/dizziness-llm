#!/usr/bin/env python3
"""
build_supp_table_s1.py — Build Supplementary Table S1.

Reads ci_*.txt files (one per model) produced by bootstrap_ci.py and
emits two outputs:
  - results/supp_table_s1.csv      (machine-readable, for repository)
  - results/supp_table_s1.md       (human-readable Markdown table)
  - results/supp_table_s1_word.txt (tab-separated, easy to paste into Word)

Each cell contains point estimate and 95% CI: "0.832 [0.815, 0.848]".
"""

import re
import sys
from pathlib import Path


MODELS = [
    ("MedGemma 4B 4-bit",   "ci_medgemma_4bit_v5.txt"),
    ("MedGemma 4B 8-bit",   "ci_medgemma_8bit_v5.txt"),
    ("MedGemma 4B bf16",    "ci_medgemma_bf16_v5.txt"),
    ("Gemma 3 12B 8-bit",   "ci_gemma3_12b_8bit_v5.txt"),
    ("Qwen 3 14B 8-bit",    "ci_qwen3_14b_8bit_v5.txt"),
    ("Llama 3.3 70B 4-bit", "ci_llama33_70b_4bit_v5.txt"),
]

# Display order matches codebook v1
SLOTS = [
    "onset",
    "onset_precision",
    "duration_per_episode",
    "pattern",
    "trigger",
    "positional_provocation",
    "auditory_hearing_loss",
    "auditory_tinnitus",
    "auditory_fullness",
    "migraine_features",
    "neuro_red_flags",
    "nausea_vomiting",
    "vascular_rf",
    "syndrome_category",
    "macro",
]

# Slot type labels for the table
SLOT_TYPES = {
    "onset": "enum",
    "onset_precision": "enum",
    "duration_per_episode": "enum",
    "pattern": "enum",
    "trigger": "enum",
    "positional_provocation": "enum",
    "auditory_hearing_loss": "tristate",
    "auditory_tinnitus": "tristate",
    "auditory_fullness": "tristate",
    "migraine_features": "list (F1)",
    "neuro_red_flags": "list (F1)",
    "nausea_vomiting": "tristate",
    "vascular_rf": "list (F1)",
    "syndrome_category": "enum",
    "macro": "composite",
}


def parse_ci_file(path):
    """Extract {slot: (estimate, lo, hi)} for every slot in a ci_*.txt file."""
    out = {}
    text = open(path).read()
    for slot in SLOTS:
        # match: slot  est  [lo, hi]
        pat = rf'{re.escape(slot)}\s+([\d.]+)\s+\[([\d.]+),\s*([\d.]+)\]'
        m = re.search(pat, text)
        if m:
            out[slot] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    return out


def fmt_cell(est, lo, hi):
    return f"{est:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    results_dir = Path("results")
    if not results_dir.exists():
        print("ERROR: results/ directory not found.", flush=True)
        print("Run this script from ~/research/dizziness-llm/", flush=True)
        sys.exit(1)

    # Load all model CI data
    data = {}
    missing = []
    for label, fname in MODELS:
        p = results_dir / fname
        if not p.exists():
            missing.append(str(p))
            continue
        data[label] = parse_ci_file(p)
        print(f"Loaded: {p.name}  ({len(data[label])} slots)", flush=True)

    if missing:
        print(f"\nWARNING: missing files:", flush=True)
        for m in missing:
            print(f"  - {m}", flush=True)
        print("Continuing with available data...\n", flush=True)

    # ---------- CSV output ----------
    csv_path = results_dir / "supp_table_s1.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        # header
        header = ["Slot", "Type"] + [m[0] for m in MODELS]
        f.write(",".join(f'"{h}"' for h in header) + "\n")
        # one row per slot
        for slot in SLOTS:
            row = [slot, SLOT_TYPES[slot]]
            for label, _ in MODELS:
                if label in data and slot in data[label]:
                    est, lo, hi = data[label][slot]
                    row.append(fmt_cell(est, lo, hi))
                else:
                    row.append("—")
            f.write(",".join(f'"{c}"' for c in row) + "\n")
    print(f"\nSaved: {csv_path}", flush=True)

    # ---------- Markdown output ----------
    md_path = results_dir / "supp_table_s1.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Supplementary Table S1\n\n")
        f.write("Per-slot point estimates and 95% bootstrap confidence intervals "
                "for all six evaluated configurations on Synthetic v2 (n=200, "
                "1,000 resamples, seed=20260423). Format: `est [lo, hi]`.\n\n")
        # header
        cols = ["Slot", "Type"] + [m[0] for m in MODELS]
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for slot in SLOTS:
            row = [f"`{slot}`", SLOT_TYPES[slot]]
            for label, _ in MODELS:
                if label in data and slot in data[label]:
                    est, lo, hi = data[label][slot]
                    row.append(fmt_cell(est, lo, hi))
                else:
                    row.append("—")
            f.write("| " + " | ".join(row) + " |\n")
    print(f"Saved: {md_path}", flush=True)

    # ---------- Tab-separated for easy Word paste ----------
    word_path = results_dir / "supp_table_s1_word.txt"
    with open(word_path, "w", encoding="utf-8") as f:
        # header
        cols = ["Slot", "Type"] + [m[0] for m in MODELS]
        f.write("\t".join(cols) + "\n")
        for slot in SLOTS:
            row = [slot, SLOT_TYPES[slot]]
            for label, _ in MODELS:
                if label in data and slot in data[label]:
                    est, lo, hi = data[label][slot]
                    row.append(fmt_cell(est, lo, hi))
                else:
                    row.append("—")
            f.write("\t".join(row) + "\n")
    print(f"Saved: {word_path}", flush=True)
    print("\nTo paste into Word:", flush=True)
    print(f"  1. Open {word_path} in TextEdit", flush=True)
    print(f"  2. Select all (Cmd+A), Copy (Cmd+C)", flush=True)
    print(f"  3. In Word: Paste Special → Unformatted text", flush=True)
    print(f"  4. Select pasted content → Insert → Convert Text to Table", flush=True)
    print(f"     (separator: Tab)", flush=True)
    print("\nDONE.", flush=True)


if __name__ == "__main__":
    main()
