#!/usr/bin/env python3
"""
plot_confusion_matrices.py — Figure S6 — All 6 syndrome confusion matrices.

PATCH v3: Updated to v3 holdout (uses pred_*_v5_holdout.jsonl and synthetic_v3_holdout_gold.jsonl).
Preserves PATCH v2 strict-denominator __MISSING__ column to visualize predictions that
failed to emit syndrome_category. Under the strict-denominator scoring rule
(§2.6), these are counted as misclassifications, and visualizing them keeps
the figure consistent with Tables R1/R4/R4b/R5.

Reads per-model prediction files and the synthetic v2 gold labels, computes
the 6×7 syndrome_category confusion matrix per model (6 gold classes,
6 prediction classes + __MISSING__ column), and renders a 3-row × 2-col panel.

Outputs:
  figures/figure_s6_confusion_matrices.png
  figures/figure_s6_confusion_matrices.pdf
"""

import json
import sys
from pathlib import Path

print("Starting Figure S6 (confusion matrices, strict denominator)...",
      flush=True)

try:
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
except ImportError as e:
    print(f"ERROR: missing module - {e}", flush=True)
    print("Run: pip install matplotlib numpy", flush=True)
    sys.exit(1)


# Panel order: 3 rows x 2 cols, small-to-large within rows
MODELS = [
    ("A. MedGemma 4B 4-bit",   "results/pred_medgemma_4b_4bit_v5_holdout.jsonl"),
    ("B. MedGemma 4B 8-bit",   "results/pred_medgemma_4b_8bit_v5_holdout.jsonl"),
    ("C. MedGemma 4B bf16",    "results/pred_medgemma_4b_bf16_v5_holdout.jsonl"),
    ("D. Gemma 3 12B 8-bit",   "results/pred_gemma3_12b_8bit_v5_holdout.jsonl"),
    ("E. Qwen 3 14B 8-bit",    "results/pred_qwen3_14b_8bit_v5_holdout.jsonl"),
    ("F. Llama 3.3 70B 4-bit", "results/pred_llama33_70b_4bit_v5_holdout.jsonl"),
]

# Display order
ROW_CLASSES = ["t-EVS", "s-EVS", "t-AVS", "s-AVS", "CVS", "unclassifiable"]
COL_CLASSES = ROW_CLASSES + ["MISSING"]   # 7th column for strict denominator


def load_gold():
    g = {}
    with open("data/synthetic_v3_holdout_gold.jsonl") as f:
        for line in f:
            r = json.loads(line)
            g[r["case_id"]] = r["gold_label"]["syndrome_category"]
    return g


def load_pred(path):
    """Return dict case_id -> predicted syndrome string (or 'MISSING')."""
    p = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            pred = r.get("predicted") or {}
            if 'syndrome_category' in pred:
                p[r["case_id"]] = pred["syndrome_category"]
            else:
                # Strict-denominator scoring: missing prediction is recorded
                # as the special MISSING bucket.
                p[r["case_id"]] = "MISSING"
    return p


def build_cm(gold_by_id, pred_by_id, row_classes, col_classes):
    """Build a row_classes × col_classes confusion matrix.

    Rows are gold classes (6); columns are prediction classes (7, including
    MISSING). Predictions that are not in col_classes (invalid string values)
    are silently dropped — there were no such cases in this benchmark, but
    the build keeps the contract conservative.
    """
    row_idx = {c: i for i, c in enumerate(row_classes)}
    col_idx = {c: j for j, c in enumerate(col_classes)}
    cm = np.zeros((len(row_classes), len(col_classes)), dtype=int)

    common = sorted(set(gold_by_id) & set(pred_by_id))
    for cid in common:
        g = gold_by_id[cid]
        p = pred_by_id[cid]
        if g not in row_idx or p not in col_idx:
            continue
        cm[row_idx[g], col_idx[p]] += 1
    return cm


def plot_cm(ax, cm, row_classes, col_classes, title):
    n_rows = len(row_classes)
    n_cols = len(col_classes)

    cmap = LinearSegmentedColormap.from_list(
        "custom_green", ["#ffffff", "#a8d5b1", "#4d9961", "#1e5631"], N=256
    )

    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums_safe = np.where(row_sums == 0, 1, row_sums)
    cm_norm = cm / row_sums_safe

    ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    # Annotate cells
    for i in range(n_rows):
        for j in range(n_cols):
            count = cm[i, j]
            if count == 0:
                continue
            pct = cm_norm[i, j] * 100
            color = "white" if cm_norm[i, j] > 0.55 else "#222"
            ax.text(j, i, f"{count}",
                    ha="center", va="center",
                    fontsize=10, fontweight="bold", color=color)
            if pct >= 5:
                ax.text(j, i + 0.3, f"({pct:.0f}%)",
                        ha="center", va="center",
                        fontsize=7, color=color)

    # Axis ticks/labels
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(col_classes, fontsize=8, rotation=30, ha="right")
    ax.set_yticklabels(row_classes, fontsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=8)

    # Grid lines between cells
    ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", length=0)

    # Diagonal cells (correct predictions): only over the 6×6 sub-matrix
    for i in range(n_rows):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1,
                                    fill=False, edgecolor="#1e5631",
                                    linewidth=1.5, zorder=3))

    # MISSING column visual separator: thicker left border
    missing_col_idx = col_classes.index("MISSING")
    ax.axvline(missing_col_idx - 0.5, color="#888", linewidth=1.5,
               linestyle="-", zorder=3.5)
    # Light pink shade for the MISSING column to distinguish from the
    # 6 prediction-class columns
    ax.add_patch(plt.Rectangle(
        (missing_col_idx - 0.5, -0.5), 1, n_rows,
        facecolor="#fff0f0", alpha=0.45, zorder=0.5
    ))

    # t-AVS empty-by-design row overlay
    t_avs_idx = row_classes.index("t-AVS")
    ax.add_patch(plt.Rectangle(
        (-0.5, t_avs_idx - 0.5), n_cols, 1,
        facecolor="#f0f0f0", alpha=0.55, zorder=1,
        hatch="///", edgecolor="#bbb", linewidth=0.4
    ))


def main():
    gold_path = Path("data/synthetic_v3_holdout_gold.jsonl")
    if not gold_path.exists():
        print(f"ERROR: {gold_path} not found.", flush=True)
        print("Run this script from ~/research/dizziness-llm/", flush=True)
        sys.exit(1)

    gold_by_id = load_gold()
    print(f"Loaded {len(gold_by_id)} gold labels.", flush=True)

    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    plt.subplots_adjust(left=0.08, right=0.95, top=0.94, bottom=0.07,
                        wspace=0.30, hspace=0.42)

    found_any = False
    for ax, (title, path) in zip(axes.flatten(), MODELS):
        p_path = Path(path)
        if not p_path.exists():
            print(f"WARNING: {path} not found, skipping.", flush=True)
            ax.axis("off")
            ax.text(0.5, 0.5, f"{title}\n(file missing)",
                    ha="center", va="center", fontsize=11, color="#888")
            continue
        found_any = True
        pred_by_id = load_pred(p_path)
        cm = build_cm(gold_by_id, pred_by_id, ROW_CLASSES, COL_CLASSES)
        plot_cm(ax, cm, ROW_CLASSES, COL_CLASSES, title)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Gold", fontsize=9)

        # Per-panel diagnostic line: report missing count if any
        miss_total = int(cm[:, COL_CLASSES.index("MISSING")].sum())
        if miss_total > 0:
            ax.text(0.99, -0.16,
                    f"Strict-denominator missing predictions: "
                    f"{miss_total}/200 case(s)",
                    transform=ax.transAxes,
                    fontsize=8, ha="right", va="top", color="#a04040",
                    style="italic")

    if not found_any:
        print("ERROR: no prediction files found.", flush=True)
        sys.exit(1)

    fig.suptitle(
        "Figure S6. Syndrome classification confusion matrices for all six "
        "evaluated model–quantization configurations",
        fontsize=13, fontweight="bold", y=0.985
    )

    fig.text(
        0.5, 0.025,
        "Rows = gold syndrome class; columns = predicted class plus a MISSING "
        "column for predictions that did not emit syndrome_category. "
        "Diagonal cells (green outline) = correct predictions. Cells are "
        "row-normalized; counts shown with percentages for non-trivial entries. "
        "The pink-shaded MISSING column applies the strict-denominator scoring "
        "rule (§2.6) under which missing predictions are counted as "
        "misclassifications. The hatched t-AVS row is empty in gold by design "
        "(n = 0). Row supports (gold): t-EVS = 60, s-EVS = 60, t-AVS = 0, "
        "s-AVS = 45, CVS = 25, unclassifiable = 10.",
        ha="center", fontsize=8.5, color="#555", style="italic", wrap=True
    )

    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    for ext in ["png", "pdf"]:
        out_path = out_dir / f"figure_s6_confusion_matrices_v3.{ext}"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {out_path}", flush=True)
    plt.close()
    print("DONE.", flush=True)


if __name__ == "__main__":
    main()
