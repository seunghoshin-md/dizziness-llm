#!/usr/bin/env python3
"""Figure 5: Cost-accuracy Pareto frontier.

Refined v3 figure for manuscript submission:
- removes top/bottom figure notes
- reduces bubble scale so memory is a secondary visual cue
- uses transparency to make overlapping/near-overlapping bubbles clearer
- uses panel-specific label offsets to reduce label overlap
- preserves true data coordinates; only labels are offset
"""

from pathlib import Path
import matplotlib.pyplot as plt

# Cost-accuracy data (v3 held-out test set)
# (label, time_sec, macro, syndrome, peak_memory_GB, color, family)
MODELS = [
    ("MedGemma 4B 4-bit",    1.31, 0.808, 0.885,  2.44, "#ffb37a", "medical"),
    ("MedGemma 4B 8-bit",    2.20, 0.843, 0.975,  4.56, "#ff7f0e", "medical"),
    ("MedGemma 4B bf16",     3.21, 0.844, 0.975,  8.52, "#ff5500", "medical"),
    ("Gemma 3 12B 8-bit",    8.08, 0.894, 0.930, 12.76, "#999999", "general"),
    ("Qwen 3 14B 8-bit",     8.20, 0.895, 0.980, 14.68, "#1f77b4", "multilingual"),
    ("Llama 3.3 70B 4-bit", 27.35, 0.850, 0.980, 37.10, "#444444", "general"),
]

# Bubble area is proportional to peak memory, but kept visually secondary.
BUBBLE_SCALE = 23
BUBBLE_ALPHA = 0.60
LABEL_SIZE = 8.0

# Panel-specific label positions in data coordinates.
# Point locations are unchanged; only labels are moved.
LABEL_POS_MACRO = {
    "MedGemma 4B 4-bit":   (1.31, 0.798, "center"),
    "MedGemma 4B 8-bit":   (1.42, 0.858, "left"),
    "MedGemma 4B bf16":    (3.21, 0.831, "center"),
    "Gemma 3 12B 8-bit":   (6.9,  0.877, "right"),
    "Qwen 3 14B 8-bit":    (9.5,  0.909, "left"),
    "Llama 3.3 70B 4-bit": (27.35,0.834, "center"),
}

LABEL_POS_SYNDROME = {
    "MedGemma 4B 4-bit":   (1.31, 0.874, "center"),
    "MedGemma 4B 8-bit":   (1.40, 0.992, "left"),
    "MedGemma 4B bf16":    (3.05, 0.962, "center"),
    "Gemma 3 12B 8-bit":   (6.2,  0.913, "right"),
    "Qwen 3 14B 8-bit":    (9.5,  0.994, "left"),
    "Llama 3.3 70B 4-bit": (27.35,0.963, "center"),
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
plt.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.12, wspace=0.22)

panels = [
    {
        "ax": axes[0],
        "metric": "macro",
        "title": "A. Macro score vs inference time",
        "ylim": (0.78, 0.92),
        "ylabel": "Macro score",
        "labels": LABEL_POS_MACRO,
        "frontier": [(2.20, 0.843), (8.08, 0.894), (8.20, 0.895)],
        "annotation": True,
    },
    {
        "ax": axes[1],
        "metric": "syndrome",
        "title": "B. Syndrome accuracy vs inference time",
        "ylim": (0.86, 1.01),
        "ylabel": "Syndrome accuracy",
        "labels": LABEL_POS_SYNDROME,
        "frontier": [(2.20, 0.975), (8.20, 0.980)],
        "annotation": False,
    },
]

for panel in panels:
    ax = panel["ax"]
    metric = panel["metric"]

    for label, time_sec, macro, syndrome, mem, color, family in MODELS:
        y = macro if metric == "macro" else syndrome
        size = mem * BUBBLE_SCALE

        ax.scatter(
            time_sec,
            y,
            s=size,
            color=color,
            alpha=BUBBLE_ALPHA,
            edgecolors="black",
            linewidths=1.2,
            zorder=3,
        )

        lx, ly, ha = panel["labels"][label]
        ax.annotate(
            label,
            xy=(time_sec, y),
            xytext=(lx, ly),
            textcoords="data",
            fontsize=LABEL_SIZE,
            ha=ha,
            va="center",
            color="#222222",
            fontweight="semibold",
            zorder=4,
        )

    # Pareto frontier
    fx = [p[0] for p in panel["frontier"]]
    fy = [p[1] for p in panel["frontier"]]
    ax.plot(
        fx,
        fy,
        "--",
        color="#2ca02c",
        linewidth=1.8,
        alpha=0.70,
        label="Pareto frontier",
        zorder=2,
    )

    if panel["annotation"]:
        ax.annotate(
            "Pareto-dominated\n(by Qwen 14B)",
            xy=(27.35, 0.850),
            xytext=(20.0, 0.800),
            fontsize=8.2,
            color="#c0392b",
            fontweight="semibold",
            arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3),
            ha="left",
            va="center",
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlim(1, 40)
    ax.set_ylim(panel["ylim"])
    ax.set_xlabel("Inference time per case (seconds, log scale)", fontsize=10)
    ax.set_ylabel(panel["ylabel"], fontsize=10)
    ax.set_title(panel["title"], fontsize=12, loc="left", pad=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

out_dir = Path("/mnt/data/figures")
out_dir.mkdir(parents=True, exist_ok=True)

for ext in ["png", "pdf"]:
    out_path = out_dir / f"figure5_pareto_v3_refined.{ext}"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_path}")

plt.close(fig)
