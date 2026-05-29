from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "code" else Path.cwd()
csv_path = PROJECT_ROOT / "figure5_pareto_v3_raw_data.csv"
if not csv_path.exists():
    csv_path = Path("figure5_pareto_v3_raw_data.csv")

out_dir = PROJECT_ROOT / "figures"
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)

def pareto_frontier(data, x_col, y_col):
    """Strict non-dominated frontier: minimize x, maximize y."""
    rows = data.reset_index(drop=True)
    keep = []
    for i, r in rows.iterrows():
        dominated = False
        for j, s in rows.iterrows():
            if i == j:
                continue
            if (
                (s[x_col] <= r[x_col])
                and (s[y_col] >= r[y_col])
                and ((s[x_col] < r[x_col]) or (s[y_col] > r[y_col]))
            ):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return rows.loc[keep].sort_values([x_col, y_col], ascending=[True, True]).copy()

frontier_macro = pareto_frontier(df, "inference_time_sec", "macro_score")
frontier_syndrome = pareto_frontier(df, "inference_time_sec", "syndrome_accuracy")

BUBBLE_SCALE = 28
BUBBLE_ALPHA = 0.60
LABEL_SIZE = 7.8
TITLE_SIZE = 13
AXIS_LABEL_SIZE = 10
TICK_SIZE = 9
LEADER_LINE_COLOR = "0.45"
LEADER_LINE_WIDTH = 0.55

label_pos_macro = {
    "MedGemma 4B 4-bit": (1.14, 0.798, "left"),
    "MedGemma 4B 8-bit": (1.47, 0.858, "left"),
    "MedGemma 4B bf16": (2.58, 0.829, "center"),
    "Gemma 3 12B 8-bit": (5.55, 0.876, "right"),
    "Qwen 3 14B 8-bit": (8.85, 0.909, "left"),
    "Llama 3.3 70B 4-bit": (19.0, 0.832, "left"),
}

label_pos_syndrome = {
    "MedGemma 4B 4-bit": (1.10, 0.872, "left"),
    "MedGemma 4B 8-bit": (1.43, 0.992, "left"),
    "MedGemma 4B bf16": (2.55, 0.963, "center"),
    "Gemma 3 12B 8-bit": (3.65, 0.913, "center"),
    "Qwen 3 14B 8-bit": (9.05, 0.995, "left"),
    "Llama 3.3 70B 4-bit": (17.7, 0.963, "left"),
}

def annotate_label(ax, row, ycol, label_pos):
    label = row["configuration"]
    if label not in label_pos:
        return
    tx, ty, ha = label_pos[label]
    ax.annotate(
        label,
        xy=(row["inference_time_sec"], row[ycol]),
        xytext=(tx, ty),
        textcoords="data",
        fontsize=LABEL_SIZE,
        fontweight="semibold",
        ha=ha,
        va="center",
        arrowprops=dict(
            arrowstyle="-",
            color=LEADER_LINE_COLOR,
            lw=LEADER_LINE_WIDTH,
            shrinkA=2,
            shrinkB=4,
            relpos=(0.5, 0.5),
        ),
        zorder=4,
    )

fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))

panels = [
    (axes[0], "macro_score", "A. Macro score vs inference time", "Macro score", label_pos_macro, (0.78, 0.92), frontier_macro),
    (axes[1], "syndrome_accuracy", "B. Syndrome accuracy vs inference time", "Syndrome accuracy", label_pos_syndrome, (0.86, 1.01), frontier_syndrome),
]

for ax, ycol, title, ylabel, label_pos, ylim, frontier in panels:
    for _, row in df.iterrows():
        ax.scatter(
            row["inference_time_sec"],
            row[ycol],
            s=row["peak_gpu_memory_gb"] * BUBBLE_SCALE,
            alpha=BUBBLE_ALPHA,
            color=row["color_hex"],
            edgecolor="black",
            linewidth=0.9,
            zorder=3,
        )

    ax.plot(
        frontier["inference_time_sec"],
        frontier[ycol],
        linestyle="--",
        linewidth=1.8,
        color="#66bb66",
        label="Pareto frontier",
        zorder=2,
    )

    for _, row in df.iterrows():
        annotate_label(ax, row, ycol, label_pos)

    ax.set_xscale("log")
    ax.set_xlim(1.0, 40)
    ax.set_ylim(*ylim)
    ax.set_title(title, loc="left", fontsize=TITLE_SIZE, fontweight="bold")
    ax.set_xlabel("Inference time per case (seconds, log scale)", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_SIZE)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.40)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

llama = df[df["configuration"] == "Llama 3.3 70B 4-bit"].iloc[0]
axes[0].annotate(
    "Dominated",
    xy=(llama["inference_time_sec"], llama["macro_score"]),
    xytext=(20.2, 0.796),
    arrowprops=dict(arrowstyle="->", lw=1.2, color="#c0392b"),
    color="#c0392b",
    fontsize=8.5,
    fontweight="bold",
    ha="center",
)

plt.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.13, wspace=0.23)

fig.savefig(out_dir / "figure5_pareto_v3_strict_frontier_leaderlines.png", dpi=450, bbox_inches="tight")
fig.savefig(out_dir / "figure5_pareto_v3_strict_frontier_leaderlines.pdf", bbox_inches="tight")
fig.savefig(out_dir / "figure5_pareto_v3_strict_frontier_leaderlines.svg", bbox_inches="tight")
print(f"Saved to: {out_dir}")
