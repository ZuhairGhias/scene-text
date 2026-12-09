"""Render the model and the third Pixel inference as separate figures."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
BLUE, GREEN, ORANGE = "#486a94", "#147c78", "#bb542c"
STAGES = [
    (0, 4, "Stem", BLUE), (5, 17, "Stage 1", BLUE),
    (18, 31, "Stage 2", BLUE), (32, 45, "Stage 3", BLUE),
    (46, 58, "Stage 4", BLUE), (59, 83, "FPNC neck", GREEN),
    (84, 93, "Head", ORANGE),
]


def plot_dispatches():
    with (HERE / "baseline-dispatches.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    durations = [int(row["duration_ns"]) / 1_000_000 for row in rows]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    fig.subplots_adjust(top=.76, bottom=.19, left=.08, right=.98)
    fig.suptitle("Pixel 10 Pro: baseline DBNet GPU dispatches", x=.08,
                 ha="left", weight="bold", fontsize=16)
    for start, end, label, color in STAGES:
        ax.bar(range(start, end + 1), durations[start:end + 1], width=.82, color=color)
        ax.plot([start - .3, end + .3], [1.02, 1.02], transform=ax.get_xaxis_transform(),
                clip_on=False, color=color, linewidth=2)
        ax.text((start + end) / 2, 1.05, label, transform=ax.get_xaxis_transform(),
                ha="center", fontsize=9)
    labels = [(2, "Stem 7×7 conv", 7, .88), (52, "Stage 4 conv", 42, .72),
              (68, "Neck smoothing conv", 59, .87), (86, "Head 3×3 conv", 77, .65),
              (89, "First 2× upsampler", 76, .99), (92, "Final 2× upsampler", 78, 1.24)]
    for i, name, x, y in labels:
        ax.annotate(f"{name}\n#{i} · {durations[i]:.3f} ms", (i, durations[i]), (x, y),
                    ha="center", fontsize=9, arrowprops={"arrowstyle": "-", "color": "#738391"})
    ax.set(xlim=(-1, 94), ylim=(0, 1.34), xlabel="GPU launch in execution order",
           ylabel="Reported GPU duration (ms)", xticks=list(range(0, 91, 10)))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    fig.text(.08, .035, "One bar per launch in inference 3. Module boundaries inferred from execution order and tensor shapes.", fontsize=9)
    fig.savefig(HERE / "baseline-dispatches.png", dpi=180)
    plt.close(fig)


def plot_model():
    fig, ax = plt.subplots(figsize=(5, 5.9))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.set_title("DBNet at 320 × 192", weight="bold", fontsize=16)
    labels = ["Stem", "Stage 1 · 80 × 48", "Stage 2 · 40 × 24", "Stage 3 · 20 × 12",
              "Stage 4 · 10 × 6", "FPNC neck · 80 × 48", "Detection head"]
    ys = [.91, .79, .67, .55, .43, .28, .14]
    def arrow(start, end):
        ax.annotate("", end, start, arrowprops={"arrowstyle": "->", "color": "#536474"})
    for i, (label, y) in enumerate(zip(labels, ys)):
        color = BLUE if i < 5 else (GREEN if i == 5 else ORANGE)
        ax.add_patch(FancyBboxPatch((.12, y-.037), .57, .074,
                     boxstyle="round,pad=.005,rounding_size=.016", color=color))
        ax.text(.405, y, label, ha="center", va="center", color="white", weight="bold")
        if i in (1, 2, 3, 4, 6):
            arrow((.405, ys[i-1]-.041), (.405, y+.041))
    for y in ys[1:5]:
        ax.plot([.7, .81], [y, y], color="#738391", lw=1)
    ax.plot([.81, .81], [ys[1], ys[5]], color="#738391", lw=1)
    arrow((.81, ys[5]), (.7, ys[5]))
    arrow((.405, .097), (.405, .052))
    ax.text(.405, .022, "320 × 192 text probability map", ha="center", fontsize=10)
    fig.savefig(HERE / "dbnet-model.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_dispatches()
    plot_model()
