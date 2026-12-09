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
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.subplots_adjust(top=.84, bottom=.21, left=.09, right=.98, hspace=.63)
    fig.suptitle("DBNet on Pixel 10 Pro · before and after direct FP32 upsampling",
                 x=.09, y=.975, ha="left", weight="bold", fontsize=17)
    fig.text(.09, .916, "Third inference in each capture  |  Separate vertical scales  |  One bar per GPU launch", fontsize=10)
    for ax, filename, title in zip(axes, ["baseline", "direct"], ["Before · original FP32", "After · direct FP32"]):
        with (HERE / f"{filename}-dispatches.csv").open() as stream:
            durations = [int(r["duration_ns"]) / 1e6 for r in csv.DictReader(stream)]
        for start, stop, label, color in STAGES:
            end = min(stop, len(durations) - 1)
            ax.bar(range(start, end + 1), durations[start:end + 1], width=.82, color=color)
            ax.plot([start-.3, end+.3], [1.015]*2, transform=ax.get_xaxis_transform(), clip_on=False, color=color)
            ax.text((start+end)/2, 1.045, label, transform=ax.get_xaxis_transform(), ha="center", fontsize=9)
        ax.set_title(f"{title}   |   {len(durations)} launches   |   upsampling region {sum(durations[87:]):.3f} ms",
                     loc="left", pad=30, fontsize=12, weight="bold")
        ax.set(xlim=(-1,94), ylim=(0,max(durations)*1.15), ylabel="Reported ms", xticks=range(0,91,10))
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        if filename == "baseline":
            labels = [(89,"First upsampler",66,.79), (92,"Final upsampler",71,.95)]
        else:
            labels = [(2,"Stem convolution",12,.83), (58,"Stage 4 convolution",46,.54), (68,"Neck smoothing",64,.72), (83,"Layout transpose",79,.52)]
        for i, name, x, fraction in labels:
            ax.annotate(f"{name} · #{i}\n{durations[i]:.3f} ms", (i,durations[i]),
                        (x,ax.get_ylim()[1]*fraction), ha="center", fontsize=9,
                        arrowprops={"arrowstyle":"-", "color":"#738391"})
    axes[1].set_xlabel("GPU launch in execution order")
    steps = ["compute", "rearrange", "compute", "rearrange"]
    tail = "     ".join(f"#{i} {step}: {durations[i]:.3f} ms" for i,step in enumerate(steps,87))
    fig.text(.09,.105,"After · four launches in the upsampling region",weight="bold",fontsize=11)
    fig.text(.09,.075,tail,fontsize=10)
    fig.text(.09,.026,"An inconsistent timestamp elsewhere in the baseline capture limits absolute cross-capture comparisons.",fontsize=9)
    fig.savefig(HERE / "dispatch-comparison.png", dpi=180)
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
