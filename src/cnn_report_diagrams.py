"""Draw the final CNN's forward path and the two recorded loss histories.

Run from the repository with: python -m src.cnn_report_diagrams
With the Nature figure audit scripts on PYTHONPATH, --qa-dir DIR also writes
editable SVGs, PNG previews and the measured panel alignment to DIR.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import NullLocator


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "latex" / "figure" / "cnn"
BASE = "cnn_img48_adam_lr0.001_bs64_flatten_B_deep_bn_do_1209-0022"
FINE = "cnn_img48_adam_lr0.0001_bs64_flatten_ft_B_finetune_1209-0158"
WIDTH = 155 / 25.4  # final width in inches
INK = "#192A32"
BLUE = "#006A85"
TRAIN = "#635C61"


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def architecture_figure():
    fig = plt.figure(figsize=(WIDTH, 124 / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 440), ylim=(0, 124))
    ax.axis("off")

    def fit_text(label, max_width_pt):
        renderer = fig.canvas.get_renderer()
        text_width_px = label.get_window_extent(renderer).width
        available_px = max_width_pt * fig.dpi / 72
        if text_width_px > available_px:
            label.set_fontsize(label.get_fontsize() * available_px / text_width_px)

    def card(left, bottom, width, height, title, value, fill, max_text_width):
        box = FancyBboxPatch(
            (left, bottom), width, height, boxstyle="round,pad=0,rounding_size=2.5",
            facecolor=fill, edgecolor="#71858C", linewidth=0.65,
        )
        ax.add_patch(box)
        multiline_title = "\n" in title
        title_label = ax.text(left + width / 2, bottom + height * 0.67 + (2 if multiline_title else 0),
                              title, fontsize=7.0 if multiline_title else 8.2,
                              weight="semibold", ha="center", va="center")
        value_label = ax.text(left + width / 2, bottom + height * 0.30, value,
                              fontsize=6.8 if "\n" in value else 7.5, ha="center", va="center")
        fit_text(title_label, max_text_width)
        fit_text(value_label, max_text_width)

    def arrow(left, right, y):
        ax.add_patch(FancyArrowPatch(
            (left, y), (right, y), arrowstyle="-|>", mutation_scale=7,
            linewidth=0.85, color=INK, shrinkA=0, shrinkB=0,
        ))

    blocks = "#E5F1F2"
    neutral = "#F1F3F4"
    nodes = [
        ("Color image", "48 × 48 × 3", 54, "white", 52),
        ("Conv block 1", "24 × 24 × 32", 56, blocks, 53),
        ("Conv block 2", "12 × 12 × 64", 56, blocks, 53),
        ("Conv block 3", "6 × 6 × 128", 56, blocks, 53),
        ("Flatten", "4,608", 46, neutral, 44),
        ("Fully connected\nlayer", "256 · ReLU", 48, neutral, 46),
        ("Output", "Scores for \n43 classes", 44, neutral, 42),
    ]
    x = 4
    for i, (name, dimensions, width, fill, label_width) in enumerate(nodes):
        card(x, 83, width, 33, name, dimensions, fill, label_width)
        if i < len(nodes) - 1:
            arrow(x + width + 1.5, x + width + 10.5, 99.5)
        x += width + 12

    ax.text(4, 65, "Steps in each convolutional block", fontsize=8.5,
            weight="semibold", va="center")
    card(4, 25, 174, 30, "3 × 3 convolution → batch normalization → ReLU",
         "Repeat twice, stride 1, pad edges with 1 layer of zeros", blocks, 167)
    arrow(180, 197, 40)
    card(200, 25, 103, 30, "2 × 2 max pooling", "Stride 2", neutral, 100)
    arrow(306, 323, 40)
    card(326, 25, 106, 30, "Dropout", "Training only", "white", 102)
    footer = ax.text(4, 11, "Dimensions are given as height × width × channels. "
                     "The labels on the three convolutional blocks show their dimensions after pooling.",
                     fontsize=7.3, va="center")
    fit_text(footer, 426)
    return fig


def read_stage(experiment):
    with (RESULTS / f"{experiment}_history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    record = json.loads((RESULTS / "runs" / f"{experiment}.json").read_text(encoding="utf-8"))
    return history, int(record["best_epoch"])


def loss_figure():
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(WIDTH, 3.35))
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.32, top=0.78, wspace=0.17)
    for i, (ax, experiment) in enumerate(zip(axes, (BASE, FINE))):
        history, selected_epoch = read_stage(experiment)
        epochs = [int(row["epoch"]) for row in history]
        train = [float(row["train_loss"]) for row in history]
        valid = [float(row["val_loss"]) for row in history]
        if min(train + valid) <= 0:
            raise ValueError(f"Logarithmic axis requires positive losses: {experiment}")
        minimum = min(range(len(valid)), key=valid.__getitem__)
        checkpoint = epochs.index(selected_epoch)

        ax.set_yscale("log")
        ax.set_ylim(0.005, 2.5)
        ax.set_yticks((0.01, 0.03, 0.1, 0.3, 1), labels=("0.01", "0.03", "0.1", "0.3", "1"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color="#DFE5E6", linewidth=0.55, zorder=0)
        ax.plot(epochs, train, linestyle="--", color=TRAIN, linewidth=1.3, label="Training set")
        ax.plot(epochs, valid, color=BLUE, linewidth=1.55, label="Validation set")
        ax.plot(selected_epoch, valid[checkpoint], marker="s", color=BLUE,
                markerfacecolor="white", markersize=5, linestyle="none")
        if minimum != checkpoint:
            ax.plot(epochs[minimum], valid[minimum], marker="o", color=BLUE, markersize=4,
                    linestyle="none")
        ax.set_xlim(0.7, epochs[-1] + 0.3)
        ax.set_xticks([1, 4, 7, 10, 13, 15] if i == 0 else epochs)
        ax.set_xlabel("Epoch", labelpad=2)
        ax.tick_params(length=2.5, pad=3, labelsize=7.5)
        ax.set_title(("a   Stage 1: Training", "b   Stage 2: Fine-tuning")[i], fontsize=9.2,
                     loc="left", weight="semibold", pad=5)

        if i == 0:
            ax.set_ylabel("Cross-entropy loss (log scale)", fontsize=8)
            note = (f"□  Epoch {selected_epoch}: Fine-tuning continues from\nhere\n"
                    f"●  Epoch {epochs[minimum]}: Lowest validation loss,\n{valid[minimum]:.4f}")
        else:
            note = (f"□  Epoch {selected_epoch}: We chose these weights\n"
                    f"Lowest validation loss, {valid[minimum]:.4f}")
        ax.text(0, -0.375, note, transform=ax.transAxes, fontsize=7.1 if i == 0 else 7.3,
                va="top", ha="left", linespacing=1.12 if i == 0 else 1.55)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.996, 0.997),
               ncol=2, fontsize=8, handlelength=2, columnspacing=1.9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa-dir", type=Path, help="write figure preflight outputs here")
    args = parser.parse_args()
    set_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, build in (("cnn_forward_path", architecture_figure),
                        ("cnn_two_stage_loss", loss_figure)):
        fig = build()
        if args.qa_dir:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            args.qa_dir.mkdir(parents=True, exist_ok=True)
            require_matplotlib_panel_alignment(
                fig, json_out=args.qa_dir / f"{name}.alignment.json", strict=True,
            )
            fig.savefig(args.qa_dir / f"{name}.svg")
            fig.savefig(args.qa_dir / f"{name}.png", dpi=300)
        fig.savefig(FIGURES / f"{name}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
