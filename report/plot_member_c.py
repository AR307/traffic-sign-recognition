"""Build the Member C report figures from recorded runs and the Stage 4c checkpoint.

Grad-CAM: https://arxiv.org/abs/1610.02391
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker


REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "results"
INK = "#1d2633"
BLUE = "#176591"
ORANGE = "#a64512"
GREEN = "#18785d"
GRAY = "#555e66"


def read_history(tag):
    (path,) = RESULTS.glob(f"*{tag}*_history.csv")
    with path.open(newline="", encoding="utf-8") as file:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]


def plot_epochs(ax, history, metric, color, style, label, start=1):
    records = [row for row in history if row["epoch"] >= start]
    scale = 100 if metric == "val_acc" else 1
    ax.plot(
        [row["epoch"] for row in records],
        [scale * row[metric] for row in records],
        color=color,
        linestyle=style,
        label=label,
    )


def epoch_axis(ax, title, ylabel, first=1):
    ax.set(title=title, xlabel="Epoch", ylabel=ylabel, xlim=(first - 0.25, 15.25))
    ax.set_xticks([n for n in (1, 3, 6, 9, 12, 15) if n >= first])


def save_panels(fig, axes, name):
    for ax in axes:
        ax.grid(axis="y", color="#dde2e8", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.36, top=0.85, wspace=0.42)
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01),
        ncols=len(labels), frameon=False, handlelength=2.2, columnspacing=1.25,
    )
    fig.savefig(REPORT / "figures" / f"member_c_resnet_{name}.pdf")
    plt.close(fig)


def plot_stems():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.65))
    for tag, color, style, label in (
        ("D_s1_base_resnet18", GRAY, "--", "1a ResNet-18"),
        ("D_s1_imstem_res14", ORANGE, "-.", "1b ResNet-14"),
        ("D_s2_res14_raw", BLUE, "-", "2 MyResNet-14"),
    ):
        history = read_history(tag)
        plot_epochs(axes[0], history, "val_acc", color, style, label)
        plot_epochs(axes[1], history, "train_loss", color, style, label)
    epoch_axis(axes[0], "(a) GTSRB validation", "Accuracy (%)")
    epoch_axis(axes[1], "(b) Training", "Cross-entropy")
    axes[1].set_yscale("log")
    save_panels(fig, axes, "stems")


def plot_depth():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.65))
    for label, color, style, marker, runs in (
        ("MyResNet", BLUE, "-", "o", (
            (14, "D_s2_res14_raw"), (20, "D_s3_res20_raw"),
            (32, "D_s3_res32_raw"), (50, "D_s3_res50_raw"),
        )),
        ("PlainNet", ORANGE, "--", "s", (
            (14, "D_s2_plain14_raw"), (32, "D_s3_plain32_raw"),
            (50, "D_s3_plain50_raw"),
        )),
    ):
        histories = {depth: read_history(tag) for depth, tag in runs}
        axes[0].plot(
            list(histories),
            [100 * max(row["val_acc"] for row in history) for history in histories.values()],
            label=label, color=color, linestyle=style, marker=marker, markersize=4,
        )
        plot_epochs(axes[1], histories[50], "train_loss", color, style, label)
    axes[0].set(title="(a) GTSRB validation", xlabel="Network depth", ylabel="Peak accuracy (%)")
    axes[0].set_xticks([14, 20, 32, 50])
    epoch_axis(axes[1], "(b) 50-layer networks", "Training cross-entropy")
    axes[1].set_yscale("log")
    save_panels(fig, axes, "depth")


def plot_optimization():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.65))
    for tag, color, style, label in (
        ("D_s3_res32_raw", GRAY, "--", "Baseline"),
        ("D_s4_res32_clip", ORANGE, ":", "Clip only"),
        ("D_s4_res32_sched", BLUE, "-", "LR decay only"),
        ("_res32_1207-1110", GREEN, "-.", "LR decay + clip"),
    ):
        history = read_history(tag)
        plot_epochs(axes[0], history, "train_loss", color, style, label)
        plot_epochs(axes[1], history, "val_acc", color, style, label, start=6)
    epoch_axis(axes[0], "(a) Training", "Cross-entropy")
    axes[0].set_yscale("log")
    epoch_axis(axes[1], "(b) GTSRB validation", "Accuracy (%)", first=6)
    axes[1].yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    save_panels(fig, axes, "optimization")


def plot_gradcam(gtsrb, weights):
    import torch
    from PIL import Image

    from src.dataset import build_transforms, load_test_samples
    from src.evaluate import load_checkpoint
    from src.gradcam import GradCAM
    from src.models import get_gradcam_layer
    from src.utils import CLASS_NAMES

    torch.set_num_threads(2)
    model, cfg = load_checkpoint(weights, torch.device("cpu"))
    transform = build_transforms(cfg["img_size"], train=False, normalize=cfg["normalize"])
    samples = load_test_samples(gtsrb)
    fig, axes = plt.subplots(2, 3, figsize=(5.2, 3.05))
    with GradCAM(model, get_gradcam_layer(model, cfg)) as explain:
        for col, label in enumerate((1, 14, 38)):
            sample = next(sample for sample in samples if sample.label == label)
            with Image.open(sample.path) as source:
                image = source.convert("RGB").crop(sample.roi)
            heatmap, predicted, _, _ = explain(transform(image).unsqueeze(0))
            image = image.resize((cfg["img_size"], cfg["img_size"]), Image.Resampling.BILINEAR)
            top, bottom = axes[:, col]
            top.set_title(f"{Path(sample.path).stem}  |  {CLASS_NAMES[label]}", fontsize=8)
            top.imshow(image)
            bottom.imshow(image)
            bottom.imshow(heatmap, cmap="magma", alpha=0.55 * heatmap, vmin=0, vmax=1)
            bottom.set_xlabel(CLASS_NAMES[predicted], labelpad=3, fontsize=8)
            for ax in (top, bottom):
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[:].set_visible(False)
    fig.text(0.04, 0.72, "Input", rotation=90, va="center", color=INK)
    fig.text(0.04, 0.29, "Grad-CAM", rotation=90, va="center", color=INK)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.10, top=0.91, wspace=0.15, hspace=0.14)
    fig.savefig(REPORT / "figures" / "member_c_resnet_gradcam.pdf", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gtsrb", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "lines.linewidth": 1.55,
        "pdf.fonttype": 42,
    })
    plot_stems()
    plot_depth()
    plot_optimization()
    plot_gradcam(args.gtsrb, args.weights)


if __name__ == "__main__":
    main()
