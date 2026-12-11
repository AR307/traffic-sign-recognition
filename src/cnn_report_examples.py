"""Draw the two GTSRB example figures for the CNN report from the final checkpoint.

Run from the project folder: python -m src.cnn_report_examples
The fixed filenames identify images in the official test archive.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch

from src.dataset import build_transforms, load_test_samples
from src.evaluate import denormalize, load_checkpoint


FINAL_RUN = "cnn_img48_adam_lr0.0001_bs64_flatten_ft_B_finetune_1209-0158"
TRACE_ID = "00000.ppm"
SPEED_IDS = ("00086.ppm", "12396.ppm")
FIGURE_WIDTH = 155 / 25.4
INK = "#202830"
ROI_COLOUR = "#f1bf45"


def read_example(sample, cfg, transform):
    """Return the source image, the annotated crop and the exact evaluation input."""
    with Image.open(sample.path) as source:
        original = source.convert("RGB")
    crop = original.crop(sample.roi)
    tensor = transform(crop)
    # Reverse normalization for display. The model receives the normalized tensor.
    visible = denormalize(tensor, cfg)
    return original, crop, tensor.unsqueeze(0), visible


def image_panel(ax, heading, width=2.1, fontsize=9):
    ax.set(xlim=(0, width), ylim=(0, 1), aspect="equal")
    ax.axis("off")
    ax.set_title(heading, fontsize=fontsize, pad=5, color=INK, fontweight="semibold")


def draw_sign(ax, pixels, center_x):
    """Fit the source within one square unit, retaining the original aspect ratio."""
    height, width = np.shape(pixels)[:2]
    unit = 1 / max(width, height)
    left = center_x - width * unit / 2
    top = 0.5 + height * unit / 2
    ax.imshow(pixels, interpolation="nearest", origin="upper",
              extent=(left, left + width * unit, top - height * unit, top))
    return left, top, unit


def sign_trace(model, cfg, sample, transform):
    original, crop, x, visible = read_example(sample, cfg, transform)
    # The output of each feature block in eval mode is its max-pooling output:
    # the trailing dropout is an identity in this mode.
    maps = []
    with torch.inference_mode():
        state = x
        for block in model.features:
            state = block(state)
            maps.append(state[0, :2].cpu().numpy())
        logits = model.classifier(model.pool(state))
        predicted = logits.argmax(dim=1).item()
    if sample.label != 16 or predicted != 16:
        raise ValueError(f"{TRACE_ID}: expected class 16, got {sample.label}/{predicted}")

    fig, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH, 3.6))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.19, top=0.84,
                        wspace=0.14, hspace=0.68)
    for ax, pixels, name in zip(axes[0], (original, crop, visible),
                                ("Original image and crop box", "After cropping", "Model input")):
        height, width = np.shape(pixels)[:2]
        image_panel(ax, f"{name} ·\n{width} × {height}", fontsize=8)
        left, top, unit = draw_sign(ax, pixels, center_x=1.05)
        if ax is axes[0, 0]:
            x1, y1, x2, y2 = sample.roi
            ax.add_patch(Rectangle((left + x1 * unit, top - y2 * unit),
                                   (x2 - x1) * unit, (y2 - y1) * unit,
                                   fill=False, edgecolor=ROI_COLOUR, linewidth=1.1))

    for index, (ax, channels) in enumerate(zip(axes[1], maps), start=1):
        size = channels.shape[-1]
        image_panel(ax, f"Conv block {index} after pooling ·\n{size} × {size}", fontsize=8)
        for channel, activation in enumerate(channels):
            left = 1.1 * channel
            ax.imshow(activation, cmap="gray", vmin=0, vmax=float(activation.max()),
                      interpolation="nearest", origin="upper", extent=(left, left + 1, 0, 1))
            ax.text(left + 0.5, -0.09, f"Channel {channel}", ha="center", va="top",
                    color=INK, fontsize=7)
    fig.text(0.5, 0.04, f"True and predicted class: {predicted}, no vehicles over 3.5 tonnes",
             ha="center", fontsize=9, color=INK)
    return fig


def speed_examples(model, cfg, samples, transform):
    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 1.42))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.06, top=0.80, wspace=0.17)
    for ax, sample, expected in zip(axes, samples, (3, 5)):
        _, _, x, visible = read_example(sample, cfg, transform)
        with torch.inference_mode():
            probs = model(x).softmax(dim=1)[0]
        predicted = probs.argmax().item()
        if sample.label != 3 or predicted != expected:
            raise ValueError(f"{sample.path}: expected classes 3/{expected}, "
                             f"got {sample.label}/{predicted}")
        stem = Path(sample.path).name
        verdict = "Correctly classified" if predicted == sample.label else "Misclassified"
        image_panel(ax, f"{verdict} · {stem}", width=2.55)
        draw_sign(ax, visible, center_x=0.52)
        for y, text in ((0.73, "Actual: 60 km/h"),
                        (0.50, f"Prediction: {60 if predicted == 3 else 80} km/h"),
                        (0.27, f"Score: {probs[predicted].item():.1%}")):
            ax.text(1.12, y, text, va="center", fontsize=9, color=INK)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/best_cnn.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/GTSRB"))
    parser.add_argument("--output", type=Path, default=Path("latex/figure/cnn"))
    args = parser.parse_args()
    model, cfg = load_checkpoint(args.weights, torch.device("cpu"))
    if cfg["experiment"] != FINAL_RUN:
        raise ValueError(f"Report figures use checkpoint {FINAL_RUN}; got {cfg['experiment']}")
    samples = {Path(s.path).name: s for s in load_test_samples(args.data_dir)}
    transform = build_transforms(cfg["img_size"], train=False, normalize=cfg["normalize"])
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    figures = (
        ("cnn_sign_trace", sign_trace(model, cfg, samples[TRACE_ID], transform)),
        ("cnn_speed_errors", speed_examples(model, cfg, [samples[s] for s in SPEED_IDS], transform)),
    )
    for name, figure in figures:
        figure.savefig(args.output / f"{name}.pdf", dpi=600)
        plt.close(figure)


if __name__ == "__main__":
    main()
