"""
Layer-wise gradient analysis (task 3 "gradient"; Lecture 5 back-propagation and chain rule,
Week 6 autograd, Week 7 vanishing gradients).

For each model, a few training batches are passed forward, the cross-entropy loss is
back-propagated with loss.backward(), and the size (L2 norm) of the gradient that reaches every
convolution / fully connected layer is read from .grad. Because back-propagation multiplies the
local derivatives layer by layer (chain rule), the gradient can become very small in the first
layers of a deep network (vanishing gradients), which makes those layers learn slowly.

Default comparison, at initialisation (before training), for the step-by-step models:
    Week 8 baseline CNN   vs   deeper VGG-style CNN without BatchNorm   vs   with BatchNorm
Trained checkpoints can be analysed instead with --weights.

    python -m src.cnn_gradients
    python -m src.cnn_gradients --weights weights/a.pt weights/b.pt
Output: report/figures/cnn_gradients.png, results/cnn_gradients.csv

autograd: https://pytorch.org/docs/stable/autograd.html
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.models import build_model
from src.utils import get_device, load_config, set_seed

DEFAULT_MODELS = {
    "Week 8 baseline CNN": dict(cnn_variant="baseline"),
    "Deeper CNN, no BatchNorm": dict(cnn_variant="improved", cnn_bn=False, dropout=0.0,
                                     cnn_head="flatten"),
    "Deeper CNN + BatchNorm": dict(cnn_variant="improved", cnn_bn=True, dropout=0.0,
                                   cnn_head="flatten"),
}


def weight_layers(model: nn.Module) -> list:
    """Convolution and fully connected layers, in forward order."""
    return [(name, m) for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def layer_gradient_norms(model: nn.Module, batches, device) -> list:
    """Mean L2 norm of dLoss/dWeight for every conv / linear layer over the given batches."""
    model.to(device).train()
    criterion = nn.CrossEntropyLoss()
    layers = weight_layers(model)
    sums = [0.0] * len(layers)
    n = 0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        model.zero_grad()                         # gradients accumulate, so reset them first
        loss = criterion(model(x), y)             # forward pass
        loss.backward()                           # back-propagation (chain rule) by autograd
        for i, (_, layer) in enumerate(layers):
            sums[i] += layer.weight.grad.norm().item()
        n += 1
    return [(name, type(layer).__name__, s / n) for (name, layer), s in zip(layers, sums)]


def first_batches(loader, n: int) -> list:
    batches = []
    for x, y in loader:
        batches.append((x, y))
        if len(batches) == n:
            break
    return batches


def plot(results: dict, out_path: str) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label, norms in results.items():
        ax.plot(range(1, len(norms) + 1), [g for _, _, g in norms], marker="o", label=label)
    ax.set_yscale("log")
    ax.set(xlabel="layer (1 = first convolution ... last = output layer)",
           ylabel="gradient L2 norm (log scale)",
           title="Gradient reaching each layer after loss.backward()")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_csv(results: dict, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "layer_index", "layer", "type", "grad_norm"])
        for label, norms in results.items():
            for i, (name, kind, g) in enumerate(norms, 1):
                w.writerow([label, i, name, kind, f"{g:.6g}"])
    return path


def main():
    parser = argparse.ArgumentParser(description="Layer-wise gradient norms")
    parser.add_argument("--weights", nargs="*", help="trained checkpoints (default: untrained models)")
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--out", default=os.path.join("report", "figures", "cnn_gradients.png"))
    parser.add_argument("--csv", default=os.path.join("results", "cnn_gradients.csv"))
    args = parser.parse_args()

    from src.dataset import build_dataloaders
    base = load_config()
    base.update(augment=False, balanced_sampling=False, num_workers=0)   # same batches for all
    set_seed(base["seed"])
    batches = first_batches(build_dataloaders(base)[0], args.batches)
    device = get_device()

    results = {}
    if args.weights:
        from src.evaluate import load_checkpoint
        for path in args.weights:
            model, cfg = load_checkpoint(path, device)
            results[cfg["experiment"]] = layer_gradient_norms(model, batches, device)
    else:
        for label, options in DEFAULT_MODELS.items():
            set_seed(base["seed"])                     # same initial weights every time
            model = build_model(dict(base, model="cnn", **options))
            results[label] = layer_gradient_norms(model, batches, device)
    for label, norms in results.items():
        print(f"{label}: first layer {norms[0][2]:.4g}, last layer {norms[-1][2]:.4g}, "
              f"ratio first/last {norms[0][2] / norms[-1][2]:.3g}")
    print("Saved", plot(results, args.out), "and", save_csv(results, args.csv))


if __name__ == "__main__":
    main()
