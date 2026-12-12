"""
What the trained CNN has learned (task 3 "slicing"; Week 6 tensor slicing, Week 7 filters and
feature maps, Week 8 lab: convolution -> ReLU -> max-pooling).

1. Filters: the first convolution layer's weights have shape [filters, 3, 3, 3]; the first 16
   filters are selected with slicing (weight[:16]) and shown as small RGB images.
2. Feature maps: one traffic sign is passed through the network and the outputs of the first
   convolution, the first activation (ReLU) and the first max-pooling are captured; the first 8
   channels of each are selected with slicing (output[0, :8]) and shown, following the
   sequence of the Week 8 lab. In the improved CNN the first max-pooling comes after the
   second 3x3 convolution of block 1, which the row title says.

    python -m src.cnn_visualize --weights weights/<experiment>.pt
    python -m src.cnn_visualize --weights weights/<experiment>.pt --image my_sign.png
Output: report/figures/cnn_filters.png, report/figures/cnn_feature_maps.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image

from src.dataset import NORM_STATS, build_transforms

ACTIVATIONS = (nn.ReLU, nn.LeakyReLU)


def first_stage_layers(model: nn.Module):
    """First convolution, the first activation after it and the first max-pooling layer."""
    conv = act = pool = None
    for module in model.modules():
        if conv is None and isinstance(module, nn.Conv2d):
            conv = module
        elif conv is not None and act is None and isinstance(module, ACTIVATIONS):
            act = module
        elif conv is not None and pool is None and isinstance(module, nn.MaxPool2d):
            pool = module
    return conv, act, pool


def convs_before_first_pool(model: nn.Module) -> int:
    """Number of convolution layers before the first max-pooling (1 in the Week 8 CNN,
    2 in the improved CNN, whose blocks stack two 3x3 convolutions)."""
    n = 0
    for module in model.modules():
        if isinstance(module, nn.MaxPool2d):
            return n
        n += isinstance(module, nn.Conv2d)
    return n


def capture_feature_maps(model: nn.Module, x: torch.Tensor) -> dict:
    """Outputs of the first convolution / activation / pooling for one image x [1, 3, H, W]."""
    n = convs_before_first_pool(model)
    pool_title = "after max-pooling" if n == 1 else f"after conv {n} + max-pooling"
    layers = dict(zip(("after convolution", "after ReLU", pool_title),
                      first_stage_layers(model)))
    maps, hooks = {}, []
    try:
        for title, layer in layers.items():
            hooks.append(layer.register_forward_hook(
                lambda m, i, o, title=title: maps.__setitem__(title, o.detach().cpu())))
        model.eval()
        with torch.no_grad():
            logits = model(x)
    finally:
        for handle in hooks:
            handle.remove()
    return maps, logits


def plot_filters(conv: nn.Conv2d, out_path: str, n: int = 16) -> str:
    w = conv.weight.detach().cpu()[:n]                 # slicing: the first n filters
    fig, axes = plt.subplots(2, (len(w) + 1) // 2, figsize=(len(w) * 0.8, 2.2))
    for ax, f in zip(axes.flat, w):
        f = (f - f.min()) / (f.max() - f.min() + 1e-8)     # scale each filter to 0..1 for display
        ax.imshow(f.permute(1, 2, 0).numpy())              # [3, k, k] -> [k, k, 3] (RGB)
        ax.axis("off")
    fig.suptitle(f"First {len(w)} learned 3x3 filters of the first convolution layer")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_feature_maps(image: torch.Tensor, maps: dict, title: str, out_path: str,
                      channels: int = 8) -> str:
    rows = len(maps)
    fig, axes = plt.subplots(rows, channels + 1, figsize=((channels + 1) * 1.3, rows * 1.5))
    for r, (name, fmap) in enumerate(maps.items()):
        if r == 0:
            axes[r, 0].imshow(image.numpy() if torch.is_tensor(image) else image)
            axes[r, 0].set_title("input", fontsize=8)
        else:
            axes[r, 0].axis("off")
        for c in range(channels):
            fm = fmap[0, c]                                # slicing: image 0, channel c
            axes[r, c + 1].imshow(fm.numpy(), cmap="gray")
            label = f"ch {c}  {fm.shape[0]}x{fm.shape[1]}"
            axes[r, c + 1].set_title(f"{name}\n{label}" if c == 0 else label, fontsize=6,
                                     loc="left" if c == 0 else "center")
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def load_image(cfg: dict, image_path: str = None, index: int = 0):
    """Normalised tensor [1,3,H,W] and a displayable image. Default: a test image, ROI-cropped."""
    if image_path:
        img = Image.open(image_path).convert("RGB")
    else:
        from src.dataset import load_test_samples
        s = load_test_samples(cfg["data_dir"])[index]
        img = Image.open(s.path).convert("RGB").crop(s.roi) if cfg.get("crop_roi", True) \
            else Image.open(s.path).convert("RGB")
    x = build_transforms(cfg["img_size"], train=False,
                         normalize=cfg.get("normalize", "gtsrb"))(img).unsqueeze(0)
    mean, std = NORM_STATS[cfg.get("normalize", "gtsrb")]
    shown = (x[0] * torch.tensor(std)[:, None, None] + torch.tensor(mean)[:, None, None])
    return x, shown.clamp(0, 1).permute(1, 2, 0)


def main():
    from src.evaluate import load_checkpoint
    from src.utils import CLASS_NAMES
    parser = argparse.ArgumentParser(description="Filters and feature maps of a trained CNN")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image", help="image file (default: an official test image)")
    parser.add_argument("--index", type=int, default=0, help="test image index if no --image")
    parser.add_argument("--out_dir", default=os.path.join("report", "figures"))
    args = parser.parse_args()

    model, cfg = load_checkpoint(args.weights, torch.device("cpu"))
    x, shown = load_image(cfg, args.image, args.index)
    maps, logits = capture_feature_maps(model, x)
    pred = logits.argmax(1).item()
    print("Saved", plot_filters(first_stage_layers(model)[0],
                                os.path.join(args.out_dir, "cnn_filters.png")))
    print("Saved", plot_feature_maps(shown, maps, f"{cfg['experiment']}: prediction "
                                     f"'{CLASS_NAMES[pred]}' - first 8 channels of each step",
                                     os.path.join(args.out_dir, "cnn_feature_maps.png")))


if __name__ == "__main__":
    main()
