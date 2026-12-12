"""
Layer-by-layer table of a CNN: output size and number of parameters, both computed with the
formulas taught in AIT202 and checked against PyTorch's own count (report: Implementation).

Formulas used (Week 7 lab "Parameter Calculation Reference Table", Week 8 lecture):
    output size   O = (I - K + 2P) / S + 1                 (convolution and max-pooling)
    Conv2d        (K x K x C_in + 1) x C_out              (+1 = one bias per filter;
                  K x K x C_in x C_out                     without bias when BatchNorm follows)
    BatchNorm     2 x C                                    (gamma and beta per channel)
    Linear        inputs x outputs + outputs
    ReLU / Pooling / Dropout / Flatten: 0 parameters

Usage:
    python -m src.cnn_layers                              # Week 8 baseline and improved CNN
    python -m src.cnn_layers --weights weights/<experiment>.pt
Output: printed tables + report/tables/cnn_layers_<name>.md
"""
import argparse
import os

import torch
import torch.nn as nn

from src.models import build_model
from src.utils import load_config

LEAF_TYPES = (nn.Conv2d, nn.BatchNorm2d, nn.Linear, nn.ReLU, nn.LeakyReLU, nn.MaxPool2d,
              nn.Dropout, nn.Flatten, nn.AdaptiveAvgPool2d)


def formula_params(module: nn.Module) -> int:
    """Number of learnable parameters with the course formulas (not with PyTorch)."""
    if isinstance(module, nn.Conv2d):
        k_h, k_w = module.kernel_size
        weights = k_h * k_w * module.in_channels * module.out_channels
        return weights + (module.out_channels if module.bias is not None else 0)
    if isinstance(module, nn.BatchNorm2d):
        return 2 * module.num_features
    if isinstance(module, nn.Linear):
        return module.in_features * module.out_features + module.out_features
    return 0


def size_formula(module: nn.Module, in_size: int) -> str:
    """The output-size formula with the numbers filled in, for conv and max-pooling layers."""
    if isinstance(module, (nn.Conv2d, nn.MaxPool2d)):
        k = module.kernel_size[0] if isinstance(module.kernel_size, tuple) else module.kernel_size
        p = module.padding[0] if isinstance(module.padding, tuple) else module.padding
        s = module.stride[0] if isinstance(module.stride, tuple) else module.stride
        out = (in_size - k + 2 * p) // s + 1
        return f"({in_size} - {k} + 2x{p}) / {s} + 1 = {out}"
    return ""


def describe(module: nn.Module) -> str:
    if isinstance(module, nn.Conv2d):
        k = module.kernel_size[0]
        return (f"Conv2d {k}x{k}, {module.in_channels}->{module.out_channels}, "
                f"pad {module.padding[0]}{'' if module.bias is not None else ', no bias'}")
    if isinstance(module, nn.BatchNorm2d):
        return f"BatchNorm2d ({module.num_features})"
    if isinstance(module, nn.Linear):
        return f"Linear {module.in_features}->{module.out_features}"
    if isinstance(module, nn.MaxPool2d):
        return "MaxPool2d 2x2"
    if isinstance(module, nn.Dropout):
        return f"Dropout p={module.p:g}"
    if isinstance(module, nn.AdaptiveAvgPool2d):
        return "Global average pooling"
    return type(module).__name__


def layer_table(model: nn.Module, img_size: int = 48) -> list:
    """One row per layer, in forward order: name, layer, output shape, size formula, params."""
    rows, hooks = [], []

    def hook(name):
        def fn(module, inputs, output):
            in_size = inputs[0].shape[-1] if inputs[0].dim() == 4 else None
            shape = "x".join(str(d) for d in output.shape[1:])
            if output.dim() == 4:
                shape = f"{output.shape[2]}x{output.shape[3]}x{output.shape[1]}"
            rows.append(dict(name=name, layer=describe(module), output=shape,
                             formula=size_formula(module, in_size) if in_size else "",
                             params=formula_params(module),
                             torch_params=sum(p.numel() for p in module.parameters(recurse=False))))
        return fn

    try:
        for name, module in model.named_modules():
            if isinstance(module, LEAF_TYPES):
                hooks.append(module.register_forward_hook(hook(name)))
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, img_size, img_size))
    finally:
        for handle in hooks:
            handle.remove()
    return rows


def to_markdown(rows: list, title: str) -> str:
    total = sum(r["params"] for r in rows)
    lines = [f"### {title}", "",
             "| # | Layer | Output (H x W x C) | Output size formula | Parameters |",
             "|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | {r['layer']} | {r['output']} | {r['formula']} | {r['params']:,} |")
    lines.append(f"| | **Total** | | | **{total:,}** |")
    return "\n".join(lines) + "\n"


def check(rows: list, model: nn.Module) -> None:
    """The course formulas must give exactly the PyTorch parameter count."""
    formula_total = sum(r["params"] for r in rows)
    torch_total = sum(p.numel() for p in model.parameters())
    for r in rows:
        assert r["params"] == r["torch_params"], f"formula mismatch in {r['name']}"
    assert formula_total == torch_total, (formula_total, torch_total)


def main():
    parser = argparse.ArgumentParser(description="CNN layer table with course formulas")
    parser.add_argument("--weights", help="checkpoint; default: Week 8 baseline and improved CNN")
    parser.add_argument("--out_dir", default=os.path.join("report", "tables"))
    args = parser.parse_args()

    if args.weights:
        ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
        models = [(os.path.splitext(os.path.basename(args.weights))[0], ckpt["config"])]
    else:
        base = load_config()
        models = [("week8_baseline", dict(base, model="cnn", cnn_variant="baseline")),
                  ("improved", dict(base, model="cnn", cnn_variant="improved"))]
    os.makedirs(args.out_dir, exist_ok=True)
    for name, cfg in models:
        model = build_model(cfg)
        rows = layer_table(model, cfg["img_size"])
        check(rows, model)
        text = to_markdown(rows, f"{name} ({cfg['img_size']}x{cfg['img_size']}x3 input)")
        path = os.path.join(args.out_dir, f"cnn_layers_{name}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(text)
        print(f"Formula total = PyTorch total = {sum(r['params'] for r in rows):,}  -> {path}\n")


if __name__ == "__main__":
    main()
