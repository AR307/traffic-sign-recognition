"""
Our own ResNet implementation for 48x48 traffic-sign images (Role C).

References:
    1. K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition",
       CVPR 2016. https://arxiv.org/abs/1512.03385 (Sections 3.1-3.3 and Section 4.2 CIFAR-style stem).
    2. AIT202 Week 7 Lecture & Lab Notes (Convolutional Neural Networks & Residual Neural Networks:
       H(x) = F(x) + x, Plain vs. ResNet shortcut connections, Global Average Pooling, and
       CNN/BatchNorm parameter calculation).
    3. PyTorch nn.Module: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html

Design notes:
    - Built from scratch using standard PyTorch `nn.Module` layers (`Conv2d`, `BatchNorm2d`,
      `ReLU`, `AdaptiveAvgPool2d`, `Linear`).
    - Uses a 3x3 stride-1 padding-1 stem for 48x48 traffic-sign crops (avoiding the 7x7 stride-2
      conv + 3x3 stride-2 max-pool ImageNet stem that would shrink 48x48 down to 2x2).
      Across 3 stages, feature-map sizes progress 48x48 -> 48x48 -> 24x24 -> 12x12.
    - Setting `residual=False` constructs the exact Plain network counterpart (H(x) = F(x))
      without skip connections to study vanishing gradients and depth degradation.
    - Setting `imagenet_stem=True` with `widths=(64, 128, 256, 512), blocks=(2, 2, 2, 2),
      num_classes=1000` reproduces the exact ResNet-18 parameter count (`11,689,512`).
"""
from typing import Sequence

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm and ReLU, plus optional shortcut H(x) = F(x) + x."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        residual: bool = True,
    ):
        super().__init__()
        self.residual = residual

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if residual and (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        # Non-inplace ReLU so Grad-CAM backward hooks can read the output tensor safely
        self.out_relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return self.out_relu(out)


class MyResNet(nn.Module):
    """Configurable small-input ResNet / PlainNet built from scratch."""

    def __init__(
        self,
        num_classes: int = 43,
        widths: Sequence[int] = (32, 64, 128),
        blocks: Sequence[int] = (2, 2, 2),
        residual: bool = True,
        imagenet_stem: bool = False,
    ):
        super().__init__()
        if len(widths) != len(blocks) or len(widths) == 0:
            raise ValueError(f"widths ({widths}) and blocks ({blocks}) must be non-empty and equal length")

        if imagenet_stem:
            self.stem = nn.Sequential(
                nn.Conv2d(3, widths[0], kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(widths[0]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, widths[0], kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(widths[0]),
                nn.ReLU(inplace=True),
            )

        stages = []
        in_ch = widths[0]
        for stage_idx, (out_ch, n_blocks) in enumerate(zip(widths, blocks)):
            first_stride = 1 if stage_idx == 0 else 2
            stages.append(self._make_stage(in_ch, out_ch, n_blocks, first_stride, residual))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[-1], num_classes)

    @staticmethod
    def _make_stage(
        in_ch: int, out_ch: int, n_blocks: int, first_stride: int, residual: bool
    ) -> nn.Sequential:
        layers = [BasicBlock(in_ch, out_ch, stride=first_stride, residual=residual)]
        for _ in range(1, n_blocks):
            layers.append(BasicBlock(out_ch, out_ch, stride=1, residual=residual))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = torch.flatten(self.pool(x), 1)
        return self.fc(x)

    @property
    def gradcam_layer(self) -> nn.Module:
        """Last convolutional block output before Global Average Pooling (12x12 for 48x48 input)."""
        return self.stages[-1][-1].out_relu
