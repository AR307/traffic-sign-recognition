"""
Our own ResNet implementation for 48x48 traffic-sign images (with optional SE channel attention
and ImageNet-stem toggle for exact parameter-count verification).

References:
    1. K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition",
       CVPR 2016. https://arxiv.org/abs/1512.03385 (Sections 3.1-3.3 and Section 4.2 CIFAR-style stem).
    2. J. Hu, L. Shen, and G. Sun, "Squeeze-and-Excitation Networks", CVPR 2018.
       https://arxiv.org/abs/1709.01507 (Identity-centered channel recalibration).

Notes on Originality & Design:
    - Written from scratch for 48x48 GTSRB inputs: uses a 3x3 stride-1 stem (no initial 7x7 stride-2
      or max-pool) so spatial resolution progresses 48 -> 48 -> 24 -> 12 across the 3 default stages,
      preserving fine interior speed-limit numerals and yielding a 12x12 Grad-CAM map before pooling.
    - Final block ReLUs are non-inplace (`nn.ReLU(inplace=False)`) so Grad-CAM's full backward hook
      attaches cleanly without view-modification conflicts.
    - Setting `residual=False` builds the identical plain network without skip connections for
      controlled residual ablation experiments.
    - Setting `imagenet_stem=True` with `widths=(64, 128, 256, 512), blocks=(2, 2, 2, 2), num_classes=1000`
      matches torchvision's ResNet-18 parameter count (`11,689,512`) to the single scalar parameter.
"""
from typing import Sequence

import torch
import torch.nn as nn


class SqueezeExcitation(nn.Module):
    """Identity-centered Squeeze-and-Excitation channel gate (`2 * sigmoid(0) = 1.0` at init)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, hidden)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden, channels)
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.relu(self.fc1(self.pool(x).view(b, c)))
        gate = 2.0 * torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * gate


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm, optional SE channel gate, and optional skip shortcut."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        residual: bool = True,
        se: bool = False,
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
        self.se = SqueezeExcitation(out_channels) if se else nn.Identity()

        if residual and (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        # Non-inplace ReLU so Grad-CAM backward hooks can attach safely to the last block output
        self.out_relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        if self.residual:
            out = out + self.shortcut(x)
        return self.out_relu(out)


class MyResNet(nn.Module):
    """Configurable small-stem ResNet / PlainNet / SE-ResNet built from scratch."""

    def __init__(
        self,
        num_classes: int = 43,
        widths: Sequence[int] = (32, 64, 128),
        blocks: Sequence[int] = (2, 2, 2),
        residual: bool = True,
        imagenet_stem: bool = False,
        se: bool = False,
        dropout: float = 0.0,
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
            stride = 1 if stage_idx == 0 else 2
            stages.append(self._make_stage(in_ch, out_ch, n_blocks, stride, residual, se))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(widths[-1], num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_stage(
        in_ch: int, out_ch: int, n_blocks: int, first_stride: int, residual: bool, se: bool
    ) -> nn.Sequential:
        layers = [BasicBlock(in_ch, out_ch, stride=first_stride, residual=residual, se=se)]
        for _ in range(1, n_blocks):
            layers.append(BasicBlock(out_ch, out_ch, stride=1, residual=residual, se=se))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.drop(x))

    @property
    def gradcam_layer(self) -> nn.Module:
        """Output ReLU of the final BasicBlock (12x12 for 48x48 input with 3 stages)."""
        return self.stages[-1][-1].out_relu
