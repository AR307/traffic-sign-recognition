"""
Multi-Scale Convolutional Neural Network inspired by Sermanet & LeCun (IJCNN 2011).

Reference:
    P. Sermanet and Y. LeCun, "Traffic sign recognition with multi-scale convolutional networks",
    IJCNN 2011. https://doi.org/10.1109/IJCNN.2011.6033589

Fuses mid-level Stage-2 chromatic/border features (24x24 -> 2x2 pooled) directly with high-level
Stage-3 semantic features (12x12 -> 2x2 pooled) before classification, while exposing a 12x12
`gradcam_layer` compatible with `src/gradcam.py`.
"""
import torch
import torch.nn as nn


class MultiScaleCNN(nn.Module):
    def __init__(self, num_classes: int = 43, dropout: float = 0.3):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ELU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ELU(inplace=True),
            nn.MaxPool2d(2),  # 48 -> 24
            nn.Dropout2d(dropout * 0.4),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ELU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ELU(inplace=True),
            nn.MaxPool2d(2),  # 24 -> 12
            nn.Dropout2d(dropout * 0.6),
        )
        # Stride-1 refinement at 12x12 so Grad-CAM retains crisp 12x12 spatial localization
        self.stage3 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ELU(),
            nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ELU(),  # non-inplace for Grad-CAM backward hook (12x12)
        )
        self.pool_mid = nn.AdaptiveAvgPool2d((2, 2))
        self.pool_high = nn.AdaptiveAvgPool2d((2, 2))

        fused_dim = (96 + 192) * 2 * 2
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 384),
            nn.BatchNorm1d(384),
            nn.ELU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        fused = torch.cat([self.pool_mid(f2).flatten(1), self.pool_high(f3).flatten(1)], dim=1)
        return self.classifier(fused)

    @property
    def gradcam_layer(self) -> nn.Module:
        """Last ELU of Stage 3 (12x12 spatial map for 48x48 input)."""
        return self.stage3[-1]
