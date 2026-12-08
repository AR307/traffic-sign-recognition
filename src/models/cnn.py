"""
CNN models built from scratch (Role B).

Two variants are compared in the report ("Baseline CNN -> Improved CNN"):

    baseline  BaselineCNN     - deliberately simple LeNet/VGG-style network:
                                2 x (3x3 conv -> ReLU -> 2x2 max-pool), then a large fully
                                connected classifier on the flattened feature map.
                                No BatchNorm, no Dropout, no global average pooling.
    improved  TrafficSignCNN  - 3 blocks of (conv-BN-ReLU) x 2 + max-pool + Dropout,
                                global average pooling and a small classifier head.

Each change from baseline to improved has one purpose that can be tested experimentally:
    * deeper (3 blocks, 6 conv layers)  -> larger receptive field, more abstract features
    * BatchNorm after every conv        -> stabilises / speeds up training (Ioffe & Szegedy, 2015)
    * Dropout                           -> regularisation against over-fitting (Srivastava et al., 2014)
    * Global average pooling            -> replaces the 9,216 x 128 fully connected layer, so the
                                           improved CNN has ~4x FEWER parameters (Lin et al., 2014)

Both keep a 12x12 feature map (for a 48x48 input) as the Grad-CAM target, so heat-maps have
the same resolution for both variants (and for MyResNet).

References:
    S. Ioffe, C. Szegedy, "Batch Normalization", ICML 2015. https://arxiv.org/abs/1502.03167
    N. Srivastava et al., "Dropout", JMLR 15, 2014. https://jmlr.org/papers/v15/srivastava14a.html
    M. Lin, Q. Chen, S. Yan, "Network In Network", ICLR 2014. https://arxiv.org/abs/1312.4400
"""
import torch.nn as nn

CNN_VARIANTS = ("baseline", "improved")


class BaselineCNN(nn.Module):
    """Simple baseline: 2 conv layers + flatten + 2 fully connected layers (~1.2 M params).

    48x48x3 -> conv 32 -> pool -> 24x24x32 -> conv 64 -> pool -> 12x12x64 -> flatten (9,216)
            -> FC 128 -> FC num_classes
    ReLUs are not in-place so that Grad-CAM's backward hook can be attached safely.
    """

    def __init__(self, num_classes: int = 43, img_size: int = 48, hidden: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),    # 48x48x32
            nn.ReLU(),
            nn.MaxPool2d(2),                               # 24x24x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),   # 24x24x64
            nn.ReLU(),
            nn.MaxPool2d(2),                               # 12x12x64  <- Grad-CAM target
        )
        flat = 64 * (img_size // 4) * (img_size // 4)      # 9,216 for 48x48 inputs
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    @property
    def gradcam_layer(self):
        """Last max-pool (12x12x64 for 48x48 inputs): the last feature map before the
        classifier, same resolution as the improved CNN and MyResNet."""
        return self.features[-1]


def conv_block(in_ch: int, out_ch: int, dropout: float) -> nn.Sequential:
    """Two 3x3 conv layers + BatchNorm + ReLU, then 2x2 max-pool and Dropout.

    bias=False because the following BatchNorm has its own shift (beta) parameter.
    ReLUs are not in-place so that Grad-CAM's backward hook can be attached to them.
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(dropout),
    )


class TrafficSignCNN(nn.Module):
    """Improved CNN: 3 conv blocks (32-64-128 channels) + global average pooling (~0.33 M params).

    48x48 -> block1 -> 24x24 -> block2 -> 12x12 -> block3 -> 6x6 -> GAP -> FC 256 -> FC classes
    Dropout is lighter in the early blocks (dropout / 2), where features are more generic.
    """

    def __init__(self, num_classes: int = 43, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, dropout / 2),
            conv_block(32, 64, dropout / 2),
            conv_block(64, 128, dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)          # global average pooling, any input size
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

    @property
    def gradcam_layer(self):
        """Last ReLU of the last conv block (after BN + ReLU, before pooling), used by
        Grad-CAM. Spatial size = input / 4, e.g. 12x12 for 48x48 images."""
        return self.features[-1][5]


def build_cnn(num_classes: int, variant: str = "improved", dropout: float = 0.3,
              img_size: int = 48) -> nn.Module:
    """Factory used by src/models/__init__.py::build_model."""
    if variant == "baseline":
        return BaselineCNN(num_classes, img_size)
    if variant == "improved":
        return TrafficSignCNN(num_classes, dropout)
    raise ValueError(f"cnn_variant must be one of {CNN_VARIANTS}, got {variant!r}")
