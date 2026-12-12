"""CNNs for 43-class traffic-sign recognition (Role B).

`CourseBaselineCNN` follows the Week 8 CIFAR-10 example, adapted to 48x48 RGB
images and 43 classes. `TrafficSignCNN` uses stacked 3x3 blocks based on the
Week 7 VGG material. Its BatchNorm, Dropout, classifier-head, and activation
options are compared in `src.cnn_experiments`.

These project implementations use standard PyTorch layers. API references:
Conv2d https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
MaxPool2d https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html
BatchNorm2d https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html
Dropout https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html
AdaptiveAvgPool2d https://pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html
Linear https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
ReLU https://pytorch.org/docs/stable/generated/torch.nn.ReLU.html
LeakyReLU https://pytorch.org/docs/stable/generated/torch.nn.LeakyReLU.html

Run `python -m src.cnn_layers` to print layer sizes and parameter counts using
the course formulas.
"""
import torch.nn as nn

CNN_VARIANTS = ("baseline", "improved")
CNN_HEADS = ("gap", "flatten")
CNN_ACTIVATIONS = ("relu", "leaky_relu")


def make_activation(name: str) -> nn.Module:
    """Week 6 activation functions. Not in-place, so Grad-CAM hooks can read the outputs."""
    if name == "relu":
        return nn.ReLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.01)
    raise ValueError(f"cnn_activation must be one of {CNN_ACTIVATIONS}, got {name!r}")


def conv_output_size(size: int, kernel: int, padding: int = 0, stride: int = 1) -> int:
    """Week 8 lecture formula: O = (I - K + 2P) / S + 1 (rounded down)."""
    return (size - kernel + 2 * padding) // stride + 1


# --------------------------------------------------------------------------- baseline
class CourseBaselineCNN(nn.Module):
    """Week 8 "Simple CNN using CIFAR-10", adapted to 48x48 RGB images and 43 classes.

    The three unpadded 3x3 convolutions and two pooling layers produce an 8x8
    feature map for a 48x48 input.
    """

    def __init__(self, num_classes: int = 43, img_size: int = 48):
        super().__init__()
        # Feature extraction follows the Week 8 convolution and pooling sequence.
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3),          # 3x3 filters, stride 1, no padding
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3),
            nn.ReLU(),                                # Grad-CAM target for the baseline model
        )
        # Calculate the classifier input size with the Week 8 output-size formula.
        size = conv_output_size(img_size, 3) // 2     # conv 1 + pool 1
        size = conv_output_size(size, 3) // 2         # conv 2 + pool 2
        size = conv_output_size(size, 3)              # conv 3
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * size * size, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    @property
    def gradcam_layer(self):
        """Output of the last convolution + ReLU (last feature map before Flatten)."""
        return self.features[-1]


# --------------------------------------------------------------------------- improved
def conv_block(in_ch: int, out_ch: int, dropout: float, bn: bool, activation: str) -> nn.Sequential:
    """Week 7 VGG-style block with two padded 3x3 convolutions, pooling, and Dropout.

    BatchNorm replaces the convolution bias. Identity layers keep module positions
    consistent when BatchNorm is disabled.
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=not bn),
        nn.BatchNorm2d(out_ch) if bn else nn.Identity(),
        make_activation(activation),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=not bn),
        nn.BatchNorm2d(out_ch) if bn else nn.Identity(),
        make_activation(activation),
        nn.MaxPool2d(2),
        nn.Dropout(dropout),
    )


class TrafficSignCNN(nn.Module):
    """Three VGG-style blocks (32, 64, 128 filters) and a configurable classifier head.

    For 48x48 inputs, the blocks produce a 6x6x128 feature map. The GAP head
    reduces it to 128 values. The Flatten head uses all 4,608 values.
    """

    def __init__(self, num_classes: int = 43, dropout: float = 0.3, bn: bool = True,
                 head: str = "gap", activation: str = "relu", img_size: int = 48):
        super().__init__()
        if head not in CNN_HEADS:
            raise ValueError(f"cnn_head must be one of {CNN_HEADS}, got {head!r}")
        self.features = nn.Sequential(
            conv_block(3, 32, dropout / 2, bn, activation),
            conv_block(32, 64, dropout / 2, bn, activation),
            conv_block(64, 128, dropout, bn, activation),
        )
        if head == "gap":
            # one average per feature map: 6x6x128 -> 128 values, no learnable parameters
            self.pool = nn.AdaptiveAvgPool2d(1)
            head_inputs = 128
        else:
            # keep every position of the last feature map (Week 7: flattened input to FC layer)
            self.pool = nn.Identity()
            head_inputs = 128 * (img_size // 8) * (img_size // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(head_inputs, 256),
            make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),              # logits; CrossEntropyLoss applies Softmax
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

    @property
    def gradcam_layer(self):
        """Last activation of the last block (before pooling): 12x12 for 48x48 images."""
        return self.features[-1][5]


def build_cnn(num_classes: int, variant: str = "improved", dropout: float = 0.3,
              img_size: int = 48, bn: bool = True, head: str = "gap",
              activation: str = "relu") -> nn.Module:
    """Factory used by src/models/__init__.py::build_model (options only for 'improved')."""
    if variant == "baseline":
        return CourseBaselineCNN(num_classes, img_size)
    if variant == "improved":
        return TrafficSignCNN(num_classes, dropout, bn, head, activation, img_size)
    raise ValueError(f"cnn_variant must be one of {CNN_VARIANTS}, got {variant!r}")
