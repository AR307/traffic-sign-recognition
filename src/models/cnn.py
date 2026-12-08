"""
CNN models built from scratch for 43-class traffic-sign recognition (Role B).

Both models are designed only with concepts taught in AIT202 (Dr. Rutab Marriam):

  baseline  CourseBaselineCNN - the "Simple CNN using CIFAR-10" from the Week 8 lecture
            (Conv 32 -> MaxPool -> Conv 64 -> MaxPool -> Conv 64 -> Flatten -> Dense 64 -> output),
            adapted to 48x48 RGB inputs and 43 output classes. No padding, as in the lecture.

  improved  TrafficSignCNN    - a deeper VGG-style network (Week 7 lab, VGG-16):
            3 blocks of two stacked 3x3 convolutions with padding 1, feature-map size halved and the
            number of filters doubled after every block, plus the following options (each one is an
            experiment in src/cnn_experiments.py, "step-by-step improvement"):
              bn         Batch Normalization after every convolution  (Week 7: used in ResNet blocks;
                         Week 7 parameter table: 2 x C learnable parameters, gamma and beta)
              dropout    Dropout regularisation                       (Week 4: Regularization)
              head       "gap" = global average pooling before a small fully connected layer, or
                         "flatten" = flatten the whole feature map    (Week 7: architecture comparison
                         table lists Global Average Pooling; Week 7 lecture: fully connected layers on
                         large inputs need many weights -> more memory and more over-fitting)
              activation "relu" or "leaky_relu"                       (Week 6: activation functions)

Every layer type used here is a standard PyTorch layer (Week 6: torch.nn building blocks):
  Conv2d            https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
  MaxPool2d         https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html
  BatchNorm2d       https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html
  Dropout           https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html
  AdaptiveAvgPool2d https://pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html
  Linear            https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
  ReLU / LeakyReLU  https://pytorch.org/docs/stable/generated/torch.nn.ReLU.html
                    https://pytorch.org/docs/stable/generated/torch.nn.LeakyReLU.html
The architectures and the code were written for this project.

Layer-by-layer output sizes and parameter counts (computed with the Week 7 / Week 8 formulas):
    python -m src.cnn_layers
"""
import torch.nn as nn

CNN_VARIANTS = ("baseline", "improved")
CNN_HEADS = ("gap", "flatten")
CNN_ACTIVATIONS = ("relu", "leaky_relu")


def make_activation(name: str) -> nn.Module:
    """Week 6 activation functions. Not in-place, so Grad-CAM hooks can read the outputs."""
    if name == "relu":
        return nn.ReLU()                       # max(0, x)
    if name == "leaky_relu":
        return nn.LeakyReLU(0.01)              # small slope for x < 0 ("dying ReLU" problem)
    raise ValueError(f"cnn_activation must be one of {CNN_ACTIVATIONS}, got {name!r}")


def conv_output_size(size: int, kernel: int, padding: int = 0, stride: int = 1) -> int:
    """Week 8 lecture formula: O = (I - K + 2P) / S + 1 (rounded down)."""
    return (size - kernel + 2 * padding) // stride + 1


# --------------------------------------------------------------------------- baseline
class CourseBaselineCNN(nn.Module):
    """Week 8 lecture "Simple CNN using CIFAR-10", adapted to 48x48x3 inputs and 43 classes.

    Lecture model (TensorFlow/Keras):
        Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2) -> Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2)
        -> Conv2D(64, 3x3, ReLU) -> Flatten -> Dense(64, ReLU) -> Dense(10 logits)
    Here the same layers are written in PyTorch. Keras uses no padding by default, so every
    3x3 convolution shrinks the feature map by 2 pixels:
        48x48x3 -> conv 46x46x32 -> pool 23x23x32 -> conv 21x21x64 -> pool 10x10x64
                -> conv 8x8x64 -> flatten 4,096 -> Dense 64 -> Dense 43
    """

    def __init__(self, num_classes: int = 43, img_size: int = 48):
        super().__init__()
        # Feature extraction: convolution (filters learned by back-propagation), ReLU, pooling
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3),          # 3x3 filters, stride 1, no padding
            nn.ReLU(),
            nn.MaxPool2d(2),                          # keeps the strongest response in each 2x2
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3),
            nn.ReLU(),                                # <- Grad-CAM target (8x8 for 48x48 input)
        )
        # Feature-map size after the layers above, with the Week 8 output-size formula
        size = conv_output_size(img_size, 3) // 2     # conv 1 + pool 1
        size = conv_output_size(size, 3) // 2         # conv 2 + pool 2
        size = conv_output_size(size, 3)              # conv 3
        # Classification: Flatten turns the 3-D feature maps into a 1-D vector for Dense layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * size * size, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),               # logits; CrossEntropyLoss applies Softmax
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    @property
    def gradcam_layer(self):
        """Output of the last convolution + ReLU (last feature map before Flatten)."""
        return self.features[-1]


# --------------------------------------------------------------------------- improved
def conv_block(in_ch: int, out_ch: int, dropout: float, bn: bool, activation: str) -> nn.Sequential:
    """VGG-style block (Week 7): two stacked 3x3 convolutions + 2x2 max-pooling + Dropout.

    * Two stacked 3x3 convolutions cover a 5x5 receptive field with fewer parameters than one
      5x5 filter and one more non-linearity (Week 7 lecture, "Why many CNN architectures use 3x3").
    * padding=1 keeps the width and height unchanged, so only pooling reduces the size
      (Week 7 lecture: padding stops the border pixels from being lost).
    * With BatchNorm the convolution needs no bias, because BatchNorm has its own shift (beta).
      Without BatchNorm an Identity layer keeps the same layer positions (same parameter names).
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
    """Improved CNN: 3 VGG-style blocks (32 -> 64 -> 128 filters) + classifier head.

        48x48x3 -> block 1 -> 24x24x32 -> block 2 -> 12x12x64 -> block 3 -> 6x6x128
                -> head "gap":     global average pooling -> 128 -> Dense 256 -> Dense 43
                   head "flatten": flatten 6x6x128 = 4,608 -> Dense 256 -> Dense 43
    As in VGG-16 (Week 7 lab), the feature map is halved and the number of filters doubled
    after every block. Dropout is lighter in the first two blocks (dropout / 2).
    The default (bn=True, dropout=0.3, head="gap", activation="relu") is the reference model.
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
