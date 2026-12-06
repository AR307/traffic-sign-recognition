"""
Our own ResNet implementation for 48x48 traffic-sign images.  >>> TO BE WRITTEN BY D <<<

Based on: K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition",
CVPR 2016. https://arxiv.org/abs/1512.03385  (read Sections 3.1-3.3 and 4.2 "CIFAR-10").
Write the code yourself from the paper - do NOT copy torchvision or tutorial code.

What the rest of the project expects (src/models/__init__.py calls it like this):

    MyResNet(num_classes=43, widths=(32, 64, 128), blocks=(2, 2, 2), residual=True)

    * input  : tensor (batch, 3, 48, 48)      output: logits (batch, num_classes)
    * widths : number of channels of each stage
    * blocks : number of residual blocks in each stage
    * residual=False builds the SAME network without skip connections (ablation study)
    * property `gradcam_layer` -> the module whose output is the last feature map
      before global average pooling (used by src/gradcam.py)

Suggested structure (CIFAR-style ResNet, because 48x48 images are too small for the
ImageNet stem - a 7x7 stride-2 conv + max-pool would shrink the final map to 2x2):

    class BasicBlock(nn.Module)
        conv3x3(stride) -> BN -> ReLU -> conv3x3 -> BN -> (+ shortcut(x)) -> ReLU
        shortcut = identity, or 1x1 conv (stride) + BN when the shape changes

    class MyResNet(nn.Module)
        stem   : conv3x3 stride 1 -> BN -> ReLU                       48x48
        stage 1: blocks[0] x BasicBlock(widths[0]), stride 1          48x48
        stage 2: blocks[1] x BasicBlock(widths[1]), first stride 2    24x24
        stage 3: blocks[2] x BasicBlock(widths[2]), first stride 2    12x12
        global average pooling -> fully connected (num_classes)

How to check that your implementation is correct (put this in the report!):
    1. tests: `pytest -q` (tests/test_smoke.py has MyResNet tests that run once
       NotImplementedError is gone)
    2. parameter count: add an optional argument (e.g. imagenet_stem=False) that switches
       the stem to the original 7x7 stride-2 conv + 3x3 max-pool. With imagenet_stem=True,
       widths (64,128,256,512), blocks (2,2,2,2) and 1000 classes the count must equal
       torchvision's resnet18: 11,689,512.  (sum(p.numel() for p in model.parameters()))
"""
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 residual: bool = True):
        super().__init__()
        raise NotImplementedError("BasicBlock is not implemented yet (see module docstring)")

    def forward(self, x):
        raise NotImplementedError


class MyResNet(nn.Module):
    def __init__(self, num_classes: int = 43, widths=(32, 64, 128), blocks=(2, 2, 2),
                 residual: bool = True):
        super().__init__()
        raise NotImplementedError("MyResNet is not implemented yet (see module docstring)")

    def forward(self, x):
        raise NotImplementedError

    @property
    def gradcam_layer(self):
        raise NotImplementedError
