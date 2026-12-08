### improved (48x48x3 input)

| # | Layer | Output (H x W x C) | Output size formula | Parameters |
|---|---|---|---|---|
| 1 | Conv2d 3x3, 3->32, pad 1, no bias | 48x48x32 | (48 - 3 + 2x1) / 1 + 1 = 48 | 864 |
| 2 | BatchNorm2d (32) | 48x48x32 |  | 64 |
| 3 | ReLU | 48x48x32 |  | 0 |
| 4 | Conv2d 3x3, 32->32, pad 1, no bias | 48x48x32 | (48 - 3 + 2x1) / 1 + 1 = 48 | 9,216 |
| 5 | BatchNorm2d (32) | 48x48x32 |  | 64 |
| 6 | ReLU | 48x48x32 |  | 0 |
| 7 | MaxPool2d 2x2 | 24x24x32 | (48 - 2 + 2x0) / 2 + 1 = 24 | 0 |
| 8 | Dropout p=0.15 | 24x24x32 |  | 0 |
| 9 | Conv2d 3x3, 32->64, pad 1, no bias | 24x24x64 | (24 - 3 + 2x1) / 1 + 1 = 24 | 18,432 |
| 10 | BatchNorm2d (64) | 24x24x64 |  | 128 |
| 11 | ReLU | 24x24x64 |  | 0 |
| 12 | Conv2d 3x3, 64->64, pad 1, no bias | 24x24x64 | (24 - 3 + 2x1) / 1 + 1 = 24 | 36,864 |
| 13 | BatchNorm2d (64) | 24x24x64 |  | 128 |
| 14 | ReLU | 24x24x64 |  | 0 |
| 15 | MaxPool2d 2x2 | 12x12x64 | (24 - 2 + 2x0) / 2 + 1 = 12 | 0 |
| 16 | Dropout p=0.15 | 12x12x64 |  | 0 |
| 17 | Conv2d 3x3, 64->128, pad 1, no bias | 12x12x128 | (12 - 3 + 2x1) / 1 + 1 = 12 | 73,728 |
| 18 | BatchNorm2d (128) | 12x12x128 |  | 256 |
| 19 | ReLU | 12x12x128 |  | 0 |
| 20 | Conv2d 3x3, 128->128, pad 1, no bias | 12x12x128 | (12 - 3 + 2x1) / 1 + 1 = 12 | 147,456 |
| 21 | BatchNorm2d (128) | 12x12x128 |  | 256 |
| 22 | ReLU | 12x12x128 |  | 0 |
| 23 | MaxPool2d 2x2 | 6x6x128 | (12 - 2 + 2x0) / 2 + 1 = 6 | 0 |
| 24 | Dropout p=0.3 | 6x6x128 |  | 0 |
| 25 | Global average pooling | 1x1x128 |  | 0 |
| 26 | Flatten | 128 |  | 0 |
| 27 | Linear 128->256 | 256 |  | 33,024 |
| 28 | ReLU | 256 |  | 0 |
| 29 | Dropout p=0.3 | 256 |  | 0 |
| 30 | Linear 256->43 | 43 |  | 11,051 |
| | **Total** | | | **331,531** |
