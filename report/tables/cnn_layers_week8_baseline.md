### week8_baseline (48x48x3 input)

| # | Layer | Output (H x W x C) | Output size formula | Parameters |
|---|---|---|---|---|
| 1 | Conv2d 3x3, 3->32, pad 0 | 46x46x32 | (48 - 3 + 2x0) / 1 + 1 = 46 | 896 |
| 2 | ReLU | 46x46x32 |  | 0 |
| 3 | MaxPool2d 2x2 | 23x23x32 | (46 - 2 + 2x0) / 2 + 1 = 23 | 0 |
| 4 | Conv2d 3x3, 32->64, pad 0 | 21x21x64 | (23 - 3 + 2x0) / 1 + 1 = 21 | 18,496 |
| 5 | ReLU | 21x21x64 |  | 0 |
| 6 | MaxPool2d 2x2 | 10x10x64 | (21 - 2 + 2x0) / 2 + 1 = 10 | 0 |
| 7 | Conv2d 3x3, 64->64, pad 0 | 8x8x64 | (10 - 3 + 2x0) / 1 + 1 = 8 | 36,928 |
| 8 | ReLU | 8x8x64 |  | 0 |
| 9 | Flatten | 4096 |  | 0 |
| 10 | Linear 4096->64 | 64 |  | 262,208 |
| 11 | ReLU | 64 |  | 0 |
| 12 | Linear 64->43 | 43 |  | 2,795 |
| | **Total** | | | **321,323** |
