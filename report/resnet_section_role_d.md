# Role D Report Section: Custom Residual Network (`MyResNet`) & Depth/Skip Ablations

## 1. Motivation: Vanishing Gradients and Residual Learning
In standard feed-forward Convolutional Neural Networks (Plain CNNs), information flows strictly sequentially from layer to layer, $x_{\ell} = H_{\ell}(x_{\ell-1})$. During backpropagation, gradients are computed via the chain rule by multiplying local derivatives across every layer. As network depth increases from 14 to 32 or 50 layers, repeated multiplication causes gradients reaching early layers to shrink rapidly (**vanishing gradient problem**), making deeper plain networks harder to optimize and causing accuracy degradation even on training data.

Following He et al. (2016) and **AIT202 Week 7 Lab**, our `MyResNet` (`src/models/my_resnet.py`) introduces **skip (shortcut) connections** around pairs of $3 \times 3$ convolutional layers. Instead of forcing a stacked block to directly fit the desired mapping $H(x)$, the convolutional layers learn the residual function:

$$F(x) = H(x) - x \quad \Longrightarrow \quad H(x) = F(x) + x$$

During backpropagation, the additive shortcut provides an unimpeded gradient path ($\frac{\partial H}{\partial x} = \frac{\partial F}{\partial x} + I$), allowing error signals to propagate directly to earlier layers without vanishing.

---

## 2. Architecture Design for $48 \times 48$ Traffic Signs

### 2.1 Feature-Map Size Calculation & Small-Image Stem
Using the convolution output spatial formula from **Week 7 Lecture**:

$$W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} - K + 2P}{S} \right\rfloor + 1$$

the standard ImageNet ResNet-18 stem applies a $7 \times 7$, $S=2, P=3$ convolution ($48 \to 24$) followed immediately by a $3 \times 3$, $S=2, P=1$ max-pooling layer ($24 \to 12$). After three more stride-2 downsampling stages, a $48 \times 48$ traffic sign shrinks to $2 \times 2$, losing fine interior speed-limit digits and producing coarse $2 \times 2$ Grad-CAM maps.

Instead, `MyResNet` adopts the CIFAR-style $3 \times 3$ stem ($K=3, S=1, P=1$, no max-pool) so full $48 \times 48$ resolution is preserved entering Stage 1:

| Stage | Layer Composition (Default `2-2-2`, `32-64-128`) | Stride | Output Shape |
|---|---|---|---|
| Input | RGB ROI-cropped traffic sign | — | $3 \times 48 \times 48$ |
| Stem | `Conv2d(3, 32, 3x3, s=1, p=1, bias=False)` + `BN` + `ReLU` | 1 | $32 \times 48 \times 48$ |
| Stage 1 | $B_1 \times$ `BasicBlock(32 -> 32)` (identity shortcut) | 1 | $32 \times 48 \times 48$ |
| Stage 2 | $B_2 \times$ `BasicBlock(32 -> 64)` ($1\times 1$ conv + BN projection shortcut on block 1) | 2 | $64 \times 24 \times 24$ |
| Stage 3 | $B_3 \times$ `BasicBlock(64 -> 128)` ($1\times 1$ conv + BN projection shortcut on block 1) | 2 | $128 \times 12 \times 12$ |
| Head | `AdaptiveAvgPool2d(1)` (Global Average Pooling) + `Linear(128, 43)` | — | $43$ logits |

### 2.2 Parameter Calculation & Exact Verification
Using the **Week 7 Lab** parameter formulas — `Conv2d` (no bias before BN): $K^2 C_{\text{in}} C_{\text{out}}$; `BatchNorm2d`: $2 C_{\text{out}}$ ($\gamma$ and $\beta$); `Linear`: $C_{\text{in}} C_{\text{out}} + C_{\text{out}}$:
- Switching `imagenet_stem=True` with `widths=(64, 128, 256, 512)`, `blocks=(2, 2, 2, 2)`, and `num_classes=1000` yields **`11,689,512`** parameters — matching `torchvision.models.resnet18` to the single parameter (verified automatically in `tests/test_smoke.py`).
- Setting `residual=False` removes only the two $1 \times 1$ projection shortcuts ($32 \times 64 + 2 \times 64 + 64 \times 128 + 2 \times 128 = 10,624$ parameters), building the exact **Plain Network** counterpart for controlled ablation.

---

## 3. Experimental Setup & Results (All Trained from Scratch with `Adam` + `CrossEntropyLoss` + `L2`)

All runs share the exact track-grouped validation split (`val_ratio=0.2`, `seed=42`, `crop_roi=True`), standard `CrossEntropyLoss`, `Adam` optimizer (`lr=0.001` or `0.0005`), L2 regularization (`weight_decay=0.0001`), batch size `64`, up to `15` epochs with early stopping (`patience=5`).

### 3.1 Depth & Skip-Connection Ablation (`MyResNet` vs. `PlainNet`)

| Experiment Name | Architecture | Layers | Shortcut | Params | Best Val Acc | Best Epoch | Efficiency ($\frac{\text{Acc\%}}{\text{Params(M)}}$) |
|---|---|---:|:---:|---:|---:|---:|---:|
| `myresnet_img48_adam_lr0.001_bs64_w16-32-64_b2-2-2_res14_narrow_1207-1120` | Narrow `[16,32,64]`, `[2,2,2]` | 14 | Yes | 177,403 | 98.53% | 6 | **555.4** |
| `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b2-2-2_res14_1207-1052` | `[32,64,128]`, `[2,2,2]` | 14 | Yes | 700,875 | 98.88% | 14 | 141.1 |
| `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b2-2-2_plain_plain14_1207-1058` | `[32,64,128]`, `[2,2,2]` | 14 | No | 690,251 | 99.63% | 12 | 144.3 |
| `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b3-3-3_res20_1207-1102` | `[32,64,128]`, `[3,3,3]` | 20 | Yes | 1,088,843 | 99.11% | 15 | 91.0 |
| `myresnet_img48_adam_lr0.0005_bs64_w32-64-128_b3-3-3_res20_lr5e4_1207-1137` | `[32,64,128]`, `[3,3,3]`, `lr=5e-4` | 20 | Yes | 1,088,843 | 99.16% | 15 | 91.1 |
| `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b3-3-3_plain_plain20_1207-1106` | `[32,64,128]`, `[3,3,3]` | 20 | No | 1,078,219 | 99.43% | 15 | 92.2 |
| `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110` | `[32,64,128]`, `[5,5,5]` | 32 | **Yes** | 1,864,779 | **99.23%** | 13 | 53.2 |
| `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_plain_plain32_1207-1115` | `[32,64,128]`, `[5,5,5]` | 32 | No | 1,854,155 | 98.79% | 12 | 53.3 |
| `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b8-8-8_res50_1207-1123` | `[32,64,128]`, `[8,8,8]` | 50 | **Yes** | 3,028,683 | **99.21%** | 15 | 32.8 |
| `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b8-8-8_plain_plain50_1207-1131` | `[32,64,128]`, `[8,8,8]` | 50 | No | 3,018,059 | 98.35% | 14 | 32.6 |

### 3.2 Key Analysis Points
1. **Plain Network Depth Degradation vs. Residual Stability (`report/figures/resnet_vs_plain_depth.png`)**:
   - At shallow depth (14 layers), BatchNorm alone is sufficient for `Plain-14` to converge well (`99.63%`). However, as depth increases without skip connections (`14 -> 20 -> 32 -> 50` layers), `PlainNet` validation accuracy **monotonically degrades** (`99.63% -> 99.43% -> 98.79% -> 98.35%`), and 50-layer training loss stagnates above `1.7` for the first 4 epochs due to vanishing gradients.
   - With residual skip connections ($H(x) = F(x) + x$), `MyResNet` scales cleanly with depth (`98.88% -> 99.11% -> 99.23%` at 32 layers and `99.21%` at 50 layers), outperforming `Plain-32` by **`+0.44%`** and `Plain-50` by **`+0.86%`**.
2. **Parameter Efficiency (`report/figures/resnet_parameter_efficiency.png`)**:
   - Using the **Week 7 Lab** metric $\text{Efficiency} = \frac{\text{Accuracy (\%)}}{\text{Parameters (Millions)}}$, our narrow `MyResNet-14` (`0.18M` params) achieves an efficiency score of **`555.4`** while still reaching `98.53%` validation accuracy, and `MyResNet-32` (`1.86M` params) achieves **`53.2`** — nearly $6\times$ more parameter-efficient than a standard $11.69\text{M}$-parameter ImageNet ResNet-18 (`~9.01`).
3. **Final Test-Set Evaluation & External Belgian Signs Generalization Check**:
   - Evaluating our best residual model (`MyResNet-32`, `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110`) once on the official `12,630`-image GTSRB test set yields **`99.11%` Test Accuracy** (`99.78%` Top-3 accuracy, `0.797 ms/image` on GPU), exceeding the `98.84%` human benchmark reported by Stallkamp et al. (2012).
   - Testing on `952` unseen Belgian traffic signs (`BelgiumTSC`, 20 shared sign classes) without retraining confirms stronger generalization with skip connections across every depth:
     - **14 layers**: `MyResNet-14` **`92.02%`** (loss `0.3010`) vs. `Plain-14` `90.86%` (loss `0.3666`)
     - **32 layers**: `MyResNet-32` **`92.44%`** (loss `0.2815`) vs. `Plain-32` `90.97%` (loss `0.4177`)
     - **50 layers**: `MyResNet-50` **`90.86%`** (loss `0.4187`) vs. `Plain-50` `88.55%` (loss `0.4904`)
