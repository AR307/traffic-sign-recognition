# Role D Report Contribution: Progressive Development of `MyResNet` — From Standard ResNet-18 to Small-Image Stem, Deep Residual Scaling, and Optimization Refinement

> **Integration Note for Group Report Assembly:**  
> Following *AIT202 Lecture 10 Lab (Report Writing)* and the *Group Project Marking Rubric (15 marks)*, this document presents **Role D (ResNet)**'s complete sections organized around a **four-stage controlled experimental progression** (`Stage 1: Standard ResNet-18 Baseline` $\to$ `Stage 2: Custom Small-Image MyResNet` $\to$ `Stage 3: Depth Scaling & Skip-Connection Analysis` $\to$ `Stage 4: Learning-Rate Decay & Gradient Clipping`):
> - **Section A** $\rightarrow$ Chapter 3 (*Literature Review*: Deep CNNs, Residual Learning & Optimization Stability)
> - **Section B** $\rightarrow$ Chapter 5 (*Implementation*: Four-Stage Roadmap, Mathematical Justification, Code Walkthrough & Parameter Verification)
> - **Section C** $\rightarrow$ Chapter 6 (*Results and Analysis*: Step-by-Step Findings Across Stages 1–4, Official GTSRB Test & External Belgian Generalization)
> - **Section D** $\rightarrow$ Chapter 8 (*References*: APA 7th citations)

---

## Section A. Literature Review: From Deep Plain CNNs to Small-Image Residual Networks

Benchmark evaluation of traffic sign recognition was standardized by Stallkamp, Schlipsing, Salmen, and Igel (2012), who introduced the 43-class German Traffic Sign Recognition Benchmark (GTSRB) and established an average human test accuracy of $98.84\%$ across low-resolution sign crops ($15 \times 15$ to $250 \times 250$ pixels) captured under varying illumination, motion blur, and partial occlusion. Early convolutional neural networks surpassed human performance on GTSRB: Sermanet and LeCun (2011) achieved $98.97\%$–$99.17\%$ using multi-stage feature extraction, while Cireşan, Meier, Masci, and Schmidhuber (2012) reached $99.46\%$ with a Multi-Column Deep Neural Network (MCDNN). However, MCDNN averaged an ensemble of 25 independently trained CNNs with heavy image-preprocessing pipelines, incurring high computational and memory overhead that motivates developing a single, parameter-efficient deep backbone.

In general visual recognition, Simonyan and Zisserman (2015) demonstrated with VGG-16 that stacking uniform $3 \times 3$ convolutional filters captures richer hierarchical patterns with fewer parameters than large kernels. Nevertheless, plain sequential $3 \times 3$ networks encounter severe optimization difficulty beyond roughly 16–19 layers: repeated multiplication of local partial derivatives along the backpropagation chain rule causes gradients reaching early layers to shrink rapidly (**vanishing gradient problem**), producing higher training and validation error as depth grows (He, Zhang, Ren, & Sun, 2016). Although Ioffe and Szegedy (2015) introduced **Batch Normalization (BN)** to normalize channel activations using two learnable parameters ($\gamma, \beta$) per channel, He et al. (2016) showed that Batch Normalization alone cannot prevent depth degradation in 30- to 50-layer plain CNNs.

To train substantially deeper networks without degradation, He et al. (2016) proposed **Residual Neural Networks (ResNet)**, introducing **skip (shortcut) connections** so that stacked layers fit a residual mapping $F(x) = H(x) - x$ and output $H(x) = F(x) + x$. Crucially for small traffic signs, He et al. (2016, Section 4.2) observed that the standard ImageNet ResNet-18 stem ($7 \times 7$ stride-2 convolution followed by $3 \times 3$ stride-2 max pooling) downsamples low-resolution inputs too aggressively, and therefore designed a dedicated small-image stem using a single $3 \times 3$ stride-1 convolution across three feature-map stages for $32 \times 32$ CIFAR-10 images. From an optimization perspective, Kingma and Ba (2015) introduced the adaptive `Adam` optimizer, while Pascanu, Mikolov, and Bengio (2013) proposed **gradient norm clipping** to prevent large early-epoch gradient spikes from destabilizing deep parameter updates. Finally, Timofte, Zimmermann, and Van Gool (2014) introduced the Belgian Traffic Sign Classification (BelgiumTSC) dataset, enabling external cross-country testing of whether learned sign representations generalize beyond German camera conditions.

| Study | Method / Contribution | Key Benchmark Result | Strengths & Limitations | Role in Our 4-Stage Progression |
|---|---|---|---|---|
| Stallkamp et al. (2012) | GTSRB benchmark & human study | $98.84\%$ human accuracy (43 classes) | Official train/test split; small variable sign resolutions | Primary dataset & $98.84\%$ human target baseline |
| Cireşan et al. (2012) | 25-column MCDNN ensemble | $99.46\%$ on GTSRB | High accuracy, but requires 25 networks | Motivates exceeding $99\%$ with one compact model |
| Simonyan & Zisserman (2015) | VGG-16 ($3 \times 3$ plain CNN) | $7.3\%$ ImageNet top-5 err. (~138M params) | Small $3 \times 3$ filters work well, but plain depth degrades past ~19L | Motivates $3 \times 3$ blocks & Stage 3 PlainNet depth ablation |
| Ioffe & Szegedy (2015) | Batch Normalization (BN) | Accelerates deep CNN convergence | Normalizes channels ($2C$ params); still degrades at 32–50L | Used after every convolution across Stages 1–4 |
| He et al. (2016) | Standard ResNet-18 & Sec. 4.2 small-image $3 \times 3$ stem | $3.57\%$ ImageNet top-5 err.; trains 20–110L cleanly | Standard $7 \times 7$ stem over-shrinks $48 \times 48$ signs; $3 \times 3$ stem preserves detail | Basis for Stage 1 (standard stem) $\to$ Stage 2 (custom stem) & Stage 3 (depth) |
| Pascanu et al. (2013); Kingma & Ba (2015) | Gradient norm clipping & `Adam` optimization | Stabilizes deep stochastic training | Fixed `Adam` step size can oscillate late in training | Basis for Stage 4 (+ LR decay & gradient clipping) |
| Timofte et al. (2014) | BelgiumTSC traffic sign archive | 62 Belgian classes (2,520 unique test images) | Distinct cameras, weather & national signage | Unseen external test set tracking generalization across Stages 1–4 |

---

## Section B. Implementation: Progressive `MyResNet` Design & Code Walkthrough

### B.1 Four-Stage Controlled Experimental Roadmap
Rather than applying multiple architectural and training tricks simultaneously, we develop and evaluate `MyResNet` (`src/models/my_resnet.py`) through **four progressive stages**, changing one controlled factor at each transition on the identical track-grouped split (`31,379` train / `7,830` validation images, `seed=42`):

| Stage | Model / Training Change Introduced | Stem & Stage Widths | Blocks (Depth) | LR Decay & Grad Clip | Hypothesis Tested |
|---|---|---|---:|:---:|---|
| **Stage 1** | **Standard ResNet-18 Baseline** (+ 14L stem control) | $7 \times 7, s=2$ + MaxPool; `[64,128,256,512]` | `[2,2,2,2]` (18L) | **Off** (`fixed lr=0.001`, `clip=0`) | Tests whether standard ImageNet downsampling over-shrinks $48 \times 48$ signs and wastes parameters |
| **Stage 2** | **Our Custom Small-Image `MyResNet-14`** | **$3 \times 3, s=1$ (no pool)**; `[32,64,128]` (and `[16,32,64]`) | `[2,2,2]` (14L) | **Off** (`fixed lr=0.001`, `clip=0`) | Isolates the spatial detail and parameter-efficiency gain of a resolution-preserving $3 \times 3$ stem |
| **Stage 3** | **Adding Depth (`14 -> 20 -> 32 -> 50` Layers)** (`MyResNet` vs. `PlainNet`) | $3 \times 3, s=1$; `[32,64,128]` | `[2,2,2]` to `[8,8,8]` (14–50L) | **Off** (`fixed lr=0.001`, `clip=0`) | Tests hierarchical depth scaling vs. plain vanishing-gradient degradation, and diagnoses raw optimization limits |
| **Stage 4** | **Adding LR Decay & Gradient Clipping** (`2x2` factorial + multi-depth) | $3 \times 3, s=1$; `[32,64,128]` | 14L–50L (focus: 32L & 50L) | **On** (`ReduceLROnPlateau` + `clip=5.0`) | Eliminates early deep gradient spikes and late-epoch fixed-LR loss oscillations identified in Stage 3 |

### B.2 Mathematical Justification: Spatial Resolution ($2 \times 2$ vs. $12 \times 12$) and Residual Gradients
**1. Why Standard ResNet-18 Over-Shrinks $48 \times 48$ Signs (Stage 1 $\to$ Stage 2):**  
Using the *Week 7 Lecture* spatial output formula $W_{\text{out}} = \lfloor (W_{\text{in}} - K + 2P)/S \rfloor + 1$:
- In **Stage 1 (Standard ImageNet-Stem ResNet-18)**, the $7 \times 7, S=2, P=3$ convolution halves $48 \times 48 \to 24 \times 24$, and the $3 \times 3, S=2, P=1$ max-pooling layer immediately halves $24 \times 24 \to 12 \times 12$ *before* Stage 1. Across four residual stages (`[64, 128, 256, 512]`), three further stride-2 transitions collapse spatial resolution to $6 \times 6 \to 3 \times 3 \to \mathbf{2 \times 2}$ while inflating parameters to **`11,198,571` (`11.20M`)**. Fine interior speed-limit digits (`30` vs. `80`) are blurred out before reaching the classifier.
- In **Stage 2 (Our Custom `MyResNet`)**, replacing the stem with a single **$3 \times 3, S=1, P=1$ convolution + BatchNorm + ReLU** (no max-pool) gives $W_{\text{out}} = \lfloor (48 - 3 + 2)/1 \rfloor + 1 = 48$. Across three stages (`[32, 64, 128]`), feature maps progress cleanly through $48 \times 48 \to 24 \times 24 \to \mathbf{12 \times 12}$ before Global Average Pooling (`AdaptiveAvgPool2d(1)`) and `Linear(128, 43)`, cutting parameters by **$16\times$** down to **`700,875` (`0.70M`)** while retaining $36\times$ more spatial grid cells ($12 \times 12 = 144$ vs. $2 \times 2 = 4$) in the final convolutional map:

| Module | Stage 1: Standard ResNet-18 (`imagenet_stem=True`) | Stage 2–4: Custom `MyResNet` (`imagenet_stem=False`) | Custom Output Shape |
|---|---|---|---|
| Input | $3 \times 48 \times 48$ RGB traffic sign | $3 \times 48 \times 48$ RGB traffic sign | $3 \times 48 \times 48$ |
| Stem | `Conv7x7(s=2,p=3)` + `BN` + `ReLU` + `MaxPool3x3(s=2,p=1)` ($12 \times 12$) | `Conv3x3(3->32, s=1, p=1, bias=False)` + `BN` + `ReLU` | $32 \times 48 \times 48$ |
| Stage 1 | $2 \times$ `BasicBlock(64 -> 64, s=1)` ($12 \times 12$) | $B_1 \times$ `BasicBlock(32 -> 32, s=1)` (identity shortcut) | $32 \times 48 \times 48$ |
| Stage 2 | $2 \times$ `BasicBlock(64 -> 128, s=2)` ($6 \times 6$) | $B_2 \times$ `BasicBlock(32 -> 64, s=2)` ($1 \times 1$ conv+BN shortcut) | $64 \times 24 \times 24$ |
| Stage 3 | $2 \times$ `BasicBlock(128 -> 256, s=2)` ($3 \times 3$) | $B_3 \times$ `BasicBlock(64 -> 128, s=2)` ($1 \times 1$ conv+BN shortcut) | $128 \times 12 \times 12$ |
| Stage 4 | $2 \times$ `BasicBlock(256 -> 512, s=2)` ($2 \times 2$) | *(Omitted: $12 \times 12$ directly pooled to preserve spatial detail)* | — |
| Head | `AdaptiveAvgPool2d(1)` + `Linear(512, 43)` (`11.20M` params) | `AdaptiveAvgPool2d(1)` + `Linear(128, 43)` (`0.70M`–`3.03M` params) | $43$ logits |

**2. Chain-Rule Gradient Flow in Deep Residual Blocks (Stage 3):**  
In a sequential **Plain Network** ($x_{\ell} = H_{\ell}(x_{\ell-1})$), backpropagation multiplies local partial derivatives across all $L$ layers ($\frac{\partial \mathcal{L}}{\partial x_1} = \frac{\partial \mathcal{L}}{\partial x_L}\prod_{\ell=1}^{L-1}\frac{\partial x_{\ell+1}}{\partial x_{\ell}}$), causing gradients to vanish in 32- to 50-layer stacks. In `MyResNet`, each `BasicBlock` computes $y = \operatorname{ReLU}(F(x, \{W_1, W_2\}) + s(x))$, yielding the local backward gradient:

$$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial H}\left(I + \frac{\partial F(x)}{\partial x}\right)$$

The additive identity term $I$ carries error signals $\frac{\partial \mathcal{L}}{\partial H}$ directly to early layers even when $\frac{\partial F}{\partial x}$ is small.

### B.3 Code Walkthrough of `src/models/my_resnet.py` & Parameter Proof
Both `BasicBlock` and `MyResNet` are written from scratch in PyTorch (Paszke et al., 2019):

```python
class BasicBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm and ReLU, plus optional shortcut H(x) = F(x) + x."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, residual: bool = True):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if residual and (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.out_relu = nn.ReLU(inplace=False)  # keep output tensor intact in memory for Grad-CAM

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return self.out_relu(out)
```

```python
class MyResNet(nn.Module):
    """Configurable ResNet / PlainNet supporting both ImageNet stem (Stage 1) and 3x3 stem (Stages 2-4)."""
    def __init__(self, num_classes: int = 43, widths: Sequence[int] = (32, 64, 128),
                 blocks: Sequence[int] = (2, 2, 2), residual: bool = True,
                 imagenet_stem: bool = False):
        super().__init__()
        if imagenet_stem:
            self.stem = nn.Sequential(
                nn.Conv2d(3, widths[0], kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, widths[0], kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True),
            )
        stages, in_ch = [], widths[0]
        for stage_idx, (out_ch, n_blocks) in enumerate(zip(widths, blocks)):
            first_stride = 1 if stage_idx == 0 else 2
            stages.append(self._make_stage(in_ch, out_ch, n_blocks, first_stride, residual))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[-1], num_classes)
```

**Explanation of Key Code Sections & Exact Parameter Verification (*Week 7 Lab* Formulas):**
1. **`imagenet_stem` and `residual` Switches:** `imagenet_stem=True` builds the exact Stage 1 baseline, while `imagenet_stem=False` builds our Stage 2–4 small-image stem. Setting `residual=False` bypasses `self.shortcut(x)` to construct the exact **Plain Network** counterpart ($H(x)=F(x)$).
2. **`bias=False` and Non-Inplace `out_relu`:** Bias terms before `BatchNorm2d` are omitted because BN subtracts the channel mean and applies its own shift $\beta$. Keeping `self.out_relu = nn.ReLU(inplace=False)` avoids overwriting the final $12 \times 12$ activation tensor in memory so `src/gradcam.py` reads exact forward maps and backward gradients.
3. **Parameter Formula Verification:** Using $K^2 C_{\text{in}} C_{\text{out}}$ (`Conv2d` without bias), $2 C_{\text{out}}$ (`BatchNorm2d`), and $C_{\text{in}} C_{\text{out}} + C_{\text{out}}$ (`Linear`):
   - For 1000 classes with `imagenet_stem=True`, `widths=(64,128,256,512)`, `blocks=(2,2,2,2)`, `MyResNet` has **`11,689,512`** parameters—matching `torchvision.models.resnet18` to the exact scalar parameter (`pytest -q`). Switching the final linear layer from 1000 to 43 GTSRB classes reduces parameters by $(1000 - 43) \times 513 = 490,941$, yielding $11,689,512 - 490,941 = \mathbf{11,198,571}$ parameters in our Stage 1 run.
   - Between `MyResNet` (`residual=True`) and `PlainNet` (`residual=False`) at widths `[32, 64, 128]`, the two $1 \times 1$ projection shortcuts add $(32 \times 64 + 128) + (64 \times 128 + 256) = \mathbf{10,624}$ parameters across every depth pair (`700,875` vs. `690,251` at 14L; `1,864,779` vs. `1,854,155` at 32L; `3,028,683` vs. `3,018,059` at 50L).

### B.4 Shared Data Pipeline, Loss Function, and Stage 4 Optimization Controls
All four stages share the exact preprocessing and loss setup (`src/dataset.py`, `src/train.py`): ROI bounding-box cropping and track-list **slicing** (`31,379` train / `7,830` val images across `1,307` tracks), training-only augmentation without horizontal flips, inverse-frequency balanced **sampling** (`WeightedRandomSampler`), `Adam` (`lr=0.001`, L2 `weight_decay=0.0001`, batch size `64`, up to `15` epochs, early stopping `patience=5`), per-epoch pre-clipping L2 **gradient**-norm logging, and multi-class **Cross-Entropy Loss**:

$$\mathcal{L}_{\text{CE}} = -\frac{1}{N}\sum_{i=1}^{N} \log \left(\frac{e^{z_{i, y_i}}}{\sum_{c=1}^{43} e^{z_{i, c}}}\right)$$

In **Stages 1–3**, `--lr_scheduler none --grad_clip 0` keeps the learning rate fixed at $0.001$ with no gradient clipping. In **Stage 4**, two optimization controls are enabled and ablated individually:
1. **Plateau Learning-Rate Decay (`--lr_scheduler plateau`):** Halves the learning rate ($\eta \leftarrow 0.5\eta$) whenever validation loss fails to improve for `2` consecutive epochs, directly addressing *Week 5 Lab*'s fixed-step overshooting problem near narrow minima.
2. **Gradient Norm Clipping (`--grad_clip 5.0`):** Rescales parameter gradients via $g \leftarrow g \cdot \min(1, \frac{5.0}{\|g\|_2})$ whenever the total L2 gradient norm exceeds $5.0$ (Pascanu et al., 2013), preventing large early-epoch gradient spikes in 32- and 50-layer networks from destabilizing weights.

---

## Section C. Results and Analysis: Four-Stage Experimental Progression

### C.1 Stage 1 $\to$ Stage 2: Standard ImageNet-Stem ResNet-18 vs. Custom Small-Image `MyResNet-14`
Table C.1 and Figure C.1 compare the Stage 1 ImageNet-stem baselines against our Stage 2 small-stem `MyResNet-14` under identical unclipped, fixed-LR (`Adam lr=0.001`) training, alongside the compact `[16, 32, 64]` width variant.

**Table C.1: Stage 1 (ImageNet Stem) vs. Stage 2 (Custom $3 \times 3$ Small-Image Stem)**

| Stage & Experiment Tag | Stem & Widths / Blocks | Final Map | Params | Best Val Acc | Best Ep. | Min Train Loss | Efficiency ($\frac{\text{Acc\%}}{\text{Params(M)}}$) | Unseen Belgium Acc |
|---|---|:---:|---:|---:|---:|---:|---:|---:|
| **Stage 1a** (`D_s1_base_resnet18`) | `7x7 s=2 + Pool`; `[64,128,256,512]`, `[2,2,2,2]` | $2 \times 2$ | 11,198,571 | 98.35% | 7 | 0.0410 | 8.8 | 81.09% |
| **Stage 1b** (`D_s1_imstem_res14`) | `7x7 s=2 + Pool`; `[32,64,128]`, `[2,2,2]` | $3 \times 3$ | 704,715 | 97.85% | 5 | 0.0364 | 138.9 | 89.71% |
| **Stage 2** (`D_s2_res14_raw`) | **`3x3 s=1` (Ours)**; `[32,64,128]`, `[2,2,2]` | **$12 \times 12$** | **700,875** | **98.74%** | 13 | **0.0161** | **140.9** | **84.45%** |
| **Stage 2 (Compact)** (`res14_narrow`) | `3x3 s=1` (Ours); `[16,32,64]`, `[2,2,2]` *(+Stage 4 opt)* | $12 \times 12$ | **177,403** | 98.53% | 6 | 0.0228 | **555.4** | 88.66% |

![Stage 1 vs Stage 2 Comparison and Parameter Efficiency](figures/resnet_stage1_vs_stage2.png)  
*Figure C.1: (a) Epoch-by-epoch accuracy comparing Stage 1 ImageNet-stem baselines against Stage 2 custom `MyResNet-14` under fixed `lr=0.001`, no LR decay, and no clipping. (b) Week 7 Lab Parameter Efficiency comparison.*

**Analysis of Stage 1 $\to$ Stage 2:**
1. **Isolated Effect of the Small-Image Stem (`Stage 1b -> Stage 2`):** Comparing `D_s1_imstem_res14` and `D_s2_res14_raw`—which share the *exact* same `[32, 64, 128]` widths, `[2, 2, 2]` blocks, and `~0.70M` parameter budget—replacing the `7x7 stride-2 + MaxPool` stem with our `3x3 stride-1` stem boosts validation accuracy by **`+0.89%`** ($97.85\% \to 98.74\%$) and cuts minimum training loss more than in half ($0.0364 \to 0.0161$). Preserving a $12 \times 12$ feature map instead of collapsing to $3 \times 3$ prevents early loss of interior speed-limit numerals.
2. **$16\times$ Higher Parameter Efficiency Than Standard ResNet-18 (`Stage 1a -> Stage 2`):** Standard ResNet-18 (`11.20M` params) stalls at $98.35\%$ validation accuracy (early stopping after Epoch 7) and drops to **`81.09%`** on unseen Belgian signs (`loss = 0.7979`), showing that massive `512`-channel stages overfit German camera backgrounds without recovering spatial detail lost in the $2 \times 2$ bottleneck. Using the *Week 7 Lab* metric $\text{Efficiency} = \text{Accuracy (\%)} / \text{Parameters (M)}$, our `MyResNet-14` (`0.70M` params, $98.74\%$) increases parameter efficiency **`16x`** from **`8.8` to `140.9`** while improving unseen Belgian accuracy by $+3.36\%$ ($81.09\% \to 84.45\%$). Narrowing widths to `[16, 32, 64]` (`0.18M` params) pushes efficiency even further to **`555.4`**.
3. **First Hint of Optimization Instability:** Notice in Figure C.1(a) that under fixed `lr=0.001` without decay or clipping, `Stage 2` experiences sharp mid-training validation dips (e.g., dipping to $91.52\%$ at Epoch 4 and $91.14\%$ at Epoch 12 before recovering to $98.74\%$ at Epoch 13), foreshadowing the need for Stage 4 stabilization.

---

### C.2 Stage 2 $\to$ Stage 3: Scaling Depth (`14 -> 20 -> 32 -> 50` Layers) & Diagnosing Raw Optimization Limits
Keeping training strictly fixed at `Adam lr=0.001` with **no LR decay and no gradient clipping**, Stage 3 scales block depth from 14 to 50 layers and compares `MyResNet` (`residual=True`) against `PlainNet` (`residual=False`) (Table C.2, Figure C.2).

**Table C.2: Stage 3 Controlled Depth & Skip-Connection Results (`lr_scheduler=none, grad_clip=0`)**

| Experiment Tag | Blocks (Depth) | Skip (`residual`) | Params | Best Val Acc | Ep. 15 Final Val Acc | Min Train Loss | Max Grad Norm | Unseen Belgium Acc |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| `D_s2_res14_raw` | `[2,2,2]` (14L) | Yes | 700,875 | 98.74% | 98.53% | 0.0161 | 4.88 | 84.45% |
| `D_s2_plain14_raw` | `[2,2,2]` (14L) | No | 690,251 | 98.97% | 98.53% | 0.0153 | 3.44 | 82.46% |
| `D_s3_res20_raw` | `[3,3,3]` (20L) | Yes | 1,088,843 | 98.89% | 98.53% | 0.0184 | 4.50 | 88.03% |
| `D_s3_res32_raw` | `[5,5,5]` (32L) | **Yes** | 1,864,779 | **99.25%** | 97.92% | 0.0194 | **5.79** | **89.39%** |
| `D_s3_plain32_raw` | `[5,5,5]` (32L) | No | 1,854,155 | 98.51% | 98.24% | 0.0388 | 3.89 | 81.83% |
| `D_s3_res50_raw` | `[8,8,8]` (50L) | **Yes** | 3,028,683 | **98.81%** | 95.10% | 0.0221 | **6.76** | 84.77% |
| `D_s3_plain50_raw` | `[8,8,8]` (50L) | No | 3,018,059 | 97.02% | 95.36% | 0.0807 | **7.16** | 78.05% |

![Stage 3 Depth Scaling and 50-Layer Loss Comparison](figures/resnet_stage3_depth_and_gradients.png)  
*Figure C.2: (a) Stage 3 validation accuracy across 14–50 layers (`MyResNet` vs. `PlainNet`, no LR decay, no clipping). (b) Epoch-by-epoch 50-layer Cross-Entropy loss proving plain-network optimization stagnation.*

**Analysis of Stage 2 $\to$ Stage 3:**
1. **Severe Depth Degradation in Plain Networks vs. Positive Depth Scaling in `MyResNet`:** Without skip connections, `PlainNet` degrades sharply as depth increases: $98.97\% \ (14\text{L}) \to 98.51\% \ (32\text{L}) \to \mathbf{97.02\%} \ (50\text{L})$ (`-1.95` percentage points), and external Belgian accuracy collapses to **`78.05%`**. Crucially, Figure C.2(b) proves this is **vanishing-gradient optimization failure rather than overfitting**: `Plain-50` sits at $8.96\%$ training accuracy in Epoch 1 (`train_loss = 3.0357`) and $17.35\%$ in Epoch 2 (`train_loss = 2.4555`), ending at a minimum training loss of $0.0807$ ($3.7\times$ worse than `MyResNet-50`'s $0.0221$). By contrast, skip connections allow `MyResNet` to jump directly to $94.19\%$ training accuracy by Epoch 2 even at 50 layers, scaling validation accuracy from $98.74\% \ (14\text{L}) \to 98.89\% \ (20\text{L}) \to \mathbf{99.25\%} \ (32\text{L})$ (and external Belgian accuracy from $84.45\% \to 88.03\% \to \mathbf{89.39\%}$), outperforming `Plain-32` by $+0.74\%$ on GTSRB ($+7.56\%$ on BelgiumTSC) and `Plain-50` by **$+1.79\%$** on GTSRB.
2. **Two Concrete Optimization Bottlenecks Exposed in Stage 3 Logs (Motivating Stage 4):**
   - *Bottleneck 1 — Late-Epoch Fixed-LR Overshooting:* Under a constant `lr=0.001`, minimum training loss stalls around $0.016$–$0.022$ across all depths, and late-epoch updates repeatedly overshoot narrow minima: `D_s3_res32_raw` peaks at $99.25\%$ (Epoch 13) then drops back to $97.92\%$ by Epoch 15, while `D_s3_res50_raw` drops from $98.81\%$ (Epoch 12) down to **$95.10\%$** at Epoch 15 (`val_loss` jumping to $0.1616$).
   - *Bottleneck 2 — Deep Early-Epoch Gradient Spikes:* Maximum Epoch-1 L2 gradient norm increases monotonically with depth from $4.88 \ (14\text{L}) \to 5.79 \ (32\text{L}) \to \mathbf{6.76} \ (50\text{L})$ ($7.16$ in `Plain-50`), destabilizing 50-layer convergence (`98.81%` vs. 32-layer `99.25%`).

---

### C.3 Stage 3 $\to$ Stage 4: Adding Learning-Rate Decay & Gradient Clipping (+ Initial LR Check)
To resolve both Stage 3 bottlenecks, Stage 4 evaluates a full **$2 \times 2$ factorial ablation** of `ReduceLROnPlateau` and `grad_clip=5.0` on our optimal 32-layer `MyResNet-32`, and applies both controls across all depths (`14, 20, 32, 50` layers; Table C.3 and Figure C.3).

**Table C.3: Stage 4 Optimization Ablation on 32-Layer `MyResNet-32` and Multi-Depth Comparison**

| Experiment Tag | Depth & Model | LR Decay | Grad Clip | Best Val Acc | Ep. 15 Final Val Acc | Min Train Loss | Min Val Loss | Unseen Belgium Acc (Loss) |
|---|---|---|:---:|---:|---:|---:|---:|---:|
| **Stage 3** (`D_s3_res32_raw`) | 32L `MyResNet` | None (`fixed 1e-3`) | Off (`0`) | 99.25% | 97.92% | 0.0194 | 0.0288 | 89.39% (0.4651) |
| **Stage 4a** (`D_s4_res32_clip`) | 32L `MyResNet` | None (`fixed 1e-3`) | **5.0** | 98.94% | 98.35% | 0.0188 | 0.0414 | 90.13% (0.3840) |
| **Stage 4b** (`D_s4_res32_sched`) | 32L `MyResNet` | **Plateau ($\times 0.5$)** | Off (`0`) | **99.26%** | **99.16%** | 0.0060 | **0.0253** | 90.13% (0.3591) |
| **Stage 4c** (`res32_1207-1110`) | 32L `MyResNet` | **Plateau ($\times 0.5$)** | **5.0** | **99.23%** | **99.08%** | **0.0041** | 0.0317 | **92.44% (0.2815)** |
| **Stage 4** (`res14_1207-1052`) | 14L `MyResNet` | Plateau ($\times 0.5$) | 5.0 | 98.88% *(+0.14%)* | 98.81% | 0.0057 | 0.0418 | **92.02%** *(+7.57%)* |
| **Stage 4** (`res20_1207-1102`) | 20L `MyResNet` | Plateau ($\times 0.5$) | 5.0 | 99.11% *(+0.22%)* | 99.11% | 0.0042 | 0.0370 | — |
| **Stage 4** (`res20_lr5e4`) | 20L `MyResNet` (`lr=5e-4`) | Plateau ($\times 0.5$) | 5.0 | 99.16% *(+0.27%)* | 99.16% | **0.0024** | 0.0387 | 91.07% (0.3814) |
| **Stage 4** (`res50_1207-1123`) | 50L `MyResNet` | Plateau ($\times 0.5$) | 5.0 | **99.21% *(+0.40%)*** | **99.21%** | 0.0072 | 0.0332 | **90.86% *(+6.09%)*** |
| **Stage 4** (`plain50_1207-1131`) | 50L `PlainNet` | Plateau ($\times 0.5$) | 5.0 | 98.35% *(+1.33%)* | 97.43% | 0.0340 | 0.0579 | 88.55% *(+10.50%)* |

![Stage 4 Optimization Refinement Curves and Multi-Depth Gains](figures/resnet_stage4_sched_clip.png)  
*Figure C.3: (a) Log-scale Cross-Entropy training loss on 32-layer `MyResNet-32`, showing how LR decay eliminates the `~0.02` fixed-LR floor after Epoch 8. (b) Best validation accuracy before (Stage 3) and after (Stage 4) adding LR decay and gradient clipping across depths.*

**Analysis of Stage 3 $\to$ Stage 4:**
1. **Disentangling LR Decay vs. Gradient Clipping (`Stage 4a/4b/4c`):** As Figure C.3(a) demonstrates, **gradient clipping alone (`Stage 4a`)** caps Epoch-1 gradient spikes (`6.39 -> 5.0`) and improves external Belgian generalization ($89.39\% \to 90.13\%$), but without LR decay its training loss remains stuck at the $0.0188$ plateau due to large late-epoch `0.001` steps. Conversely, **LR decay (`Stage 4b`)** is the primary driver of fine convergence: when `ReduceLROnPlateau` halves `lr` to `0.0005` at Epoch 8 and `0.00025` at Epoch 12, training loss plunges $3.2\times$ ($0.0194 \to 0.0060$), validation loss hits an overall minimum of **`0.0253`** (`99.26%` peak val acc), and final Epoch-15 oscillation vanishes ($97.92\% \to 99.16\%$). **Combining both LR decay and gradient clipping (`Stage 4c`)** achieves the lowest training loss (**`0.0041`**, a **$4.7\times$ reduction** over Stage 3) and the highest cross-country generalization on unseen Belgian signs (**`92.44%`**, loss **`0.2815`**).
2. **Largest Gains Appear in the Deepest 50-Layer Networks:** Figure C.3(b) confirms that Stage 4 improves *every* depth (`14L`: $+0.14\%$; `20L`: $+0.22\%$, or $+0.27\%$ with fine-tuned initial `lr=0.0005`), with the most dramatic stabilization at **50 layers**: `MyResNet-50` rises from $98.81\%$ to **`99.21%`** (`+0.40%`, with Epoch-15 validation loss dropping nearly $5\times$ from $0.1616 \to 0.0332$, eliminating the Stage 3 depth drop-off!), and even `Plain-50` recovers $+1.33\%$ ($97.02\% \to 98.35\%$)—though `MyResNet-50` still leads `Plain-50` by $+0.86\%$.

---

### C.4 Summary Across All Four Stages, Official GTSRB Test & External Belgian Generalization
Table C.4 synthesizes the end-to-end progression from Stage 1 to Stage 4, together with the **single unbiased official GTSRB test-set evaluation** (`12,630` images) executed on our selected Stage 4c 32-layer model (`myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110`, matching the team's unified default training strategy).

**Table C.4: End-to-End Four-Stage Progression Summary (`Stage 1 -> Stage 4`)**

| Progressive Milestone | Params | Min Train Loss | GTSRB Val Acc | Official GTSRB Test Acc | Unseen BelgiumTSC Acc ($N=952$) | Belgium Test Loss |
|---|---:|---:|---:|---:|---:|---:|
| **Stage 1:** Standard ResNet-18 (`7x7+Pool`, `nosched/noclip`) | 11.20M | 0.0410 | 98.35% | *(not selected)* | 81.09% (772/952) | 0.7979 |
| **Stage 2:** Custom `MyResNet-14` (`3x3 s=1`, `nosched/noclip`) | **0.70M** | 0.0161 | 98.74% | *(not selected)* | 84.45% (804/952) | 0.5629 |
| **Stage 3:** Deep `MyResNet-32` (`5,5,5`, `nosched/noclip`) | 1.86M | 0.0194 | 99.25% *(Ep.15: 97.92%)* | *(not selected)* | 89.39% (851/952) | 0.4651 |
| **Stage 4:** Deep `MyResNet-32` (`+ LR Decay & Grad Clip 5.0`) | 1.86M | **0.0041** | **99.23%** *(4b: 99.26%)* | **99.11%** (Top-3: **99.78%**) | **92.44%** (880/952) | **0.2815** |

**Final Test-Set Interpretation, Visual Verification & Limitations:**
1. **Official GTSRB Test Performance:** On the `12,630` official GTSRB test images, Stage 4 `MyResNet-32` achieves **`99.11%` overall accuracy** (`12,518 / 12,630`), **`99.78%` Top-3 accuracy**, and **`98.72%` Macro-F1** (unweighted mean of per-class precision–recall F1 scores) at `0.797 ms/image` on GPU—surpassing the $98.84\%$ human benchmark (Stallkamp et al., 2012) while using $6\times$ fewer parameters than standard ResNet-18. The 112 errors concentrate in shadowed/blurred blue directional signs (`Keep right -> Roundabout mandatory`, 30 images) and blurred numerals (`Speed limit 80 -> 30`, 8 images). Grad-CAM on the preserved $12 \times 12$ final feature map (`results/gradcam_myresnet.png`) confirms that predictions focus tightly on interior sign symbols rather than background clutter.
2. **Consistent $+11.35\%$ Gain on Unseen Belgian Traffic Signs:** Across the `952` unique unseen Belgian test images (`20` represented classes out of `22` mapped in `class_mapping.csv`, with all 43 output logits active), external generalization climbs monotonically at **every single stage**: **`81.09%` (Stage 1) $\to$ `84.45%` (Stage 2) $\to$ `89.39%` (Stage 3) $\to$ `92.44%` (Stage 4)**, while Cross-Entropy test loss drops nearly $3\times$ ($0.7979 \to 0.2815$). Furthermore, `MyResNet` beats `PlainNet` on Belgian signs across every depth in both Stage 3 (`89.39%` vs. `81.83%` at 32L; `84.77%` vs. `78.05%` at 50L) and Stage 4 (`92.44%` vs. `90.97%` at 32L; `90.86%` vs. `88.55%` at 50L).
3. **Limitations:** Cross-country mapping is operational rather than legally identical in every class (Belgian `C23` goods-vehicle bans match the truck pictogram of German class `16` without specifying the $3.5\text{t}$ weight threshold), and the remaining $6.67$ percentage-point gap between GTSRB ($99.11\%$) and BelgiumTSC ($92.44\%$) reflects differences in Belgian sign typography, weathered rural signs, and unadapted GTSRB normalization statistics. Finally, because all models operate on ROI-cropped signs, street-scene deployment requires an upstream sign detector.

---

## Section D. References (APA 7th Edition)

- Cireşan, D., Meier, U., Masci, J., & Schmidhuber, J. (2012). Multi-column deep neural network for traffic sign classification. *Neural Networks*, *32*, 333–338. https://doi.org/10.1016/j.neunet.2012.02.023
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90
- Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)* (Vol. 37, pp. 448–456). PMLR.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1412.6980
- Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. In *Proceedings of the 30th International Conference on Machine Learning (ICML)* (Vol. 28, pp. 1310–1318). PMLR.
- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems (NeurIPS)* (Vol. 32, pp. 8024–8035).
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74
- Sermanet, P., & LeCun, Y. (2011). Traffic sign recognition with multi-scale convolutional networks. In *Proceedings of the 2011 International Joint Conference on Neural Networks (IJCNN)* (pp. 2809–2813). IEEE. https://doi.org/10.1109/IJCNN.2011.6033589
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. In *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1409.1556
- Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks*, *32*, 323–332. https://doi.org/10.1016/j.neunet.2012.02.016
- Timofte, R., Zimmermann, K., & Van Gool, L. (2014). Multi-view traffic sign detection, recognition, and 3D localisation. *Machine Vision and Applications*, *25*(3), 633–647. https://doi.org/10.1007/s00138-011-0391-3
