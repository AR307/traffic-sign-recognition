# Traffic Sign Recognition with Deep Learning

**AIT202 Methods and Applications of Deep Learning — Group Project (Topic 7)**

Classify the 43 classes of the German Traffic Sign Recognition Benchmark (GTSRB) with two models **built and trained from scratch by the team** and explain their decisions with Grad-CAM:

| Model | Description |
|-------|-------------|
| `cnn` | Our own CNN: starts from the Week 8 lecture CNN and is improved step by step (VGG-style 3×3 blocks, BatchNorm, Dropout). Final model: 1.48 M params |
| `myresnet` | Our own ResNet implementation (residual blocks written from the paper, CIFAR-style stem for 48×48 images). Final model: ResNet-32, 1.86 M params |

The program can train both models, evaluate them on the official test set, and classify your own images from a simple GUI or the command line.

> `README.txt` is the plain-text version required for the submission; this file is the GitHub homepage and also documents the team workflow.

---

## Contents

- [Final results](#final-results)
- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [Key design decisions](#key-design-decisions)
- [Running experiments](#running-experiments)
- [Outputs](#outputs)
- [Team workflow (PR process)](#team-workflow-pr-process)
- [Timeline](#timeline)
- [References](#references)

---

## Final results

Models were selected on the validation split only. The official GTSRB test set (12,630 images) and the BelgiumTSC set (952 images, 20 shared classes) were used for the final models; test scores of earlier models were not used for selection.

| Model | Experiment | Params | Test acc. | Top-3 acc. | Macro-F1 | BelgiumTSC acc. | ms / image |
|---|---|---|---|---|---|---|---|
| CNN (fine-tuned) | `cnn_img48_adam_lr0.0001_bs64_flatten_ft_B_finetune_1209-0158` | 1,478,411 | 99.33% | 99.88% | 0.9912 | 88.13% | 0.076 |
| ResNet-32 | `myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110` | 1,864,779 | 99.11% | 99.78% | 0.9872 | 92.44% | 0.797 |

Full reports: `results/<experiment>_test_report.txt`, `results/<experiment>_belgium_report.txt`; all CNN tuning runs: `results/cnn_tuning_summary.csv`.

**Weights expected by `main.py`:** `weights/best_cnn.pt` (copy of `weights/cnn_img48_adam_lr0.0001_bs64_flatten_ft_B_finetune_1209-0158.pt`) and `weights/best_myresnet.pt` (copy of `weights/myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110.pt`). Weight files are not in git.

**ResNet weights:** [Google Drive folder](https://drive.google.com/drive/folders/13irnSQBUMSWfQjrP7tLpnBf7F7d4qieD?usp=sharing),
including [best_myresnet.pt](https://drive.google.com/file/d/1iwGMVmm6SIyMcMfSeO8r1gePIqLlah_I/view).
The folder's README_WEIGHTS.txt identifies this file as the recorded final
ResNet-32 run shown above (Stage 4c). File presence and the owner's description
have been checked; the checkpoint itself has not been re-evaluated here.
**CNN weights:** a download link for the named final CNN is still required;
the provided folder contains ResNet checkpoints, not best_cnn.pt.
Confirm that the marker can download both models before submission. The connected
account can read the ResNet folder; anonymous access has not been established.

---

## Quick start

Requirements: Python 3.9+, a GPU is optional (training on CPU works but is slower).

```bash
pip install -r requirements.txt
```

**GPU training (recommended):** the code uses an NVIDIA GPU automatically when one is available, with mixed precision (`amp: true` in `config.yaml`). Install a CUDA build of PyTorch using the selector at [pytorch.org](https://pytorch.org/get-started/locally/), then check:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

For maximum speed (not bit-for-bit reproducible) set `deterministic: false` in `config.yaml`, which enables `cudnn.benchmark`.

```bash
python main.py --download                 # download GTSRB (~350 MB) into data/GTSRB
```

```bash
python main.py --train                    # default GAP CNN, not the final Flatten CNN
python main.py --train --model myresnet   # default ResNet-14, not the final ResNet-32
```

The two final-model training recipes are listed in `README.txt`, Step 3. They use
the committed run configurations, including `deterministic: false`; a rerun can
produce different scores. The CNN recipe trains a new Flatten model and passes
that checkpoint into the five-epoch fine-tuning stage.

`main.py --evaluate --weights PATH --config local.yaml` uses `data_dir` and
`results_dir` from that optional local config. Architecture and preprocessing
remain those stored in the checkpoint. Missing weights produce a short error
before evaluation or the GUI starts.

```bash
python main.py                                   # GUI: choose an image, see top-3 prediction
python main.py --image my_sign.png               # prediction in the terminal
python main.py --image my_sign.png --gradcam     # + Grad-CAM heat-map in results/
python main.py --image my_sign.png --model myresnet
```

> Use images **cropped tightly around the sign** — the models are trained on ROI-cropped GTSRB images, so a full street scene will be classified poorly.

```bash
python main.py --evaluate --weights weights/best_cnn.pt     # final test-set evaluation
```

### Browser demo (final models, live)

```bash
python main.py --web                      # then open http://127.0.0.1:8765
python main.py --web --port 9000 --no_eval
```

A presenter-friendly page (`demo/`) that feeds one sign to **the two selected final models side by side**: `weights/best_cnn.pt` (Role B, the fine-tuned CNN, B6) and `weights/best_myresnet.pt` (Role C, Stage 4c MyResNet-32 with LR decay and gradient clipping, `res32`, C4c). Each model shows its prediction, confidence and right/wrong mark, its other four candidates and Grad-CAM layer by layer; when a model gets the sign wrong, a switch shows the maps for the true class instead. Images come from the GTSRB test set, the BelgiumTSC set (zero-shot), or an uploaded photo cropped in the browser. English by default, with a 中文 switch.

- Nothing is mocked: the server loads exactly the checkpoints training selected as best (`best_cnn.pt`, `best_myresnet.pt`); if one is missing, its panel is left out. On start-up it scores both on the full GTSRB test set and BelgiumTSC in the background (a few seconds; images cached under `demo/.cache/`); `--no_eval` skips this.
- Data folders are found under `data/` or `../data/` (`--data_dir`, `--belgium_dir`, `--weights_dir` override them). No extra packages: Python standard library + the project's own `torch`/`Pillow`.
- Once the start-up scoring is done, `GET /api/results` returns the full comparison as JSON (accuracy and top-5 on both sets, per-class counts, top confusions, agreement, mistakes by confidence band, parameters, latency, throughput).
- Keys: `N` next sign, `L` switch language.

---

## Project structure

```
traffic-sign-recognition/
├── main.py              # entry point: GUI / predict / download / train / evaluate
├── config.yaml          # ALL hyper-parameters (overridable from the CLI)
├── download_data.py     # downloads + extracts the official GTSRB archives
├── requirements.txt
├── src/
│   ├── dataset.py       # CSV parsing, track-based split, ROI crop, augmentation, balanced sampler
│   ├── models/
│   │   ├── __init__.py  # build_model(cfg) factory
│   │   ├── cnn.py       # CourseBaselineCNN (Week 8) + TrafficSignCNN (improved), from scratch
│   │   └── my_resnet.py # MyResNet: our own ResNet (BasicBlock + MyResNet)
│   ├── train.py         # training loop, grad clipping/monitoring, early stopping, experiment log
│   ├── evaluate.py      # test accuracy, per-class report, confusion matrix, error examples
│   ├── gradcam.py       # Grad-CAM implementation (hooks on the last conv layer)
│   ├── eda.py           # dataset statistics, mean/std & figures for the report
│   ├── summary.py       # per-run JSON records -> experiments.csv / test_results.csv
│   ├── cnn_experiments.py # CNN baseline/improved + tuning plan, runner, summary table & figures
│   ├── compare_curves.py  # overlay loss / accuracy curves of several runs
│   ├── cnn_layers.py      # layer table: output sizes + parameters with the course formulas
│   ├── cnn_gradients.py   # gradient norm reaching each layer (back-propagation)
│   ├── cnn_visualize.py   # learned filters + feature maps (conv -> ReLU -> max-pooling)
│   └── utils.py         # config, seeding, device, experiment names, CLI flags
├── src/belgium_eval.py  # BelgiumTSC external test set: download, class mapping, evaluation
├── src/data_analysis.py # class counts, sample grids, data workflow figure (report/role_a/)
├── class_mapping.csv    # BelgiumTSC -> GTSRB class mapping (checked by the tests)
├── tests/               # pytest: test_smoke.py, test_cnn.py, test_data_pipeline.py (pytest -q)
├── latex/               # report source (XMUM LaTeX template, compile with XeLaTeX)
├── .github/             # CI workflow, PR template, issue templates
├── data/                # dataset (git-ignored)
├── weights/             # checkpoints (git-ignored): <experiment>.pt, best_cnn.pt, best_myresnet.pt
├── results/runs/        # one JSON per training run (committed)
├── results/tests/       # one JSON per test-set evaluation (committed)
├── results/             # experiment logs, curves, test reports
└── report/figures/      # figures used in the written report
```

---

## Key design decisions

### Role A data interfaces and evidence

GTSRB: `build_dataloaders(cfg, with_test=True)` in `src.dataset` returns
`(train_loader, val_loader, test_loader)`. The last entry is `None` if official
test labels are absent. B/C should use the same seed, ratio and preprocessing.
Each batch contains float32 images `[N, 3, img_size, img_size]` and integer GTSRB
labels 0–42. Only training uses random augmentation and optional balanced sampling.

```python
from src.utils import load_config
from src.dataset import build_dataloaders
cfg = load_config()
train_loader, val_loader, test_loader = build_dataloaders(cfg, with_test=True)
```

D can audit BelgiumTSC without weights, then evaluate a frozen selected checkpoint:

```bash
python -m src.belgium_eval --audit_only
python -m src.belgium_eval --weights weights/best_myresnet.pt
python -m src.data_analysis --belgium_dir data/BelgiumTSC/Testing
```

The first command downloads the official testing archive when needed. For local
archives use `--belgium_root PATH`; `--belgium_dir` in the analysis command points
to its `Testing` subdirectory. Analysis writes only `report/role_a/` by default;
`--output PATH` selects another destination. It does not change older team figures.

`class_mapping.csv` is the reviewable copy of the evaluation mapping; an automated
test checks that it matches the code. There are 22 mapped categories, 20 represented
in the official test archive, and 952 mapped unique images. Two zero-count mappings
are A33 and D3b. All 43 model outputs remain eligible; non-shared predictions count
as errors. Never use Belgian test results to select hyperparameters.

Mapping is operational, with national semantic differences: C23 uses a similar
truck pictogram but does not establish the German 3.5t threshold. Treat that match
as approximate, disclose it and agree any stricter protocol before evaluating models.
The official archive has 2,520 unique images and 2,534 CSV rows (14 duplicates).

Legacy normalization constants are retained to reproduce existing checkpoints.
Their provenance is unrecorded and the train-only ROI statistics measured by
`python -m src.eda --stats` differ. Do not silently replace constants for an existing
checkpoint; a changed normalization protocol requires retraining. This command
computes original-resolution, pixel-weighted statistics, before resize/augmentation.

Generated evidence: split/class CSV tables, audit JSON, original sample grids,
class distributions and a data workflow image. `report/role_a/review_notes.txt`
provides Dataset and Implementation review material and identifies remaining
student/team decisions. Follow the course policy on AI assistance before using it
in submitted coursework; it is not a submission-ready report.

Sources: [official BelgiumTS release](https://btsd.ethz.ch/shareddata/),
[class-code order](https://btsd.ethz.ch/shareddata/BelgiumTS/reducedSetTS.txt).

| Decision | Why | Where |
|----------|-----|-------|
| **Validation split by track**, not by image | GTSRB images come in tracks of ~30 consecutive frames of the same physical sign. A random split puts near-identical frames in train and val → inflated validation accuracy. We hold out whole tracks per class. | `src/dataset.py::split_by_track` |
| **Model selection on validation only** | All tuning and model choices use the validation split. Some earlier models were also evaluated on the test set during development; those scores were not used to choose the final models. | `src/evaluate.py` |
| **ROI crop** | The annotation CSV gives the sign's bounding box; cropping removes background clutter. | `crop_roi` in `config.yaml` |
| **No horizontal flip** | Flipping changes meaning ("turn left" ↔ "turn right", "keep left" ↔ "keep right"). Augmentation = small rotation, translation/scale, colour jitter. | `build_transforms` |
| **Class imbalance** (~210 → ~2250 images per class) | `WeightedRandomSampler` with weight = 1 / class frequency. | `make_balanced_sampler` |
| **Normalisation** | Legacy constants retained for checkpoint compatibility; original provenance unrecorded. Train-only measured statistics differ; see Role A notes above. | `normalize` |
| **Input size & ResNet stem** | 48×48 for both models (signs are small, 15–250 px). The original ImageNet ResNet stem (7×7 stride-2 conv + max-pool) would shrink the last feature map to 2×2, so MyResNet uses a CIFAR-style 3×3 stride-1 stem (He et al., Sec. 4.2): 48 → 24 → 12. | `img_size`, `src/models/my_resnet.py` |
| **Training stability & reproducibility** | Mixed-precision (AMP) training on GPU with gradient scaling; gradient-norm clipping on the unscaled gradients (and logging), `ReduceLROnPlateau`, early stopping on val accuracy; fixed seed for Python/NumPy/torch, DataLoader generator & workers; cuDNN deterministic mode was off in all recorded runs (faster, not bit-for-bit reproducible); python/torch/device logged per run. | `src/train.py`, `src/utils.py` |
| **Experiment bookkeeping** | The experiment name encodes every varied setting (img size, optimizer, lr, bs, weight decay, momentum, aug, sampling, smoothing, dropout, ResNet widths / blocks / residual) plus the start time, so runs never overwrite each other — not even across team members' machines. Each run writes its own `results/runs/<name>.json`; the CSV tables are generated from these files, so parallel PRs never conflict. | `experiment_name`, `src/summary.py` |
| **Fair model selection** | `best_<model>.pt` is only replaced by a run with higher val accuracy **on the same validation split** (same `val_ratio`, `seed`, `crop_roi`). It is a local convenience; the team chooses the final model by experiment name. | `update_best` |
| **Own ResNet, configurable** | Depth (`resnet_blocks`), width (`resnet_widths`) and skip connections (`residual`) are config values, so the architecture itself is tuned and the effect of residual connections is measured (same network with / without skips). Correctness check: in the ResNet18 configuration the parameter count equals torchvision's (11,689,512). | `resnet_*`, `residual`, `tests/test_smoke.py` |
| **Explainability** | Grad-CAM implemented from scratch to check that predictions rely on the sign, not the background. Target layer = last feature map before global pooling (12×12 at 48 px for both models). | `src/gradcam.py`, `get_gradcam_layer` |

---

## Running experiments

Every value in `config.yaml` can be overridden from the command line. Every run writes `results/runs/<experiment>.json` and regenerates `results/experiments.csv` (the results table for the report). After pulling teammates' results, run `python -m src.summary` to rebuild the tables. Use `--tag` to give runs readable names.

```bash
python -m src.eda                                             # dataset statistics + figures
python -m src.eda --stats                                     # + per-channel mean / std
pytest -q                                                     # smoke tests (no dataset needed)
```

```bash
# CNN (Role B): architecture, hyper-parameter tuning and fine-tuning
python -m src.cnn_experiments --list                 # plan: 19 runs in 8 groups, with the course topic of each
python -m src.cnn_experiments --run --dry_run        # print the commands only
python -m src.cnn_experiments --run --deterministic false   # run all missing runs (~6 min each)
python -m src.cnn_experiments --finetune --deterministic false   # stage 2: fine-tune the best run, lr 0.0001
python -m src.cnn_experiments --report               # results/cnn_tuning_summary.csv + report/figures/cnn_<group>.png

# analysis for the report (task 3: gradient, slicing; task 6: explain each layer)
python -m src.cnn_layers                             # layer table: output sizes + parameters (course formulas)
python -m src.cnn_gradients                          # gradient reaching each layer (loss.backward(), .grad)
python -m src.cnn_visualize --weights weights/<final>.pt   # first-layer filters + conv -> ReLU -> pool maps

# overlay any runs' loss / accuracy curves in one figure
python -m src.compare_curves "cnn_*_B_lr0.01_*" "cnn_*_B_improved_*" --labels "lr 0.01,lr 0.001" --out report/figures/lr.png
```

The tuning runs use the GAP model (`B_improved`) as their reference.

| Group | Settings compared | Course topic |
|---|---|---|
| architecture | Week 8 CNN → deeper VGG-style (3×3 stacks, padding) → + BatchNorm → + Dropout → + global average pooling (= improved) | Week 8 lecture; Week 7 (VGG-16, 3×3 filters, BN, GAP); Week 4 (Dropout) |
| learning_rate | 0.01 / 0.001 / 0.0001 | Lab 5 |
| optimizer | Initial lr 0.01: SGD with or without momentum and Adam (from the learning-rate group). Initial lr 0.001: RMSprop and Adam. | Lecture 5, Lab 5 |
| batch_size | 32 / 64 / 128 | Week 6 |
| dropout | 0 / 0.3 / 0.5 | Week 4 |
| l2_regularization | 1e-4 / 1e-3 | Week 4 |
| activation | ReLU / Leaky ReLU | Week 6 |
| training_strategy | lr decay + gradient clipping on (ours) / no lr decay / no clipping / neither | Lab 5; Week 8 lab |
| finetune | best run → 5 more epochs at lr 0.0001 | Lab 5 (task 1: fine tune and reduce loss) |

| CNN | Layers | Params |
|---|---|---|
| `baseline` | Week 8 lecture CNN: Conv 32 → pool → Conv 64 → pool → Conv 64 → Flatten (4,096) → Dense 64 → Dense 43 (3×3, no padding) | 321,323 |
| `improved` (default) | 3 × [(conv 3×3, pad 1 → BN → ReLU) × 2 → max-pool → Dropout] → global average pooling → Dense 256 → Dense 43 | 331,531 |

Options of the improved CNN: `--cnn_bn true|false`, `--cnn_head gap|flatten`, `--dropout`, `--cnn_activation relu|leaky_relu`.
Training options: `--optimizer adam|sgd|rmsprop`, `--lr_scheduler plateau|none`, `--grad_clip 0` (off), `--init_from <checkpoint>` (fine-tuning).

For fine-tuning, we selected the CNN with the highest validation accuracy among the planned seed-42 runs using standard cross-entropy. We kept the fine-tuned checkpoint because its validation accuracy improved. The official GTSRB and BelgiumTSC scores are reported separately.

```bash
# --- MyResNet: architecture & ablations ---
python -m src.train --model myresnet --imagenet_stem true --resnet_widths 64,128,256,512 --resnet_blocks 2,2,2,2 --lr_scheduler none --grad_clip 0  # Stage 1 baseline ResNet-18
python -m src.train --model myresnet                                     # Stage 2-4 custom 3x3 stem (14 layers)
python -m src.train --model myresnet --resnet_blocks 3,3,3               # 20 layers
python -m src.train --model myresnet --resnet_blocks 5,5,5               # 32 layers
python -m src.train --model myresnet --resnet_blocks 3,3,3 --residual false   # same, NO skip connections
python -m src.train --model myresnet --resnet_blocks 5,5,5 --residual false
python -m src.train --model myresnet --resnet_widths 16,32,64            # narrower
python -m src.train --model myresnet --lr 0.0005                         # + usual hyper-parameters
```

```bash
# --- final evaluation & explainability (after tuning only!) ---
python -m src.evaluate --weights weights/best_cnn.pt
python -m src.evaluate --weights weights/best_myresnet.pt
python -m src.gradcam --weights weights/best_cnn.pt --image path/to/sign.ppm
python -m src.gradcam --weights weights/best_myresnet.pt --image path/to/sign.ppm
```

## Outputs

| File | Content |
|------|---------|
| `results/runs/<exp>.json` | summary of one run: all hyper-parameters incl. weight decay, epochs, grad clip, val split; params, best val acc, epoch, time, python/torch/device — **commit it** |
| `results/experiments.csv` | table of all runs, generated from `results/runs/` (git-ignored; `python -m src.summary`) |
| `results/<exp>_config.yaml` | full configuration of the run — every setting, even those not in the name |
| `results/<exp>_history.csv` / `_curves.png` | per-epoch loss, accuracy, grad norm, lr |
| `results/<exp>_test_report.txt` | test accuracy, top-3 accuracy, macro-F1, params, ms/image, most-confused pairs, per-class P/R/F1 |
| `results/tests/<exp>.json` | summary of one test-set evaluation — **commit it** |
| `results/test_results.csv` | table of all evaluations, generated from `results/tests/` (git-ignored) |
| `results/<exp>_confusion.png` / `_errors.png` | 43×43 confusion matrix, misclassified examples |
| `report/figures/*.png` | EDA figures (class distribution, samples, image sizes) |

---

## Team workflow (PR process)

| Role | Member | Responsibility |
|------|--------|----------------|
| A — Data | Lin Jiaye | GTSRB download, EDA, train/validation/test split, preprocessing, Dataset/DataLoader; `main.py`, `README.txt`, final zip; report: Dataset, preprocessing |
| B — CNN | Tao Ouwen (@tao3693) | own CNN, training loop, hyper-parameter tuning, fine-tuning; repository maintenance and PR review; report: Implementation and Results of the CNN |
| C — ResNet | Zheng Minghao | own ResNet (`my_resnet.py`), depth and residual ablations, demo; report: ResNet part |
| D — Evaluation | Du Zhixuan | evaluation scripts, metrics, confusion matrix, model comparison, BelgiumTSC test; report: Results and analysis, Conclusion |
| E — Report | Pan Ziliang | Introduction, Literature review, References, Abstract, cover page, contribution table, report integration and formatting |

**Rules**

1. **Never push directly to `main`.** `main` must always run.
2. One task = one Issue = one branch: `feat/<role>-<short-topic>`, e.g. `feat/c-cnn-baseline`, `fix/b-csv-path`, `docs/d-related-work`.
   ```bash
   git checkout main && git pull
   git checkout -b feat/c-cnn-baseline
   ```
3. Commit small, with clear messages (`Add track-based split stats to eda.py`).
4. Open a Pull Request into `main` (the PR template asks for `Closes #<issue>`, results and a checklist) and attach curves / screenshots.
5. **At least one other member reviews** before merging; the repository owner (@tao3693) merges (squash merge). Track progress on the **Projects** board.
6. **CI must be green**: GitHub Actions runs `pytest -q` on every PR. Run it locally before pushing.
7. **Do not commit** the dataset, `*.pt` weights or zip files (already in `.gitignore`). Share weights via the group drive; commit only small result files (`results/runs/*.json`, `results/tests/*.json`, `*_config.yaml`, `*_history.csv`, `.png`, `.txt`). `experiments.csv` / `test_results.csv` are generated — don't commit them.
8. Change hyper-parameters through CLI flags or `config.yaml` in your PR — never hard-code them.
9. Mention every experiment you want in the report by its **experiment name** in your PR (its `results/runs/<name>.json` is the record).
10. **Final models are chosen by the team, by experiment name** — compare runs in `experiments.csv` that share the same validation split (`val_ratio`, `seed`, `crop_roi`). The chosen checkpoints are uploaded to the shared drive as `best_cnn.pt` / `best_myresnet.pt`; everyone evaluates and demos with those files. Your local `weights/best_*.pt` is only your own best run.

---

## Timeline

| Date | Milestone |
|------|-----------|
| 7 Dec | `my_resnet.py` merged (tests + parameter-count check green) — done |
| 9 Dec | All experiments done, final test-set evaluation, Grad-CAM — **code freeze** — done |
| 11 Dec | All report sections drafted |
| 12 Dec | Report integrated & checked, `main.py` tested on a clean machine, **submit** |
| 13 Dec | Deadline (buffer only) |

---

## References

1. J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition.* Neural Networks 32, 323–332, 2012. — GTSRB dataset ([download](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html))
2. D. Cireşan, U. Meier, J. Masci, J. Schmidhuber. *Multi-column deep neural network for traffic sign classification.* Neural Networks 32, 333–338, 2012.
3. P. Sermanet, Y. LeCun. *Traffic sign recognition with multi-scale convolutional networks.* IJCNN 2011.
4. K. He, X. Zhang, S. Ren, J. Sun. *Deep residual learning for image recognition.* CVPR 2016. ([arXiv:1512.03385](https://arxiv.org/abs/1512.03385))
5. S. Ioffe, C. Szegedy. *Batch normalization: Accelerating deep network training by reducing internal covariate shift.* ICML 2015.
6. N. Srivastava et al. *Dropout: A simple way to prevent neural networks from overfitting.* JMLR 15, 2014.
7. R. R. Selvaraju et al. *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV 2017. ([arXiv:1610.02391](https://arxiv.org/abs/1610.02391))
8. D. P. Kingma, J. Ba. *Adam: A method for stochastic optimization.* ICLR 2015.
9. A. Paszke et al. *PyTorch: An imperative style, high-performance deep learning library.* NeurIPS 2019.
