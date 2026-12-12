# Traffic Sign Recognition

AIT202: GTSRB classification and cross-dataset evaluation on BelgiumTSC. `src/` contains models, training and evaluation; `demo/` serves the comparison; `results/` stores the experiments. `latex/` and `report/` contain report sources and figures.

## 2026-12-12

The demo reads checkpoint tags from the saved configuration. Role C uses Stage 4c MyResNet-32 (`res32`, seed 42, gradient clipping 5.0). The browser shows MyResNet-32 (4c). Full demo evaluation: GTSRB 12,518/12,630; BelgiumTSC 880/952. Added paper and PyTorch links to the relevant Python headers.
