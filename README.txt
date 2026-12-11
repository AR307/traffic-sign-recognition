==============================================================
 Traffic Sign Recognition with Deep Learning
 AIT202 Methods and Applications of Deep Learning - Group Project
==============================================================

1. WHAT THE PROGRAM DOES
------------------------
The program recognises 43 classes of German traffic signs from an image.
Two models, both built and trained from scratch by the team:
  * cnn       - our own CNN (1.48 M parameters)
  * myresnet  - our own ResNet-32 implementation (1.86 M parameters)
You can train the models, evaluate them on the official test set, and
classify your own images through a simple GUI or the command line.
Grad-CAM heat-maps show which part of the image the model looked at.

Final results (official GTSRB test set, 12,630 images):
  Model       Test accuracy   Macro-F1   BelgiumTSC (952 images)
  cnn         99.33%          0.9912     88.13%
  myresnet    99.11%          0.9872     92.44%

2. REQUIREMENTS
---------------
  * Python 3.9 or newer
  * Packages:  pip install -r requirements.txt
  * A GPU is optional (training on CPU works but is slower)
  * GPU: the program uses an NVIDIA GPU automatically if PyTorch was
    installed with CUDA support (see https://pytorch.org/get-started/locally/).
    Mixed precision is enabled by "amp: true" in config.yaml.

3. QUICK START
--------------
  Step 1  Install packages
            pip install -r requirements.txt
          Python 3.11 is recommended. Requirements include pytest and torch>=2.3.
          CPU builds work but training is slower. For an NVIDIA GPU, install
          torch and torchvision together using the Windows/CUDA command from
          https://pytorch.org/get-started/locally/ before the command above.
          Check GPU support: python -c "import torch; print(torch.cuda.is_available())"
  Step 2  Download the dataset (about 350 MB, saved in data/)
            python main.py --download
  Step 3  Get the trained models
          Download our final weights and put them in the weights/ folder:
            weights/best_cnn.pt        (final CNN)
            weights/best_myresnet.pt   (final ResNet-32)
          ResNet weights folder (provided by the team):
          https://drive.google.com/drive/folders/13irnSQBUMSWfQjrP7tLpnBf7F7d4qieD?usp=sharing
          Direct ResNet file:
          https://drive.google.com/file/d/1iwGMVmm6SIyMcMfSeO8r1gePIqLlah_I/view
          README_WEIGHTS.txt in that folder identifies best_myresnet.pt as the
          final Stage 4c run. The checkpoint has not been re-evaluated here.
          CNN weights link: still required from the CNN training owner.
          The supplied folder contains ResNet checkpoints, not best_cnn.pt.
          Confirm that the marker can download both files before submission;
          connected-account access does not establish anonymous access.
          Or train new models yourself (a GPU is recommended). The default
          config trains a GAP CNN or ResNet-14, not the final architectures.
          To follow the recorded final CNN's two-stage recipe, run this single
          command. It trains the Flatten CNN first, then fine-tunes that new
          checkpoint for 5 epochs; it does not need the original weights:
            python -c "from src.train import train; from src.utils import load_config; base=load_config('results/cnn_img48_adam_lr0.001_bs64_flatten_B_deep_bn_do_1209-0022_config.yaml'); checkpoint=train(base); fine=load_config('results/cnn_img48_adam_lr0.0001_bs64_flatten_ft_B_finetune_1209-0158_config.yaml'); fine['init_from']=checkpoint; train(fine)"
          To train ResNet-32 using the recorded final configuration:
            python main.py --train --config results/myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110_config.yaml
          These commands use seed 42 and deterministic=false, as recorded.
          They reproduce the training recipe, not identical scores or weights.
          Each run prints its own checkpoint path; use that path to evaluate.
          Do not assume best_myresnet.pt is ResNet-32: it can be a better-scoring
          plain/depth variant from an earlier run. Use the named run checkpoint.
          A new run only replaces weights/best_<model>.pt when it is better
          on the same validation split.
  Step 4  Use the program
            python main.py                         (opens the GUI)
            python main.py --image my_sign.png     (prediction in terminal)
            python main.py --image my_sign.png --gradcam
            python main.py --image my_sign.png --model myresnet
          NOTE: the models are trained on images cropped around the sign, so
          use images that are cropped tightly around the sign.
  Step 5  Evaluate on the official test set
            python main.py --evaluate --weights weights/best_cnn.pt
          For data/results stored elsewhere, pass --config local.yaml; only
          data_dir and results_dir are overridden during evaluation. Model
          architecture, image size and normalization still come from the weights.

4. PROJECT STRUCTURE
--------------------
  main.py            program entry point
  config.yaml        all hyper-parameters
  download_data.py   downloads the GTSRB dataset
  src/dataset.py     data loading, track-based split, augmentation, sampling
  src/models/        cnn.py (baseline + improved CNN), my_resnet.py (our ResNet)
  src/train.py       training loop, loss curves, experiment log
  src/evaluate.py    test accuracy, classification report, confusion matrix
  src/gradcam.py     Grad-CAM visualisation
  src/eda.py         dataset statistics and figures for the report
  src/summary.py     builds the result tables from results/runs/*.json
  src/cnn_*.py       CNN experiments, layer table, gradient analysis, feature maps
  src/belgium_eval.py  evaluation on the BelgiumTSC test set
  class_mapping.csv  BelgiumTSC -> GTSRB class mapping
  tests/             automated tests (run: pytest -q)
  results/           experiment logs and figures
  weights/           trained model files

5. RUNNING EXPERIMENTS (hyper-parameter tuning)
-----------------------------------------------
  python -m src.cnn_experiments --run      (all CNN tuning runs)
  python -m src.cnn_experiments --finetune (fine-tune the best CNN)
  python -m src.cnn_experiments --report   (summary table + figures)
  python -m src.cnn_layers                 (layer sizes and parameters)
  python -m src.train --cnn_variant baseline
  python -m src.train --lr 0.01
  python -m src.train --augment false --tag noaug
  python -m src.train --model myresnet --resnet_blocks 3,3,3
  python -m src.train --model myresnet --resnet_blocks 3,3,3 --residual false
Every run saves results/runs/<experiment>.json and updates the table
results/experiments.csv (rebuild it with: python -m src.summary).
The experiment name encodes the settings and the start time, so runs
never overwrite each other.

6. DATASET
----------
German Traffic Sign Recognition Benchmark (GTSRB)
https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html
J. Stallkamp et al., Neural Networks 32, pp. 323-332, 2012.

7. EXTRA TEST SET: BELGIUMTSC
-----------------------------
The final models were also tested on Belgian traffic signs
(20 classes shared with GTSRB, 952 images; mapping in class_mapping.csv).
  python -m src.belgium_eval --weights weights/best_cnn.pt
  python -m src.belgium_eval --weights weights/best_myresnet.pt
The Belgian archive is downloaded automatically when needed.
Official release: https://btsd.ethz.ch/shareddata/
Earlier model evaluations also exist in the repository history; this table
reports the named final runs rather than claiming single-use test access.

8. DATA PREPROCESSING NOTES
---------------------------
The normalize=gtsrb option keeps the constants used to train existing weights.
Their original derivation was not recorded. Measured training-split ROI statistics
differ; changing the constants would require retraining, so they are kept here.
C23 (goods vehicles prohibited) is an approximate mapping to GTSRB class 16:
the Belgian sign does not specify the German 3.5t threshold. The mapped test
set includes its 3 images; disclose this qualification in the Data set section.
See report/role_a/review_notes.txt and class_mapping.csv for details.
