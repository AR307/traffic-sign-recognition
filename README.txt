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

Final results (official GTSRB test set, 12,630 images, evaluated once):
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
  Step 2  Download the dataset (about 350 MB, saved in data/)
            python main.py --download
  Step 3  Get the trained models
          Download our final weights and put them in the weights/ folder:
            weights/best_cnn.pt        (final CNN)
            weights/best_myresnet.pt   (final ResNet-32)
          Download link: [TODO: add OneDrive / XMU Drive link]
          Or train new models yourself (a GPU is recommended):
            python main.py --train                    (CNN, 48x48 input)
            python main.py --train --model myresnet   (ResNet, 48x48 input)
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
The final models were also tested once on Belgian traffic signs
(20 classes shared with GTSRB, 952 images; mapping in class_mapping.csv).
  python -m src.belgium_eval --weights weights/best_cnn.pt
  python -m src.belgium_eval --weights weights/best_myresnet.pt
The Belgian archive is downloaded automatically when needed.
Official release: https://btsd.ethz.ch/shareddata/
