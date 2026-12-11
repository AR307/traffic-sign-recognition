# Traffic Sign Recognition

AIT202 project for GTSRB classification and cross-dataset evaluation on BelgiumTSC.

- src/ contains data loading, training, evaluation, and Grad-CAM. The custom architecture is in src/models/my_resnet.py.
- demo/ contains the web interface. results/ stores run metadata, training curves, and evaluation metrics.
- latex/ contains the report template. latex/member_c_preview.tex compiles the ResNet section from report/role_d_resnet.tex.

## 2026-12-11

Updated the Member C preview from the Word draft and aligned its tables and figures with the recorded runs. Report figures are produced by report/plot_member_c.py using epoch histories and the Stage 4c checkpoint. From the repository root:

~~~powershell
python -m report.plot_member_c --gtsrb ../data/GTSRB --weights weights/myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110.pt
cd latex
latexmk -xelatex member_c_preview.tex
~~~

### Word revision and numerical review

Synced the nine revised Word paragraphs into the Member C section. Preserved the literature review, tables, and existing figures. Checked the four result tables against 17 recorded runs and the official test record, including 111 numeric or missing-value cells. Recompiled and visually checked all 10 pages.
