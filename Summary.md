# Traffic Sign Recognition

AIT202 project for GTSRB classification and cross-dataset evaluation on BelgiumTSC.

- src/ contains data loading, training, evaluation, and Grad-CAM. The custom architecture is in src/models/my_resnet.py.
- demo/ contains the web interface. results/ stores run metadata, training curves, and evaluation metrics.
- latex/ contains the report template. latex/member_c_preview.tex compiles the experiments from report/role_c_resnet.tex. latex/resnet_literature_review.tex compiles the literature review from report/resnet_literature.tex. Both use report/role_c_references.bib.

## 2026-12-11

Updated the Member C preview from the Word draft and aligned its tables and figures with the recorded runs. Report figures are produced by report/plot_member_c.py using epoch histories and the Stage 4c checkpoint. From the repository root:

~~~powershell
python -m report.plot_member_c --gtsrb ../data/GTSRB --weights weights/myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110.pt
cd latex
latexmk -xelatex member_c_preview.tex
~~~

### Word revision and numerical review

Synced the nine revised Word paragraphs into the Member C section. Preserved the literature review, tables, and existing figures. Checked the four result tables against 17 recorded runs and the official test record, including 111 numeric or missing-value cells. Recompiled and visually checked all 10 pages.

### Separate report documents

Separated the literature review and Member C experiments into independently compiled documents with their own references and automatic section/table numbering. Preserved all prose and reused the existing figures. Compile the literature review with latexmk -xelatex resnet_literature_review.tex from latex/.

### Integration cleanup

Removed the member designation from the experiment source and preview heading. Preserved the subsection structure and body text for integration into the group report.

### Compilation paths

Updated both compilation entry points for the renamed role_c_resnet.tex and role_c_references.bib files. Body text unchanged.

## 2026-12-12

Updated the ResNet implementation and results from the Word draft. Removed both code listings and the lead-in, retaining the equations, five tables and four figures. The standalone report starts at 1.2 and excludes the literature review.

The demo reads checkpoint tags from the saved configuration. Role C uses Stage 4c MyResNet-32 (`res32`, seed 42, gradient clipping 5.0). The browser shows MyResNet-32 (4c). Full demo evaluation: GTSRB 12,518/12,630; BelgiumTSC 880/952. Added paper and PyTorch links to the relevant Python headers.
