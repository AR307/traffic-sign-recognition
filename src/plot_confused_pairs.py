"""Bar chart of the most confused class pairs of the final CNN and ResNet-32.

The pairs and counts are copied from the "Most confused pairs" lists in
results/<experiment>_test_report.txt (top 5 of each model, GTSRB test set).

Usage:
    python -m src.plot_confused_pairs
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_PATH = "report/figures/confused_pairs.png"

CNN_NAMES = [
    "Speed limit 60 -> Speed limit 80",
    "Right-of-way -> Beware of ice/snow",
    "Bumpy road -> Road work",
    "No passing over 3.5t -> No passing",
    "General caution -> Pedestrians",
]
CNN_COUNTS = [13, 12, 7, 5, 5]

RESNET_NAMES = [
    "Keep right -> Roundabout",
    "General caution -> Double curve",
    "Speed limit 80 -> Speed limit 30",
    "End of speed limit 80 -> End of no passing 3.5t",
    "End of speed limit 80 -> Turn right ahead",
]
RESNET_COUNTS = [30, 8, 8, 6, 5]


def main():
    # same x-axis for both panels, so the bar lengths of the two models can be compared
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)

    bars = top.barh(CNN_NAMES, CNN_COUNTS, color="tab:blue")
    top.bar_label(bars, padding=3)
    top.invert_yaxis()                           # largest pair on top
    top.set_title("Final CNN (85 errors in total)")

    bars = bottom.barh(RESNET_NAMES, RESNET_COUNTS, color="tab:orange")
    bottom.bar_label(bars, padding=3)
    bottom.invert_yaxis()
    bottom.set_title("ResNet-32 (112 errors in total)")
    bottom.set_xlabel("Number of test images (true class -> predicted class)")

    bottom.set_xlim(0, 33)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
