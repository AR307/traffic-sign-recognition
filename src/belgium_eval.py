"""
External unseen test-set check on Belgian traffic signs (BelgiumTSC Testing archive).

Purpose (AIT202 Week 4 Overfitting/Generalization & Week 6 Model Testing):
    Tests a model trained on German GTSRB signs directly on unseen Belgian traffic signs
    (20 shared sign categories, 952 test images) using standard `DataLoader`, `torch.no_grad()`,
    `CrossEntropyLoss`, and classification accuracy — checking that the model learned general
    sign shapes/symbols rather than memorizing German camera backgrounds.

Reference:
    R. Timofte, K. Zimmermann, and L. Van Gool, "Multi-view traffic sign detection, recognition,
    and 3D localisation", Machine Vision and Applications, 2014.
    Archive: https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Testing.zip

Usage:
    python -m src.belgium_eval --weights weights/best_myresnet.pt
"""
import argparse
import csv
import json
import os
import ssl
import urllib.request
import zipfile
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import GTSRBDataset, Sample, build_transforms
from src.evaluate import load_checkpoint
from src.utils import CLASS_NAMES, get_device

BELGIUM_TEST_URL = "https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Testing.zip"

# 20 Belgian traffic sign folders (000xx) that match a GTSRB class 1-to-1
BELGIUM_TO_GTSRB: Dict[int, int] = {
    0: 22,   # Bumpy road
    2: 23,   # Slippery road
    3: 19,   # Dangerous curve to the left
    4: 20,   # Dangerous curve to the right
    5: 21,   # Double curve
    7: 28,   # Children crossing
    8: 29,   # Bicycles crossing
    10: 25,  # Road work
    13: 18,  # General caution
    16: 24,  # Road narrows on the right
    17: 11,  # Right-of-way at next intersection
    19: 13,  # Yield
    21: 14,  # Stop
    22: 17,  # No entry
    25: 16,  # Vehicles over 3.5t prohibited
    28: 15,  # No vehicles
    31: 9,   # No passing
    34: 35,  # Ahead only
    37: 40,  # Roundabout mandatory
    61: 12,  # Priority road
}


def ensure_belgium_data(root: str = "data/BelgiumTSC") -> str:
    """Download and extract BelgiumTSC_Testing.zip if `Testing/` is not present."""
    test_dir = os.path.join(root, "Testing")
    if os.path.isdir(os.path.join(test_dir, "00021")):
        return test_dir
    os.makedirs(root, exist_ok=True)
    zip_path = os.path.join(root, "BelgiumTSC_Testing.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading {BELGIUM_TEST_URL} -> {zip_path} ...")
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(BELGIUM_TEST_URL, context=ctx) as resp, open(zip_path, "wb") as out:
            out.write(resp.read())
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)
    return test_dir


def load_belgium_samples(testing_dir: str) -> List[Sample]:
    """Load the 20 shared Belgian sign folders using the same ROI CSV format as GTSRB."""
    samples: List[Sample] = []
    for btsc_id, gtsrb_label in sorted(BELGIUM_TO_GTSRB.items()):
        folder = os.path.join(testing_dir, f"{btsc_id:05d}")
        csv_path = os.path.join(folder, f"GT-{btsc_id:05d}.csv")
        if not os.path.exists(csv_path):
            continue
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter=";"):
                img_path = os.path.join(folder, row["Filename"])
                if os.path.exists(img_path):
                    roi = (
                        int(row["Roi.X1"]),
                        int(row["Roi.Y1"]),
                        int(row["Roi.X2"]),
                        int(row["Roi.Y2"]),
                    )
                    samples.append(Sample(img_path, roi, gtsrb_label))
    return samples


@torch.no_grad()
def evaluate_belgium(weights_path: str, testing_dir: str = "data/BelgiumTSC/Testing") -> Tuple[float, float]:
    device = get_device()
    model, cfg = load_checkpoint(weights_path, device)
    exp_name = cfg["experiment"]
    samples = load_belgium_samples(testing_dir)
    if not samples:
        raise FileNotFoundError(f"No BelgiumTSC samples found under {testing_dir}")

    ds = GTSRBDataset(
        samples,
        build_transforms(cfg["img_size"], train=False, normalize=cfg.get("normalize", "gtsrb")),
        crop_roi=cfg.get("crop_roi", True),
    )
    loader = DataLoader(ds, batch_size=cfg.get("batch_size", 64), shuffle=False, num_workers=0)
    criterion = nn.CrossEntropyLoss()

    total_loss, correct, total = 0.0, 0, 0
    per_class_hits: Dict[int, List[int]] = {lbl: [0, 0] for lbl in BELGIUM_TO_GTSRB.values()}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
        for p_i, y_i in zip(preds.cpu().tolist(), y.cpu().tolist()):
            per_class_hits[y_i][1] += 1
            if p_i == y_i:
                per_class_hits[y_i][0] += 1

    avg_loss = total_loss / total
    acc = correct / total
    out_dir = os.path.join(cfg.get("results_dir", "results"), "belgium")
    os.makedirs(out_dir, exist_ok=True)
    record = {
        "experiment": exp_name,
        "model": cfg["model"],
        "belgium_images": total,
        "shared_classes": len(BELGIUM_TO_GTSRB),
        "test_loss": round(avg_loss, 4),
        "test_acc": round(acc, 4),
    }
    json_path = os.path.join(out_dir, f"{exp_name}_belgium.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    lines = [
        f"External Unseen Test Set: BelgiumTSC ({len(BELGIUM_TO_GTSRB)} shared classes, {total} images)",
        f"Experiment : {exp_name}",
        f"Cross-Entropy Loss : {avg_loss:.4f}",
        f"Test Accuracy      : {acc:.4f} ({correct}/{total})",
        "",
        f"{'GTSRB Class':<42s} {'Correct':>8s} {'Total':>8s} {'Accuracy':>10s}",
        "-" * 72,
    ]
    for gtsrb_id in sorted(per_class_hits):
        c_hit, c_tot = per_class_hits[gtsrb_id]
        c_acc = c_hit / c_tot if c_tot else 0.0
        lines.append(f"{CLASS_NAMES[gtsrb_id]:<42s} {c_hit:>8d} {c_tot:>8d} {c_acc:>10.4f}")
    report_path = os.path.join(cfg.get("results_dir", "results"), f"{exp_name}_belgium_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[BelgiumTSC] {exp_name}: loss={avg_loss:.4f}, acc={acc:.4f} ({correct}/{total})")
    return avg_loss, acc


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained GTSRB checkpoint on unseen Belgian signs")
    parser.add_argument("--weights", default="weights/best_myresnet.pt")
    parser.add_argument("--belgium_root", default="data/BelgiumTSC")
    args = parser.parse_args()
    testing_dir = ensure_belgium_data(args.belgium_root)
    evaluate_belgium(args.weights, testing_dir)


if __name__ == "__main__":
    main()
