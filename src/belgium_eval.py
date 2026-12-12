"""
External unseen test-set check on Belgian traffic signs (BelgiumTSC Testing archive).

Purpose (AIT202 Week 4 Overfitting/Generalization & Week 6 Model Testing):
    Tests a model trained on German GTSRB signs directly on unseen Belgian traffic signs
    (22 verified mappings; 20 represented categories and 952 images in the official test split)
    using standard `DataLoader`, `torch.no_grad()`, `CrossEntropyLoss`, and classification
    accuracy — checking that the model learned general sign shapes/symbols rather than
    memorizing German camera backgrounds.

Reference:
    R. Timofte, K. Zimmermann, and L. Van Gool, "Multi-view traffic sign detection, recognition,
    and 3D localisation", Machine Vision and Applications, 2014.
    PyTorch DataLoader: https://docs.pytorch.org/docs/stable/data.html
    Archive: https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Testing.zip

Usage:
    python -m src.belgium_eval --weights weights/best_myresnet.pt
"""
import argparse
import csv
import json
import os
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

# Mapping checked against the official BelgiumTS reducedSetTS.txt order and sign artwork.
# Two valid mappings (A33 and D3b) have zero images in the official test split, so the
# archive contains 22 mapped categories but only 20 represented categories / 952 images.
BELGIUM_TO_GTSRB: Dict[int, int] = {
    0: 22,   # A13  Bumpy road
    2: 23,   # A15  Slippery road
    3: 19,   # A1A  Dangerous curve to the left
    4: 20,   # A1B  Dangerous curve to the right
    5: 21,   # A1C  Double curve (first bend left)
    7: 28,   # A23  Children crossing
    8: 29,   # A25  Bicycles crossing
    10: 25,  # A31  Road work
    11: 26,  # A33  Traffic signals (0 official test images)
    13: 18,  # A51  General caution
    16: 24,  # A7C  Road narrows on the right
    17: 11,  # B15A Right-of-way at next intersection
    19: 13,  # B1   Yield
    21: 14,  # B5   Stop
    22: 17,  # C1   No entry
    25: 16,  # C23  Goods vehicles prohibited (same pictogram; national rule differs)
    28: 15,  # C3   No vehicles
    31: 9,   # C35  No passing
    34: 35,  # D1a  Ahead only
    36: 36,  # D3b  Go straight or right (0 official test images)
    37: 40,  # D5   Roundabout mandatory
    61: 12,  # B9   Priority road
}

EXPECTED_TEST_IMAGES = 2520
EXPECTED_MAPPED_IMAGES = 952
EXPECTED_OBSERVED_MAPPED_CLASSES = 20


def ensure_belgium_data(root: str = "data/BelgiumTSC") -> str:
    """Download and extract BelgiumTSC_Testing.zip if `Testing/` is not present."""
    test_dir = os.path.join(root, "Testing")
    if all(os.path.isdir(os.path.join(test_dir, f"{i:05d}")) for i in range(62)):
        return test_dir
    os.makedirs(root, exist_ok=True)
    zip_path = os.path.join(root, "BelgiumTSC_Testing.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading {BELGIUM_TEST_URL} -> {zip_path} ...")
        partial = zip_path + ".part"
        urllib.request.urlretrieve(BELGIUM_TEST_URL, partial)
        os.replace(partial, zip_path)
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member:
            raise zipfile.BadZipFile(f"CRC check failed for {bad_member}")
        root_real = os.path.realpath(root)
        for member in zf.infolist():
            target = os.path.realpath(os.path.join(root, member.filename))
            if os.path.commonpath([root_real, target]) != root_real:
                raise ValueError(f"Unsafe path in BelgiumTSC archive: {member.filename}")
        zf.extractall(root)
    if not all(os.path.isdir(os.path.join(test_dir, f"{i:05d}")) for i in range(62)):
        raise FileNotFoundError(f"BelgiumTSC archive did not create all 62 folders under {test_dir}")
    return test_dir


def load_belgium_samples(testing_dir: str, strict: bool = True) -> List[Sample]:
    """Load mapped Belgian signs, ignoring duplicate CSV rows.

    The official test CSV files contain 14 duplicate rows overall. None are in the
    currently represented mapped classes, but de-duplicating by filename prevents a
    future mapping change from counting one physical image twice.
    """
    samples: List[Sample] = []
    missing: List[str] = []
    for btsc_id, gtsrb_label in sorted(BELGIUM_TO_GTSRB.items()):
        folder = os.path.join(testing_dir, f"{btsc_id:05d}")
        csv_path = os.path.join(folder, f"GT-{btsc_id:05d}.csv")
        if not os.path.exists(csv_path):
            if strict:
                raise FileNotFoundError(f"Missing BelgiumTSC annotation file: {csv_path}")
            continue
        seen = set()
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter=";"):
                filename = row["Filename"]
                if filename in seen:
                    continue
                seen.add(filename)
                if int(row["ClassId"]) != btsc_id:
                    raise ValueError(f"Unexpected ClassId in {csv_path}: {row['ClassId']}")
                img_path = os.path.join(folder, filename)
                if not os.path.exists(img_path):
                    missing.append(img_path)
                    continue
                roi = (
                    int(row["Roi.X1"]),
                    int(row["Roi.Y1"]),
                    int(row["Roi.X2"]),
                    int(row["Roi.Y2"]),
                )
                samples.append(Sample(img_path, roi, gtsrb_label))
    if strict and missing:
        preview = ", ".join(missing[:3])
        raise FileNotFoundError(f"{len(missing)} BelgiumTSC images listed in CSV are missing: {preview}")
    return samples


def audit_belgium_data(testing_dir: str) -> dict:
    """Return reproducible counts for the official archive and mapped evaluation subset."""
    image_extensions = {".ppm", ".png", ".jpg", ".jpeg"}
    csv_rows = duplicate_rows = missing_listed = actual_images = 0
    for btsc_id in range(62):
        folder = os.path.join(testing_dir, f"{btsc_id:05d}")
        csv_path = os.path.join(folder, f"GT-{btsc_id:05d}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing BelgiumTSC annotation file: {csv_path}")
        actual_images += sum(
            os.path.splitext(name)[1].lower() in image_extensions
            for name in os.listdir(folder)
        )
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
        names = [row["Filename"] for row in rows]
        csv_rows += len(names)
        duplicate_rows += len(names) - len(set(names))
        missing_listed += sum(not os.path.exists(os.path.join(folder, name)) for name in set(names))

    mapped = load_belgium_samples(testing_dir)
    observed_belgium_ids = {
        int(os.path.basename(os.path.dirname(sample.path))) for sample in mapped
    }
    return {
        "archive_images": actual_images,
        "archive_images_match_expected": actual_images == EXPECTED_TEST_IMAGES,
        "csv_rows": csv_rows,
        "duplicate_csv_rows": duplicate_rows,
        "missing_unique_images": missing_listed,
        "mapped_categories": len(BELGIUM_TO_GTSRB),
        "observed_mapped_categories": len(observed_belgium_ids),
        "mapped_images": len(mapped),
        "mapped_subset_matches_expected": (
            len(mapped) == EXPECTED_MAPPED_IMAGES
            and len(observed_belgium_ids) == EXPECTED_OBSERVED_MAPPED_CLASSES
        ),
    }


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
    observed_belgium_ids = {
        int(os.path.basename(os.path.dirname(sample.path))) for sample in samples
    }
    observed_labels = sorted(set(sample.label for sample in samples))
    per_class_hits: Dict[int, List[int]] = {label: [0, 0] for label in observed_labels}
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
        "mapped_classes": len(BELGIUM_TO_GTSRB),
        "observed_classes": len(observed_belgium_ids),
        "shared_classes": len(observed_belgium_ids),
        "test_loss": round(avg_loss, 4),
        "test_acc": round(acc, 4),
    }
    json_path = os.path.join(out_dir, f"{exp_name}_belgium.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    lines = [
        f"External Unseen Test Set: BelgiumTSC ({len(observed_belgium_ids)} observed mapped classes, {total} images)",
        f"Verified mapping table: {len(BELGIUM_TO_GTSRB)} classes "
        f"({len(BELGIUM_TO_GTSRB) - len(observed_belgium_ids)} have no official test images)",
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
    parser.add_argument("--audit_only", action="store_true",
                        help="verify official archive counts without loading a model")
    args = parser.parse_args()
    testing_dir = ensure_belgium_data(args.belgium_root)
    audit = audit_belgium_data(testing_dir)
    print("[BelgiumTSC audit] " + ", ".join(f"{k}={v}" for k, v in audit.items()))
    if args.audit_only:
        return
    evaluate_belgium(args.weights, testing_dir)


if __name__ == "__main__":
    main()
