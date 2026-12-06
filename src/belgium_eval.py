"""
Zero-shot cross-country evaluation on the Belgium Traffic Sign Classification (BelgiumTSC)
testing set (Timofte, Zimmermann & Van Gool, Machine Vision and Applications 2014).

Download archive (~74 MB, 62 folders `00000`..`00061`):
    https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Testing.zip

Evaluates checkpoints trained ONLY on German GTSRB without any Belgian training/fine-tuning:
  * Protocol A (Strict 1-to-1): 20 visually verified Vienna-Convention classes with exact
    1-to-1 regulatory equivalence (952 test images).
  * Protocol B (Extended 22-Class): adds Belgium's coarse-grouped numeric speed-limit folder
    (`00032` C43 -> GTSRB `{0,1,2,3,4,5,7,8}`) and mandatory arrow folder (`00035` D1 ->
    GTSRB `{33,34,36,37,38,39}`), totalling 1,536 unseen Belgian road images.

Usage:
    python -m src.belgium_eval --weights weights/best_myresnet.pt --belgium_dir data/BelgiumTSC/Testing
    python main.py --evaluate-belgium --weights weights/best_myresnet.pt
"""
import argparse
import csv
import json
import os
import ssl
import time
import urllib.request
import zipfile
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score

from src.dataset import build_transforms
from src.evaluate import load_checkpoint
from src.utils import get_device

BELGIUM_TEST_URL = "https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Testing.zip"

BTSC_STRICT_1TO1: Dict[int, Tuple[int, str]] = {
    0: (22, "Bumpy road"),
    2: (23, "Slippery road"),
    3: (19, "Dangerous curve left"),
    4: (20, "Dangerous curve right"),
    5: (21, "Double curve"),
    7: (28, "Children crossing"),
    8: (29, "Bicycles crossing"),
    10: (25, "Road work"),
    13: (18, "General caution"),
    16: (24, "Road narrows on the right"),
    17: (11, "Right-of-way at next intersection"),
    19: (13, "Yield"),
    21: (14, "Stop"),
    22: (17, "No entry"),
    25: (16, "Vehicles over 3.5t prohibited"),
    28: (15, "No vehicles"),
    31: (9, "No passing"),
    34: (35, "Ahead only"),
    37: (40, "Roundabout mandatory"),
    61: (12, "Priority road"),
}

BTSC_GROUPED: Dict[int, Tuple[Set[int], str]] = {
    32: ({0, 1, 2, 3, 4, 5, 7, 8}, "Speed limit circle (C43: 30/50/70/90)"),
    35: ({33, 34, 36, 37, 38, 39}, "Mandatory arrow (D1: Keep/Turn L/R)"),
}


def download_belgium_test(target_root: str = "data/BelgiumTSC") -> str:
    """Download and extract BelgiumTSC_Testing.zip if `Testing/` is not present."""
    testing_dir = os.path.join(target_root, "Testing")
    if os.path.isdir(testing_dir) and os.listdir(testing_dir):
        return testing_dir

    os.makedirs(target_root, exist_ok=True)
    zip_path = os.path.join(target_root, "BelgiumTSC_Testing.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading {BELGIUM_TEST_URL} -> {zip_path} ...")
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(BELGIUM_TEST_URL, context=ctx) as resp, open(zip_path, "wb") as f:
            f.write(resp.read())
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_root)
    return testing_dir


def load_belgium_samples(testing_dir: str) -> List[dict]:
    samples: List[dict] = []
    all_ids = sorted(list(BTSC_STRICT_1TO1.keys()) + list(BTSC_GROUPED.keys()))
    for bid in all_ids:
        folder = os.path.join(testing_dir, f"{bid:05d}")
        csv_path = os.path.join(folder, f"GT-{bid:05d}.csv")
        if not os.path.exists(csv_path):
            continue
        is_strict = bid in BTSC_STRICT_1TO1
        if is_strict:
            gt_id, desc = BTSC_STRICT_1TO1[bid]
            valid_set = {gt_id}
        else:
            valid_set, desc = BTSC_GROUPED[bid]
            gt_id = -1

        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter=";"):
                img_path = os.path.join(folder, row["Filename"])
                if not os.path.exists(img_path):
                    continue
                roi = (
                    int(row["Roi.X1"]),
                    int(row["Roi.Y1"]),
                    int(row["Roi.X2"]),
                    int(row["Roi.Y2"]),
                )
                samples.append(
                    dict(
                        path=img_path,
                        roi=roi,
                        btsc_id=bid,
                        desc=desc,
                        is_strict=is_strict,
                        strict_gt=gt_id,
                        valid_set=valid_set,
                    )
                )
    return samples


@torch.no_grad()
def evaluate_belgium(weights_path: str, belgium_dir: str, out_dir: str = None) -> dict:
    device = get_device()
    model, cfg = load_checkpoint(weights_path, device)
    crop_roi = cfg.get("crop_roi", True)
    tf = build_transforms(cfg["img_size"], train=False, normalize=cfg.get("normalize", "gtsrb"))

    samples = load_belgium_samples(belgium_dir)
    if not samples:
        raise FileNotFoundError(f"No shared BelgiumTSC test samples found in {belgium_dir}")

    xs = []
    for s in samples:
        img = Image.open(s["path"]).convert("RGB")
        if crop_roi:
            img = img.crop(s["roi"])
        xs.append(tf(img))
    batch_all = torch.stack(xs, dim=0)

    probs_list = []
    bs = cfg.get("batch_size", 64)
    for i in range(0, len(batch_all), bs):
        logits = model(batch_all[i : i + bs].to(device))
        probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    preds = probs.argmax(axis=1)
    top5 = np.argsort(probs, axis=1)[:, -5:]

    strict_idx = [i for i, s in enumerate(samples) if s["is_strict"]]
    y_true_s = np.array([samples[i]["strict_gt"] for i in strict_idx])
    y_pred_s = preds[strict_idx]
    strict_acc = float((y_true_s == y_pred_s).mean())
    strict_top5 = float(np.mean([y_true_s[k] in top5[strict_idx[k]] for k in range(len(strict_idx))]))
    strict_f1 = float(
        f1_score(y_true_s, y_pred_s, labels=sorted(list(set(y_true_s))), average="macro", zero_division=0)
    )

    ext_acc = float(np.mean([int(preds[i]) in samples[i]["valid_set"] for i in range(len(samples))]))
    ext_top5 = float(
        np.mean([any(int(c) in samples[i]["valid_set"] for c in top5[i]) for i in range(len(samples))])
    )

    name = cfg["experiment"]
    out = out_dir or cfg["results_dir"]
    os.makedirs(os.path.join(out, "belgium"), exist_ok=True)
    record = dict(
        experiment=name,
        evaluated=time.strftime("%Y-%m-%d %H:%M"),
        model=cfg["model"],
        strict_samples=len(strict_idx),
        strict_acc=round(strict_acc, 4),
        strict_top5=round(strict_top5, 4),
        strict_macro_f1=round(strict_f1, 4),
        extended_samples=len(samples),
        extended_acc=round(ext_acc, 4),
        extended_top5=round(ext_top5, 4),
    )
    json_path = os.path.join(out, "belgium", f"{name}_belgium.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    report_lines = [
        f"Zero-Shot Cross-Country Evaluation (GTSRB -> BelgiumTSC): {name}",
        f"Strict 1-to-1 (20 classes, {len(strict_idx)} images): Top-1={strict_acc:.4f}, Top-5={strict_top5:.4f}, Macro-F1={strict_f1:.4f}",
        f"Extended Shared (22 classes, {len(samples)} images): Top-1={ext_acc:.4f}, Top-5={ext_top5:.4f}",
        "",
        "Per-folder accuracy:",
    ]
    for bid in sorted(list(BTSC_STRICT_1TO1.keys()) + list(BTSC_GROUPED.keys())):
        idxs = [i for i, s in enumerate(samples) if s["btsc_id"] == bid]
        if not idxs:
            continue
        c_acc = float(np.mean([int(preds[i]) in samples[i]["valid_set"] for i in idxs]))
        report_lines.append(f"  BTSC [{bid:02d}] {samples[idxs[0]]['desc']:38s} (n={len(idxs):3d}): {c_acc:.4f}")

    txt_path = os.path.join(out, f"{name}_belgium_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print("\n".join(report_lines[:3]))
    print(f"Saved Belgium report to {txt_path}")
    return record


def main():
    parser = argparse.ArgumentParser(description="Zero-shot evaluation on BelgiumTSC test set")
    parser.add_argument("--weights", default="weights/best_myresnet.pt")
    parser.add_argument("--belgium_dir", default="data/BelgiumTSC/Testing")
    parser.add_argument("--download", action="store_true", help="auto-download BelgiumTSC_Testing.zip if missing")
    args = parser.parse_args()

    bdir = args.belgium_dir
    if args.download or not os.path.isdir(bdir):
        bdir = download_belgium_test(os.path.dirname(bdir.rstrip("/\\")) or "data/BelgiumTSC")
    evaluate_belgium(args.weights, bdir)


if __name__ == "__main__":
    main()
