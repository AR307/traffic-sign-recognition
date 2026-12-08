"""Reproducible Role A evidence; never loads a model or changes existing figures.

Run: python -m src.data_analysis --belgium_dir data/BelgiumTSC/Testing
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.belgium_eval import BELGIUM_TO_GTSRB, audit_belgium_data, load_belgium_samples
from src.dataset import load_train_samples, load_test_samples, split_by_track
from src.utils import CLASS_NAMES, load_config


def write_table(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sample_grid(samples, path, title, belgium=False):
    first = {}
    for sample in samples:
        key = int(Path(sample.path).parent.name) if belgium else sample.label
        first.setdefault(key, sample)
    columns = 5 if belgium else 7
    rows = (len(first) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(14, rows * 2.1), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (key, sample) in zip(axes.flat, sorted(first.items())):
        with Image.open(sample.path) as source:
            axis.imshow(source.convert("RGB"))
        label = f"BE {key} -> DE {sample.label}" if belgium else f"DE {key}"
        name = CLASS_NAMES[sample.label]
        if belgium and key == 25:
            name = "Goods vehicles prohibited (approx.)"
        axis.set_title(label + "\n" + name, fontsize=8)
    fig.suptitle(title + " (original images, before preprocessing)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def workflow(path):
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    boxes = {
        "source": (.5, .92, "Official GTSRB training images + CSV"),
        "split": (.5, .76, "Group by (class, track); seed 42; hold out tracks"),
        "train": (.23, .55, "Train 31,379\nROI -> Resize 48x48\nAugment -> Tensor -> Normalize"),
        "val": (.77, .55, "Validation 7,830\nROI -> Resize 48x48\nTensor -> Normalize"),
        "model": (.23, .31, "Balanced train DataLoader -> train CNN / MyResNet\nValidation selects checkpoint / hyperparameters"),
        "test": (.77, .31, "Independent official GTSRB test: 12,630\nBelgium Testing: map / deduplicate -> 952\nSame deterministic checkpoint preprocessing"),
        "eval": (.5, .08, "Final evaluation after model selection\n43 output classes; no Belgium training or tuning"),
    }
    for x, y, label in boxes.values():
        ax.text(x, y, label, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.6", fc="#eef4fb", ec="#36628d"))
    for start, end in [("source", "split"), ("split", "train"), ("split", "val"),
                       ("train", "model"), ("val", "model"), ("model", "eval"), ("test", "eval")]:
        x1, y1, _ = boxes[start]
        x2, y2, _ = boxes[end]
        ax.annotate("", xy=(x2, y2 + .065), xytext=(x1, y1 - .065),
                    arrowprops=dict(arrowstyle="->", color="#36628d"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def generate(cfg, belgium_dir, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    all_train = load_train_samples(cfg["data_dir"])
    train, val = split_by_track(all_train, cfg["val_ratio"], cfg["seed"])
    test = load_test_samples(cfg["data_dir"])
    belgium = load_belgium_samples(str(belgium_dir))
    audit = audit_belgium_data(str(belgium_dir))
    track_overlap = {(s.label, s.track) for s in train} & {(s.label, s.track) for s in val}
    if track_overlap:
        raise ValueError("Train/validation track leakage")
    for sample in all_train + test + belgium:
        if not Path(sample.path).is_file():
            raise FileNotFoundError(sample.path)

    splits = [("gtsrb_train", train), ("gtsrb_validation", val),
              ("gtsrb_test", test), ("belgium_mapped_test", belgium)]
    write_table(output / "split_summary.csv", ["split", "images", "classes"], [
        dict(split=name, images=len(samples), classes=len({s.label for s in samples}))
        for name, samples in splits])
    counts = {name: Counter(s.label for s in samples) for name, samples in splits}
    write_table(output / "gtsrb_class_counts.csv",
                ["class_id", "class_name", "official_train", "train", "validation", "test"], [
        dict(class_id=i, class_name=CLASS_NAMES[i], official_train=sum(s.label == i for s in all_train),
             train=counts["gtsrb_train"][i], validation=counts["gtsrb_validation"][i],
             test=counts["gtsrb_test"][i]) for i in range(43)])
    be_counts = Counter(int(Path(s.path).parent.name) for s in belgium)
    all_be_rows = []
    for class_id in range(62):
        folder = Path(belgium_dir) / f"{class_id:05d}"
        with (folder / f"GT-{class_id:05d}.csv").open(encoding="utf-8", newline="") as handle:
            names = [row["Filename"] for row in csv.DictReader(handle, delimiter=";")]
        all_be_rows.append(dict(belgium_id=class_id, csv_rows=len(names),
                                unique_images=len(set(names)), duplicate_rows=len(names)-len(set(names)),
                                mapped=class_id in BELGIUM_TO_GTSRB))
    write_table(output / "belgium_all_class_counts.csv",
                ["belgium_id", "csv_rows", "unique_images", "duplicate_rows", "mapped"], all_be_rows)
    write_table(output / "belgium_class_counts.csv", ["belgium_id", "gtsrb_id", "class_name", "images"], [
        dict(belgium_id=i, gtsrb_id=label, class_name=CLASS_NAMES[label], images=be_counts[i])
        for i, label in sorted(BELGIUM_TO_GTSRB.items())])
    mapping_path = Path(__file__).resolve().parents[1] / "class_mapping.csv"
    with mapping_path.open(encoding="utf-8") as handle:
        csv_mapping = {int(row["belgium_id"]): int(row["gtsrb_id"]) for row in csv.DictReader(handle)}
    if csv_mapping != BELGIUM_TO_GTSRB:
        raise ValueError("class_mapping.csv differs from evaluation mapping")
    audit.update(seed=cfg["seed"], val_ratio=cfg["val_ratio"], train_val_track_overlap=0,
                 gtsrb_official_training_images=len(all_train),
                 gtsrb_training_tracks=len({(s.label, s.track) for s in all_train}))
    (output / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    sample_grid(all_train, output / "gtsrb_samples.png", "GTSRB: 43 training classes")
    sample_grid(belgium, output / "belgium_samples.png", "BelgiumTSC: 20 represented mapped classes", True)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].bar(range(43), [sum(s.label == i for s in all_train) for i in range(43)])
    axes[0].set(title="GTSRB official training images by class", xlabel="GTSRB class", ylabel="Images")
    ids = sorted(BELGIUM_TO_GTSRB)
    axes[1].bar(range(len(ids)), [be_counts[i] for i in ids], color="#4c9276")
    axes[1].set_xticks(range(len(ids)), ids)
    axes[1].set(title="BelgiumTSC mapped test images (zero-count mappings included)",
                xlabel="Belgium class", ylabel="Unique images")
    fig.tight_layout()
    fig.savefig(output / "class_distributions.png", dpi=150)
    plt.close(fig)
    if cfg["seed"] == 42 and cfg["val_ratio"] == .2:
        workflow(output / "data_workflow.png")
    print(json.dumps(audit, indent=2))
    print(f"Evidence saved to {output}")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--belgium_dir", default="data/BelgiumTSC/Testing")
    parser.add_argument("--output", default="report/role_a")
    args = parser.parse_args()
    generate(load_config(args.config), args.belgium_dir, args.output)


if __name__ == "__main__":
    main()
