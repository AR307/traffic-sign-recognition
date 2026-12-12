"""
GTSRB data pipeline.

Data loading and preprocessing choices:
  * Validation split is done BY TRACK. Each physical sign was filmed as a track of
    ~30 consecutive frames (file name 000XX_000YY.ppm, XX = track id). A random
    split would put near-identical frames in train and val -> inflated val accuracy.
  * Optional ROI crop using the bounding box given in the annotation CSV.
  * No horizontal flip in augmentation: flipping changes the meaning of some signs
    (e.g. "turn left" <-> "turn right").
  * Class imbalance (~210 to ~2250 images per class) is handled with
    WeightedRandomSampler (weight = 1 / class frequency).
  * Normalization uses legacy constants to match existing checkpoints. Their original
    derivation is unrecorded; train-only ROI statistics differ (see report/role_a/).
  * Training uses the ROI crop, so images given to the GUI / --image should be
    tightly cropped around the sign as well (see README).
"""
import csv
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from src.utils import seed_worker

# Legacy normalization constants retained for compatibility with trained checkpoints.
# Their original computation is not recorded. Recompute train-only ROI statistics
# with `python -m src.eda --stats`; changing these requires new training runs.
GTSRB_MEAN = (0.3403, 0.3121, 0.3214)
GTSRB_STD = (0.2724, 0.2608, 0.2669)
NORM_STATS = {"gtsrb": (GTSRB_MEAN, GTSRB_STD)}


@dataclass
class Sample:
    path: str
    roi: Tuple[int, int, int, int]  # x1, y1, x2, y2
    label: int
    track: int = -1


# ---------------------------------------------------------------- annotations
def _read_csv(csv_path: str) -> List[dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def _row_to_sample(row: dict, img_dir: str, track: int = -1) -> Sample:
    roi = (int(row["Roi.X1"]), int(row["Roi.Y1"]), int(row["Roi.X2"]), int(row["Roi.Y2"]))
    return Sample(os.path.join(img_dir, row["Filename"]), roi, int(row["ClassId"]), track)


def load_train_samples(data_dir: str) -> List[Sample]:
    """Read every GT-xxxxx.csv under Final_Training/Images/<class>/."""
    root = os.path.join(data_dir, "Final_Training", "Images")
    samples = []
    for class_dir in sorted(os.listdir(root)):
        folder = os.path.join(root, class_dir)
        if not os.path.isdir(folder):
            continue
        for row in _read_csv(os.path.join(folder, f"GT-{class_dir}.csv")):
            track = int(row["Filename"].split("_")[0])
            samples.append(_row_to_sample(row, folder, track))
    return samples


def load_test_samples(data_dir: str) -> List[Sample]:
    """Test images + labels from GT-final_test.csv (from GTSRB_Final_Test_GT.zip)."""
    img_dir = os.path.join(data_dir, "Final_Test", "Images")
    rows = _read_csv(os.path.join(data_dir, "GT-final_test.csv"))
    return [_row_to_sample(r, img_dir) for r in rows]


def split_by_track(samples: List[Sample], val_ratio: float, seed: int):
    """Hold out whole tracks (per class) for validation -> no frame leakage."""
    # GTSRB track structure: https://github.com/houbensebastian/GermanTrafficSignBenchmarks#gtsrb--german-traffic-sign-recognition-benchmark
    if not 0 < val_ratio < 1:
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}")

    groups = defaultdict(list)                      # (class, track) -> samples
    for sample in samples:
        groups[(sample.label, sample.track)].append(sample)

    tracks_per_class = defaultdict(list)
    for (label, track) in groups:
        tracks_per_class[label].append(track)

    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(tracks_per_class):
        tracks = sorted(tracks_per_class[label])
        if len(tracks) < 2:
            raise ValueError(
                f"Class {label} has only {len(tracks)} track; at least 2 are required "
                "for a leakage-free train/validation split"
            )
        rng.shuffle(tracks)
        n_val = min(len(tracks) - 1, max(1, round(len(tracks) * val_ratio)))
        val_tracks = set(tracks[:n_val])
        for track in tracks:
            split = val if track in val_tracks else train
            split.extend(groups[(label, track)])
    return train, val


# ------------------------------------------------------------------- dataset
class GTSRBDataset(Dataset):
    def __init__(self, samples: List[Sample], transform=None, crop_roi: bool = True):
        self.samples = samples
        self.transform = transform
        self.crop_roi = crop_roi

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        with Image.open(sample.path) as source:
            img = source.convert("RGB")
        if self.crop_roi:
            img = img.crop(sample.roi)
        if self.transform:
            img = self.transform(img)
        return img, sample.label

    @property
    def labels(self) -> List[int]:
        return [s.label for s in self.samples]


def norm_stats(cfg: dict):
    """Return the named constants; older checkpoints default to the legacy values."""
    return NORM_STATS[cfg.get("normalize", "gtsrb")]


def build_transforms(img_size: int, train: bool, augment: bool = True, normalize: str = "gtsrb"):
    # Transform reference: https://docs.pytorch.org/vision/stable/transforms.html
    mean, std = NORM_STATS[normalize]
    steps = [transforms.Resize((img_size, img_size))]
    if train and augment:
        steps += [
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


def make_balanced_sampler(labels: List[int], generator=None) -> WeightedRandomSampler:
    """Sampling with probability proportional to 1 / class frequency."""
    # https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler
    counts = Counter(labels)
    weights = torch.tensor([1.0 / counts[y] for y in labels], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True,
                                 generator=generator)


def _loader_kwargs(cfg: dict) -> dict:
    return dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
                pin_memory=torch.cuda.is_available(),          # faster CPU->GPU copy
                persistent_workers=cfg["num_workers"] > 0,     # keep workers between epochs
                worker_init_fn=seed_worker)


def build_test_loader(cfg: dict):
    """Official test set loader, or None if GT-final_test.csv is missing."""
    if not os.path.exists(os.path.join(cfg["data_dir"], "GT-final_test.csv")):
        return None
    norm = cfg.get("normalize", "gtsrb")
    test_ds = GTSRBDataset(load_test_samples(cfg["data_dir"]),
                           build_transforms(cfg["img_size"], False, normalize=norm), cfg["crop_roi"])
    return DataLoader(test_ds, shuffle=False, **_loader_kwargs(cfg))


def build_dataloaders(cfg: dict, with_test: bool = False):
    """Return train / val (/ test if with_test) DataLoaders according to config."""
    all_train = load_train_samples(cfg["data_dir"])
    train_s, val_s = split_by_track(all_train, cfg["val_ratio"], cfg["seed"])

    size, crop, norm = cfg["img_size"], cfg["crop_roi"], cfg.get("normalize", "gtsrb")
    train_ds = GTSRBDataset(train_s, build_transforms(size, True, cfg["augment"], norm), crop)
    val_ds = GTSRBDataset(val_s, build_transforms(size, False, normalize=norm), crop)

    # a seeded generator makes shuffling / weighted sampling reproducible
    gen = torch.Generator().manual_seed(cfg["seed"])
    sampler = (make_balanced_sampler(train_ds.labels, gen)
               if cfg["balanced_sampling"] else None)
    common = _loader_kwargs(cfg)
    train_loader = DataLoader(train_ds, sampler=sampler, shuffle=sampler is None,
                              generator=gen, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    if with_test:
        return train_loader, val_loader, build_test_loader(cfg)
    return train_loader, val_loader
