"""Shared helpers: config loading, seeding, device selection, class names."""
import argparse
import os
import platform
import random
from typing import Optional

import numpy as np
import torch
import yaml

CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5t", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Vehicles over 3.5t prohibited",
    "No entry", "General caution", "Dangerous curve to the left",
    "Dangerous curve to the right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows on the right", "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing", "Beware of ice/snow",
    "Wild animals crossing", "End of all speed and passing limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left",
    "Keep right", "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5t",
]
NUM_CLASSES = len(CLASS_NAMES)  # 43


def int_list(s: str) -> list:
    """'32,64,128' -> [32, 64, 128] (for --resnet_widths / --resnet_blocks)."""
    return [int(v) for v in s.split(",")]


def str2bool(s: str) -> bool:
    if s.lower() in ("true", "1", "yes"):
        return True
    if s.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {s!r}")


def load_config(path: str = "config.yaml", overrides: Optional[dict] = None) -> dict:
    """Load YAML config and apply non-None command-line overrides."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """CLI flags that override config.yaml (used by main.py and src/train.py)."""
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data_dir", help="path to GTSRB root folder")
    parser.add_argument("--model", choices=["cnn", "multiscale_cnn", "myresnet"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--momentum", type=float, help="sgd only")
    parser.add_argument("--grad_clip", type=float)
    parser.add_argument("--early_stop_patience", type=int)
    parser.add_argument("--optimizer", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--img_size", type=int)
    parser.add_argument("--label_smoothing", type=float)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--resnet_widths", type=int_list, help="myresnet only, e.g. 32,64,128")
    parser.add_argument("--resnet_blocks", type=int_list, help="myresnet only, e.g. 2,2,2")
    parser.add_argument("--residual", type=str2bool, help="myresnet only: skip connections on/off")
    parser.add_argument("--se", type=str2bool, help="myresnet only: Squeeze-and-Excitation on/off")
    parser.add_argument("--resnet_dropout", type=float, help="myresnet only: head dropout")
    parser.add_argument("--crop_roi", type=str2bool)
    parser.add_argument("--augment", type=str2bool)
    parser.add_argument("--balanced_sampling", type=str2bool)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--amp", type=str2bool, help="mixed precision on GPU")
    parser.add_argument("--deterministic", type=str2bool)
    parser.add_argument("--tag", default="", help="name suffix for this experiment")
    return parser


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Make experiments reproducible (also see seed_worker / DataLoader generator)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: give every worker a reproducible numpy/random seed."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def environment_info(device: torch.device) -> dict:
    """Software / hardware versions, logged with every experiment for the report."""
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type
    return dict(python=platform.python_version(), torch=torch.__version__, device=gpu)


def count_parameters(model) -> tuple:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def experiment_name(cfg: dict) -> str:
    """Name that encodes every setting we vary in experiments, so runs never collide.

    Settings at their usual value are left out to keep names short, e.g.
        cnn_img48_adam_lr0.001_bs64
        cnn_img48_adam_lr0.001_bs64_noaug_ls0.1_baseline
        myresnet_img48_adam_lr0.001_bs64_w32-64-128_b2-2-2
        myresnet_img48_adam_lr0.001_bs64_w32-64-128_b3-3-3_plain
    Settings not in the name (epochs, grad_clip, val_ratio, ...) are still recorded in
    experiments.csv and in results/<name>_config.yaml.
    """
    name = (f"{cfg['model']}_img{cfg['img_size']}_{cfg['optimizer']}"
            f"_lr{cfg['lr']}_bs{cfg['batch_size']}")
    if not cfg.get("augment", True):
        name += "_noaug"
    if not cfg.get("balanced_sampling", True):
        name += "_nobal"
    if cfg.get("weight_decay", 1e-4) != 1e-4:
        name += f"_wd{cfg['weight_decay']}"
    if cfg["optimizer"] == "sgd" and cfg.get("momentum", 0.9) != 0.9:
        name += f"_mom{cfg['momentum']}"
    if cfg.get("label_smoothing", 0):
        name += f"_ls{cfg['label_smoothing']}"
    if not cfg.get("crop_roi", True):
        name += "_nocrop"
    if cfg["model"] in ("cnn", "multiscale_cnn") and cfg.get("dropout", 0.3) != 0.3:
        name += f"_do{cfg['dropout']}"
    if cfg.get("seed", 42) != 42:
        name += f"_seed{cfg['seed']}"
    if cfg["model"] == "myresnet":
        name += "_w" + "-".join(map(str, cfg["resnet_widths"]))
        name += "_b" + "-".join(map(str, cfg["resnet_blocks"]))
        if not cfg.get("residual", True):
            name += "_plain"
        if cfg.get("se", False):
            name += "_se"
        if cfg.get("resnet_dropout", 0.0):
            name += f"_rdo{cfg['resnet_dropout']}"
    if cfg.get("tag"):
        name += f"_{cfg['tag']}"
    return name


def unique_name(name: str, cfg: dict) -> str:
    """Append _run2, _run3 ... if a checkpoint or result record with this name exists."""
    def taken(n):
        return (os.path.exists(os.path.join(cfg["weights_dir"], f"{n}.pt"))
                or os.path.exists(os.path.join(cfg["results_dir"], "runs", f"{n}.json")))
    candidate, i = name, 2
    while taken(candidate):
        candidate, i = f"{name}_run{i}", i + 1
    return candidate


def ensure_dirs(cfg: dict) -> None:
    os.makedirs(cfg["results_dir"], exist_ok=True)
    os.makedirs(cfg["weights_dir"], exist_ok=True)
