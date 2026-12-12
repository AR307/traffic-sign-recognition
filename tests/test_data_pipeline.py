"""Focused tests for Role A data preparation and BelgiumTSC evaluation."""
import csv

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms as tv_transforms

from src import belgium_eval
from src.dataset import (
    GTSRB_MEAN,
    GTSRB_STD,
    GTSRBDataset,
    Sample,
    build_dataloaders,
    build_transforms,
    make_balanced_sampler,
    split_by_track,
)

FIELDS = ["Filename", "Width", "Height", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2", "ClassId"]


def _save_image(path, colour=(64, 128, 192), size=8):
    Image.new("RGB", (size, size), colour).save(path)


def _write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(FIELDS)
        writer.writerows(rows)


def test_split_by_track_is_reproducible_stratified_and_leak_free():
    samples = [
        Sample(f"{label}_{track}_{frame}", (0, 0, 1, 1), label, track)
        for label in range(3) for track in range(10) for frame in range(2)
    ]
    train_a, val_a = split_by_track(samples, 0.2, seed=7)
    train_b, val_b = split_by_track(list(reversed(samples)), 0.2, seed=7)

    track_set = lambda xs: {(sample.label, sample.track) for sample in xs}
    assert track_set(train_a).isdisjoint(track_set(val_a))
    assert track_set(train_a) == track_set(train_b)
    assert track_set(val_a) == track_set(val_b)
    assert {label: sum(sample.label == label for sample in val_a) for label in range(3)} == {
        0: 4, 1: 4, 2: 4
    }


@pytest.mark.parametrize("ratio", [0, 1, -0.1, 1.1])
def test_split_by_track_rejects_invalid_ratio(ratio):
    with pytest.raises(ValueError, match="val_ratio"):
        split_by_track([Sample("x", (0, 0, 1, 1), 0, 0)], ratio, seed=0)


def test_split_by_track_rejects_class_with_one_track():
    samples = [Sample(f"x{i}", (0, 0, 1, 1), 0, 0) for i in range(2)]
    with pytest.raises(ValueError, match="at least 2"):
        split_by_track(samples, 0.2, seed=0)


def test_roi_resize_and_gtsrb_normalization(tmp_path):
    pixels = np.zeros((4, 4, 3), dtype=np.uint8)
    pixels[:] = (255, 0, 0)
    pixels[1:3, 1:3] = (64, 128, 192)
    path = tmp_path / "sample.png"
    Image.fromarray(pixels).save(path)

    dataset = GTSRBDataset(
        [Sample(str(path), (1, 1, 3, 3), 7, 0)],
        transform=build_transforms(2, train=False),
        crop_roi=True,
    )
    tensor, label = dataset[0]
    expected = torch.tensor([
        (64 / 255 - GTSRB_MEAN[0]) / GTSRB_STD[0],
        (128 / 255 - GTSRB_MEAN[1]) / GTSRB_STD[1],
        (192 / 255 - GTSRB_MEAN[2]) / GTSRB_STD[2],
    ])
    assert tensor.shape == (3, 2, 2) and label == 7
    assert torch.allclose(tensor[:, 0, 0], expected, atol=1e-6)


def test_augmentation_has_no_horizontal_flip_and_eval_is_deterministic():
    train_tf = build_transforms(48, train=True, augment=True)
    eval_tf = build_transforms(48, train=False, augment=True)
    assert any(isinstance(step, tv_transforms.RandomRotation) for step in train_tf.transforms)
    assert not any(isinstance(step, tv_transforms.RandomHorizontalFlip) for step in train_tf.transforms)
    assert not any(isinstance(step, tv_transforms.RandomRotation) for step in eval_tf.transforms)

    image = Image.new("RGB", (12, 10), (80, 120, 160))
    assert torch.equal(eval_tf(image), eval_tf(image))


def test_balanced_sampler_uses_inverse_class_frequency():
    sampler = make_balanced_sampler([0, 0, 0, 1], torch.Generator().manual_seed(0))
    assert torch.allclose(sampler.weights, torch.tensor([1 / 3, 1 / 3, 1 / 3, 1.0],
                                                       dtype=torch.double))


def test_dataloader_contract_and_track_split(tmp_path):
    data_root = tmp_path / "GTSRB"
    train_root = data_root / "Final_Training" / "Images"
    for label in range(2):
        folder = train_root / f"{label:05d}"
        folder.mkdir(parents=True)
        rows = []
        for track in range(2):
            for frame in range(2):
                name = f"{track:05d}_{frame:05d}.ppm"
                _save_image(folder / name, colour=(40 + label * 20, 100, 160))
                rows.append([name, 8, 8, 1, 1, 7, 7, label])
        _write_rows(folder / f"GT-{label:05d}.csv", rows)

    cfg = {
        "data_dir": str(data_root), "img_size": 6, "val_ratio": 0.5, "seed": 4,
        "crop_roi": True, "augment": False, "balanced_sampling": False,
        "normalize": "gtsrb", "batch_size": 4, "num_workers": 0,
    }
    train_loader, val_loader = build_dataloaders(cfg)
    train_x, train_y = next(iter(train_loader))
    val_x, val_y = next(iter(val_loader))
    assert train_x.shape == val_x.shape == (4, 3, 6, 6)
    assert sorted(train_y.tolist()) == sorted(val_y.tolist()) == [0, 0, 1, 1]

    train_tracks = {(s.label, s.track) for s in train_loader.dataset.samples}
    val_tracks = {(s.label, s.track) for s in val_loader.dataset.samples}
    assert train_tracks.isdisjoint(val_tracks)


def _make_belgium_class(root, class_id, rows, existing_names):
    folder = root / f"{class_id:05d}"
    folder.mkdir(parents=True)
    for name in existing_names:
        _save_image(folder / name)
    _write_rows(folder / f"GT-{class_id:05d}.csv", rows)


def test_belgium_mapping_includes_verified_zero_sample_categories():
    assert belgium_eval.BELGIUM_TO_GTSRB[11] == 26   # A33: traffic signals
    assert belgium_eval.BELGIUM_TO_GTSRB[36] == 36   # D3b: straight or right
    assert len(belgium_eval.BELGIUM_TO_GTSRB) == 22


def test_mapping_csv_matches_evaluator():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "class_mapping.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len({row["belgium_id"] for row in rows})
    assert {int(row["belgium_id"]): int(row["gtsrb_id"]) for row in rows} == belgium_eval.BELGIUM_TO_GTSRB
    assert next(row for row in rows if row["belgium_id"] == "25")["limitation"]


def test_belgium_loader_deduplicates_csv_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(belgium_eval, "BELGIUM_TO_GTSRB", {0: 22})
    row = ["a.ppm", 8, 8, 1, 1, 7, 7, 0]
    _make_belgium_class(tmp_path, 0, [row, row], ["a.ppm"])
    samples = belgium_eval.load_belgium_samples(str(tmp_path))
    assert len(samples) == 1 and samples[0].label == 22


def test_belgium_loader_reports_missing_images(tmp_path, monkeypatch):
    monkeypatch.setattr(belgium_eval, "BELGIUM_TO_GTSRB", {0: 22})
    row = ["missing.ppm", 8, 8, 1, 1, 7, 7, 0]
    _make_belgium_class(tmp_path, 0, [row], [])
    with pytest.raises(FileNotFoundError, match="listed in CSV"):
        belgium_eval.load_belgium_samples(str(tmp_path))
    assert belgium_eval.load_belgium_samples(str(tmp_path), strict=False) == []


def test_belgium_evaluation_keeps_full_gtsrb_output_space(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(belgium_eval, "BELGIUM_TO_GTSRB", {0: 22})
    row = ["a.ppm", 8, 8, 1, 1, 7, 7, 0]
    _make_belgium_class(tmp_path / "Testing", 0, [row], ["a.ppm"])

    class FixedModel(torch.nn.Module):
        def forward(self, x):
            assert not torch.is_grad_enabled()
            logits = torch.zeros(len(x), 43, device=x.device)
            logits[:, 0] = 10  # Non-shared prediction must still count as wrong.
            return logits

    cfg = {"experiment": "fixture", "model": "cnn", "img_size": 8,
           "results_dir": str(tmp_path / "results"), "crop_roi": True}
    monkeypatch.setattr(belgium_eval, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(belgium_eval, "load_checkpoint", lambda *args: (FixedModel().eval(), cfg))
    loss, accuracy = belgium_eval.evaluate_belgium("unused", str(tmp_path / "Testing"))
    assert accuracy == 0 and loss > 9
    record = json.loads((tmp_path / "results/belgium/fixture_belgium.json").read_text())
    assert record["belgium_images"] == 1 and record["observed_classes"] == 1


@pytest.mark.parametrize("mode", [[], ["--evaluate"], ["--image", "sign.png"]])
def test_main_missing_weights_has_short_error(tmp_path, monkeypatch, capsys, mode):
    import main
    import sys

    missing = str(tmp_path / "missing.pt")
    monkeypatch.setattr(sys, "argv", ["main.py", "--weights", missing] + mode)
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 1
    assert "Weights not found" in capsys.readouterr().err


def test_main_forwards_explicit_evaluation_config(tmp_path, monkeypatch):
    import main
    import sys
    from src import evaluate

    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    calls = []
    monkeypatch.setattr(evaluate, "main", lambda argv: calls.append(argv))
    argv = ["main.py", "--evaluate", "--weights", str(checkpoint), "--config=local.yaml"]
    monkeypatch.setattr(sys, "argv", argv)
    main.main()
    assert calls == [["--weights", str(checkpoint), "--config", "local.yaml"]]
    assert sys.argv == argv


def test_main_default_evaluation_keeps_checkpoint_paths(tmp_path, monkeypatch):
    import main
    import sys
    from src import evaluate

    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    calls = []
    monkeypatch.setattr(evaluate, "main", lambda argv: calls.append(argv))
    monkeypatch.setattr(sys, "argv", ["main.py", "--evaluate", "--weights", str(checkpoint)])
    main.main()
    assert calls == [["--weights", str(checkpoint)]]


def test_local_evaluation_config_cannot_override_checkpoint_preprocessing(tmp_path):
    import yaml
    from src.evaluate import evaluation_config

    checkpoint_cfg = {"data_dir": "old", "results_dir": "old_results", "img_size": 48,
                      "crop_roi": True, "normalize": "gtsrb", "model": "cnn"}
    local = tmp_path / "local.yaml"
    local.write_text(yaml.safe_dump({"data_dir": "new", "results_dir": "new_results",
                                    "img_size": 999, "model": "myresnet", "crop_roi": False}))
    actual = evaluation_config(checkpoint_cfg, str(local))
    assert actual == dict(checkpoint_cfg, data_dir="new", results_dir="new_results")
    assert checkpoint_cfg["data_dir"] == "old"
