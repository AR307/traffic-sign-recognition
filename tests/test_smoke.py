"""
Smoke tests: run with `pytest -q` (no dataset or GPU needed, ~30 s on CPU).
A tiny fake GTSRB folder is generated so the whole pipeline (train -> evaluate ->
Grad-CAM -> predict) is exercised end to end.
"""
import csv
import os
import sys

import pytest
import torch
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.dataset import Sample, split_by_track                       # noqa: E402
from src.gradcam import GradCAM                                      # noqa: E402
from src.models import build_model, get_gradcam_layer               # noqa: E402
from src.utils import NUM_CLASSES, experiment_name, load_config      # noqa: E402

FIELDS = ["Filename", "Width", "Height", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2", "ClassId"]


def _cfg(**kw):
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    cfg.update(**kw)
    return cfg


# ------------------------------------------------------------------ models
def _myresnet_or_skip(**kw):
    """Build MyResNet; skip the test while src/models/my_resnet.py is still a skeleton."""
    try:
        return build_model(_cfg(model="myresnet", **kw))
    except NotImplementedError:
        pytest.skip("MyResNet not implemented yet (src/models/my_resnet.py)")


def _check_forward_and_gradcam(net, cfg, size=48, cam=12):
    x = torch.randn(2, 3, size, size)
    assert net(x).shape == (2, NUM_CLASSES)
    layer = get_gradcam_layer(net, cfg)
    with GradCAM(net, layer) as gc:
        heat, cls, prob, cam_size = gc(x[:1])
    assert cam_size == (cam, cam)
    assert heat.shape == (size, size) and 0 <= prob <= 1 and 0 <= cls < NUM_CLASSES
    assert not layer._forward_hooks and not layer._backward_hooks      # hooks removed


def test_cnn_forward_and_gradcam():
    cfg = _cfg(model="cnn")
    _check_forward_and_gradcam(build_model(cfg), cfg)


def test_multiscale_cnn_forward_and_gradcam():
    cfg = _cfg(model="multiscale_cnn")
    _check_forward_and_gradcam(build_model(cfg), cfg)


@pytest.mark.parametrize("residual", [True, False])
def test_myresnet_forward_and_gradcam(residual):
    net = _myresnet_or_skip(residual=residual)
    _check_forward_and_gradcam(net, _cfg(model="myresnet", residual=residual))


def test_myresnet_se_forward_and_gradcam():
    plain_res = _myresnet_or_skip(se=False)
    se_res = _myresnet_or_skip(se=True)
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(se_res) > count(plain_res)
    _check_forward_and_gradcam(se_res, _cfg(model="myresnet", se=True))


def test_myresnet_deeper_has_more_parameters():
    """resnet_blocks really changes the depth of the network."""
    deep = _myresnet_or_skip(resnet_blocks=[3, 3, 3])
    shallow = _myresnet_or_skip(resnet_blocks=[2, 2, 2])
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(deep) > count(shallow)


def test_myresnet_matches_torchvision_resnet18_parameter_count():
    """Correctness check for the report: ResNet18 configuration -> 11,689,512 parameters."""
    from src.models import my_resnet
    try:
        net = my_resnet.MyResNet(1000, widths=(64, 128, 256, 512), blocks=(2, 2, 2, 2),
                                 imagenet_stem=True)
    except NotImplementedError:
        pytest.skip("MyResNet not implemented yet")
    except TypeError:
        pytest.skip("MyResNet has no imagenet_stem option")
    assert sum(p.numel() for p in net.parameters()) == 11_689_512


def test_summary_tables_union_columns(tmp_path):
    from src.summary import RUNS, load_records, rebuild, save_record
    save_record(str(tmp_path), RUNS, "a", {"experiment": "a", "started": "1", "lr": 0.1})
    save_record(str(tmp_path), RUNS, "b", {"experiment": "b", "started": "2", "wd": 0.01})
    path = rebuild(str(tmp_path), RUNS)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert [r["experiment"] for r in rows] == ["a", "b"] and rows[0]["wd"] == ""
    assert len(load_records(str(tmp_path), RUNS)) == 2


def test_experiment_names_differ_for_ablations():
    base = _cfg()
    names = {experiment_name(dict(base, **kw)) for kw in [
        {}, {"augment": False}, {"balanced_sampling": False}, {"label_smoothing": 0.1},
        {"img_size": 32}, {"dropout": 0.5},
        {"weight_decay": 1e-3}, {"optimizer": "sgd", "momentum": 0.8}, {"optimizer": "sgd"},
        {"model": "myresnet"}, {"model": "myresnet", "residual": False},
        {"model": "myresnet", "resnet_blocks": [3, 3, 3]},
        {"model": "myresnet", "resnet_widths": [16, 32, 64]}]}
    assert len(names) == 13


def test_split_by_track_has_no_leakage():
    samples = [Sample(f"{c}_{t}_{i}", (0, 0, 1, 1), c, t)
               for c in range(3) for t in range(10) for i in range(5)]
    train, val = split_by_track(samples, 0.2, seed=0)
    tr = {(s.label, s.track) for s in train}
    va = {(s.label, s.track) for s in val}
    assert tr.isdisjoint(va) and len(train) + len(val) == len(samples)


# ------------------------------------------------------------------ end to end
def _make_fake_gtsrb(root, tracks=2, per_track=3, size=40):
    train_root = os.path.join(root, "Final_Training", "Images")
    for c in range(NUM_CLASSES):
        folder = os.path.join(train_root, f"{c:05d}")
        os.makedirs(folder)
        rows = []
        for t in range(tracks):
            for i in range(per_track):
                name = f"{t:05d}_{i:05d}.ppm"
                Image.new("RGB", (size, size), (c * 5, 100, 200 - c * 4)).save(
                    os.path.join(folder, name))
                rows.append([name, size, size, 5, 5, size - 5, size - 5, c])
        with open(os.path.join(folder, f"GT-{c:05d}.csv"), "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(FIELDS)
            w.writerows(rows)
    test_dir = os.path.join(root, "Final_Test", "Images")
    os.makedirs(test_dir)
    with open(os.path.join(root, "GT-final_test.csv"), "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(FIELDS)
        for c in range(NUM_CLASSES):
            name = f"{c:05d}.ppm"
            Image.new("RGB", (size, size), (c * 5, 100, 200 - c * 4)).save(
                os.path.join(test_dir, name))
            w.writerow([name, size, size, 5, 5, size - 5, size - 5, c])
    return os.path.join(test_dir, "00000.ppm")


def test_train_evaluate_gradcam_predict(tmp_path, monkeypatch):
    image = _make_fake_gtsrb(str(tmp_path / "GTSRB"))
    cfg = _cfg()
    cfg.update(data_dir=str(tmp_path / "GTSRB"), results_dir=str(tmp_path / "results"),
               weights_dir=str(tmp_path / "weights"), epochs=1, batch_size=32,
               num_workers=0, img_size=32)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))

    from src.train import train
    ckpt = train(dict(cfg))
    best = os.path.join(cfg["weights_dir"], "best_cnn.pt")
    assert os.path.exists(ckpt) and os.path.exists(best)
    ckpt2 = train(dict(cfg))                       # same settings -> must not overwrite
    assert ckpt2 != ckpt
    name = os.path.splitext(os.path.basename(ckpt))[0]
    runs = os.path.join(cfg["results_dir"], "runs")
    assert sorted(os.listdir(runs)) == sorted(
        os.path.splitext(os.path.basename(c))[0] + ".json" for c in (ckpt, ckpt2))
    with open(os.path.join(cfg["results_dir"], "experiments.csv")) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and rows[0]["weight_decay"] == str(cfg["weight_decay"])

    # a run on a different validation split must not replace best_cnn.pt
    from src.train import update_best
    best_before = torch.load(best, weights_only=False)["experiment"]
    assert not update_best(ckpt2, 1.0, dict(cfg, seed=7))
    assert torch.load(best, weights_only=False)["experiment"] == best_before
    with open(os.path.join(cfg["results_dir"], f"{name}_config.yaml")) as f:
        saved = yaml.safe_load(f)
    assert saved["weight_decay"] == cfg["weight_decay"] and saved["experiment"] == name

    from src import evaluate
    monkeypatch.setattr(sys, "argv", ["evaluate", "--weights", best])
    evaluate.main()
    assert os.path.exists(os.path.join(cfg["results_dir"], f"{best_before}_test_report.txt"))
    assert os.path.exists(os.path.join(cfg["results_dir"], "tests", f"{best_before}.json"))
    assert os.path.exists(os.path.join(cfg["results_dir"], "test_results.csv"))

    from src.gradcam import run_gradcam
    model, loaded_cfg = evaluate.load_checkpoint(best, torch.device("cpu"))
    out = run_gradcam(model, loaded_cfg, image, str(tmp_path / "cam.png"))
    assert os.path.exists(out)

    import main
    results, _ = main.predict(image, best)
    assert len(results) == 3 and abs(sum(p for _, p in results)) <= 1.0001

    # Also smoke-test zero-shot BelgiumTSC evaluation on a synthetic shared sign folder (00021 -> Stop=14)
    btsc_dir = tmp_path / "BelgiumTSC" / "Testing" / "00021"
    btsc_dir.mkdir(parents=True)
    Image.new("RGB", (40, 40), (200, 30, 30)).save(btsc_dir / "00001_00000.ppm")
    with open(btsc_dir / "GT-00021.csv", "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(FIELDS)
        w.writerow(["00001_00000.ppm", 40, 40, 4, 4, 36, 36, 21])
    from src.belgium_eval import evaluate_belgium
    bel_rec = evaluate_belgium(best, str(tmp_path / "BelgiumTSC" / "Testing"), str(tmp_path / "results"))
    assert bel_rec["strict_samples"] == 1 and 0.0 <= bel_rec["strict_acc"] <= 1.0
