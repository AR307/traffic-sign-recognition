"""Tests for the CNN variants, the tuning runner and the curve comparison (Role B)."""
import csv
import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import cnn_experiments                                     # noqa: E402
from src.compare_curves import plot_histories, read_history, resolve  # noqa: E402
from src.gradcam import GradCAM                                     # noqa: E402
from src.models import build_model, get_gradcam_layer               # noqa: E402
from src.models.cnn import BaselineCNN, TrafficSignCNN, build_cnn   # noqa: E402
from src.utils import NUM_CLASSES, experiment_name, load_config     # noqa: E402


def _cfg(**kw):
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    cfg.update(**kw)
    return cfg


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("variant,cls", [("baseline", BaselineCNN), ("improved", TrafficSignCNN)])
def test_cnn_variants_forward_and_gradcam(variant, cls):
    cfg = _cfg(model="cnn", cnn_variant=variant)
    net = build_model(cfg)
    assert isinstance(net, cls)
    x = torch.randn(2, 3, 48, 48)
    assert net(x).shape == (2, NUM_CLASSES)
    layer = get_gradcam_layer(net, cfg)
    with GradCAM(net, layer) as gc:
        heat, _, prob, cam_size = gc(x[:1])
    assert cam_size == (12, 12) and heat.shape == (48, 48) and 0 <= prob <= 1
    assert not layer._forward_hooks and not layer._backward_hooks


def test_baseline_is_simpler_but_has_more_parameters():
    """Baseline: no BatchNorm / Dropout, but the flatten->FC layer makes it ~4x larger."""
    base, improved = build_cnn(NUM_CLASSES, "baseline"), build_cnn(NUM_CLASSES, "improved")
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(base) == 1_204_715 and count(improved) == 331_531
    kinds = {type(m) for m in base.modules()}
    assert torch.nn.BatchNorm2d not in kinds and torch.nn.Dropout not in kinds


def test_unknown_cnn_variant_is_rejected():
    with pytest.raises(ValueError, match="cnn_variant"):
        build_cnn(NUM_CLASSES, "huge")


def test_old_configs_without_cnn_variant_build_the_improved_cnn():
    cfg = _cfg(model="cnn")
    cfg.pop("cnn_variant")
    assert isinstance(build_model(cfg), TrafficSignCNN)


def test_experiment_names_for_cnn_variants():
    improved = experiment_name(_cfg(model="cnn"))
    baseline = experiment_name(_cfg(model="cnn", cnn_variant="baseline"))
    assert baseline == improved + "_baseline"
    # dropout is not part of the baseline model, so it must not appear in its name
    assert experiment_name(_cfg(model="cnn", cnn_variant="baseline", dropout=0.5)) == baseline
    assert experiment_name(_cfg(model="cnn", dropout=0.5)).endswith("_do0.5")


# ------------------------------------------------------------------ tuning runner
def test_every_group_uses_known_runs_and_reference_is_shared():
    for group, tags in cnn_experiments.GROUPS.items():
        assert set(tags) <= set(cnn_experiments.RUNS), group
        assert group in cnn_experiments.REFERENCE_LABELS
    plan = cnn_experiments.planned_runs(list(cnn_experiments.GROUPS), [None])
    tags = [t for t, _ in plan]
    assert len(tags) == len(set(tags)) == len(cnn_experiments.RUNS)


def test_command_changes_one_setting_and_passes_tag_and_seed():
    cmd = cnn_experiments.command("B_lr0.01", 1, ["--deterministic", "false"])
    assert cmd[1:4] == ["-m", "src.train", "--model"]
    joined = " ".join(cmd)
    assert "--lr 0.01" in joined and "--tag B_lr0.01" in joined and "--seed 1" in joined
    assert joined.endswith("--deterministic false")
    assert "--seed" not in " ".join(cnn_experiments.command("B_improved", None, []))


def _fake_run(results, tag, acc, seed=42, minute="00"):
    name = f"cnn_img48_adam_lr0.001_bs64_{tag}_1208-10{minute}"
    os.makedirs(results / "runs", exist_ok=True)
    record = dict(experiment=name, started=f"2026-12-08 10:{minute}", model="cnn", seed=seed,
                  params=331531, best_val_acc=acc, best_epoch=3, epochs_run=3, train_minutes=1.0)
    (results / "runs" / f"{name}.json").write_text(json.dumps(record))
    with open(results / f"{name}_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "grad_norm", "lr"])
        for e in range(1, 4):
            w.writerow([e, 1.0 / e, 0.5 + e / 10, 1.2 / e, 0.4 + e / 10, 1.0, 0.001])
    return name


def test_find_runs_matches_tag_exactly(tmp_path):
    _fake_run(tmp_path, "B_lr0.01", 0.95)
    _fake_run(tmp_path, "B_lr0.0001", 0.90)          # must not match "B_lr0.01"
    runs = cnn_experiments.find_runs("B_lr0.01", str(tmp_path))
    assert len(runs) == 1 and runs[0]["best_val_acc"] == 0.95


def test_report_writes_summary_and_figures(tmp_path):
    results, figs = tmp_path / "results", tmp_path / "figs"
    _fake_run(results, "B_baseline", 0.95, minute="01")
    best = _fake_run(results, "B_improved", 0.98, minute="02")
    _fake_run(results, "B_improved", 0.97, seed=1, minute="03")
    rows = cnn_experiments.report(["architecture"], str(results), str(figs))
    assert [r["tag"] for r in rows] == ["B_baseline", "B_improved"]
    assert rows[1]["experiment"] == best                         # seed 42 run, not seed 1
    assert (figs / "cnn_architecture.png").exists()
    with open(results / "cnn_tuning_summary.csv") as f:
        assert len(list(csv.DictReader(f))) == 2


# ------------------------------------------------------------------ curve comparison
def test_compare_curves_resolves_patterns_and_plots(tmp_path):
    a = _fake_run(tmp_path, "B_bs32", 0.9, minute="01")
    b = _fake_run(tmp_path, "B_bs128", 0.9, minute="02")
    assert resolve(["*_B_bs32_*"], str(tmp_path)) == [a]
    with pytest.raises(FileNotFoundError):
        resolve(["nothing_*"], str(tmp_path))
    curves = [(n, read_history(str(tmp_path / f"{n}_history.csv"))) for n in (a, b)]
    assert len(curves[0][1]) == 3 and curves[0][1][0]["val_loss"] == 1.2
    out = plot_histories(curves, str(tmp_path / "cmp.png"), "test")
    assert os.path.exists(out)
