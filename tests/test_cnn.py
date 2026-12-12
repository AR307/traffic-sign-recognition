"""Tests for the CNN models, analysis tools and the experiment runner (Role B)."""
import csv
import json
import os
import sys

import pytest
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import cnn_experiments                                      # noqa: E402
from src.cnn_gradients import layer_gradient_norms, plot, save_csv, weight_layers  # noqa: E402
from src.cnn_layers import check, layer_table, to_markdown            # noqa: E402
from src.cnn_visualize import capture_feature_maps, plot_feature_maps, plot_filters  # noqa: E402
from src.cnn_visualize import first_stage_layers                     # noqa: E402
from src.compare_curves import plot_histories, read_history, resolve  # noqa: E402
from src.gradcam import GradCAM                                      # noqa: E402
from src.models import build_model, get_gradcam_layer                # noqa: E402
from src.models.cnn import CourseBaselineCNN, TrafficSignCNN, build_cnn  # noqa: E402
from src.train import build_optimizer, build_scheduler               # noqa: E402
from src.utils import NUM_CLASSES, experiment_name, load_config      # noqa: E402

COUNT = lambda m: sum(p.numel() for p in m.parameters())               # noqa: E731
STEP_MODELS = {                                    # the "architecture" group, step by step
    "week8": dict(cnn_variant="baseline"),
    "deep": dict(cnn_bn=False, dropout=0.0, cnn_head="flatten"),
    "deep_bn": dict(dropout=0.0, cnn_head="flatten"),
    "deep_bn_do": dict(cnn_head="flatten"),
    "improved": dict(),
    "leaky": dict(cnn_activation="leaky_relu"),
}


def _cfg(**kw):
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    cfg.update(model="cnn", **kw)
    return cfg


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("name", list(STEP_MODELS))
def test_every_cnn_runs_and_has_a_gradcam_layer(name):
    cfg = _cfg(**STEP_MODELS[name])
    net = build_model(cfg)
    x = torch.randn(2, 3, 48, 48)
    assert net(x).shape == (2, NUM_CLASSES)
    layer = get_gradcam_layer(net, cfg)
    with GradCAM(net, layer) as gc:
        heat, _, prob, cam_size = gc(x[:1])
    assert cam_size == ((8, 8) if name == "week8" else (12, 12))
    assert heat.shape == (48, 48) and 0 <= prob <= 1
    assert not layer._forward_hooks and not layer._backward_hooks


def test_week8_baseline_follows_the_lecture_cnn():
    net = build_cnn(NUM_CLASSES, "baseline")
    assert isinstance(net, CourseBaselineCNN)
    convs = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
    assert [c.out_channels for c in convs] == [32, 64, 64]            # Conv 32, 64, 64
    assert all(c.padding == (0, 0) and c.kernel_size == (3, 3) for c in convs)
    assert [m.out_features for m in net.modules() if isinstance(m, nn.Linear)] == [64, NUM_CLASSES]
    assert COUNT(net) == 321_323
    kinds = {type(m) for m in net.modules()}
    assert nn.BatchNorm2d not in kinds and nn.Dropout not in kinds


def test_improved_default_is_unchanged_and_options_change_the_model():
    assert COUNT(build_cnn(NUM_CLASSES)) == 331_531                    # same as earlier runs
    keys = list(build_cnn(NUM_CLASSES).state_dict())
    assert keys[:3] == ["features.0.0.weight", "features.0.1.weight", "features.0.1.bias"]
    no_bn = build_cnn(NUM_CLASSES, bn=False)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in no_bn.modules())
    assert all(m.bias is not None for m in no_bn.modules() if isinstance(m, nn.Conv2d))
    assert COUNT(build_cnn(NUM_CLASSES, head="flatten")) == 1_478_411  # 6x6x128 -> 256
    assert any(isinstance(m, nn.LeakyReLU)
               for m in build_cnn(NUM_CLASSES, activation="leaky_relu").modules())


@pytest.mark.parametrize("kw", [dict(variant="huge"), dict(head="max"), dict(activation="tanh")])
def test_invalid_cnn_options_are_rejected(kw):
    with pytest.raises(ValueError):
        build_cnn(NUM_CLASSES, **kw)


def test_old_configs_without_new_keys_build_the_improved_cnn():
    cfg = _cfg()
    for key in ("cnn_variant", "cnn_bn", "cnn_head", "cnn_activation"):
        cfg.pop(key)
    assert isinstance(build_model(cfg), TrafficSignCNN) and COUNT(build_model(cfg)) == 331_531


@pytest.mark.parametrize("name", list(STEP_MODELS))
def test_layer_table_course_formulas_match_pytorch(name):
    net = build_model(_cfg(**STEP_MODELS[name]))
    rows = layer_table(net, 48)
    check(rows, net)                                   # raises if a formula is wrong
    assert "**Total**" in to_markdown(rows, name)


def test_layer_table_output_sizes_use_the_lecture_formula():
    rows = layer_table(build_cnn(NUM_CLASSES, "baseline"), 48)
    convs = [r for r in rows if r["layer"].startswith("Conv2d")]
    assert [r["output"] for r in convs] == ["46x46x32", "21x21x64", "8x8x64"]
    assert convs[0]["formula"] == "(48 - 3 + 2x0) / 1 + 1 = 46"


# ------------------------------------------------------------------ names / training options
def test_experiment_names():
    assert experiment_name(_cfg()) == "cnn_img48_adam_lr0.001_bs64"           # unchanged default
    assert experiment_name(_cfg(cnn_variant="baseline")).endswith("_baseline")
    deep = experiment_name(_cfg(cnn_bn=False, dropout=0.0, cnn_head="flatten"))
    assert deep.endswith("_do0.0_nobn_flatten")
    assert experiment_name(_cfg(cnn_activation="leaky_relu")).endswith("_leaky_relu")
    assert experiment_name(_cfg(lr_scheduler="none", grad_clip=0)).endswith("_nosched_noclip")
    assert experiment_name(_cfg(init_from="weights/x.pt")).endswith("_ft")
    # options of the improved CNN do not change the name of the baseline
    assert experiment_name(_cfg(cnn_variant="baseline", cnn_bn=False)).endswith("_baseline")


def test_supported_optimizers_and_scheduler_switch():
    params = [nn.Parameter(torch.zeros(1))]
    assert isinstance(build_optimizer(_cfg(optimizer="sgd"), params), torch.optim.SGD)
    assert isinstance(build_optimizer(_cfg(optimizer="rmsprop"), params), torch.optim.RMSprop)
    opt = build_optimizer(_cfg(), params)
    assert isinstance(opt, torch.optim.Adam)
    assert build_scheduler(_cfg(lr_scheduler="none"), opt) is None
    assert isinstance(build_scheduler(_cfg(), opt), torch.optim.lr_scheduler.ReduceLROnPlateau)


def test_build_optimizer_rejects_unknown_name():
    params = [nn.Parameter(torch.zeros(1))]
    with pytest.raises(ValueError, match="optimizer must be one of"):
        build_optimizer(_cfg(optimizer="adma"), params)


def test_finetuning_starts_from_the_checkpoint(tmp_path):
    from tests.test_smoke import _make_fake_gtsrb
    from src.train import train
    _make_fake_gtsrb(str(tmp_path / "GTSRB"))
    cfg = _cfg(data_dir=str(tmp_path / "GTSRB"), results_dir=str(tmp_path / "results"),
               weights_dir=str(tmp_path / "weights"), epochs=1, batch_size=32, num_workers=0,
               cnn_head="flatten", tag="src")
    ckpt = train(dict(cfg))
    # architecture settings come from the checkpoint, even if the command line says otherwise
    ft_ckpt = train(dict(cfg, init_from=ckpt, cnn_head="gap", lr=0.0001, tag="ft"))
    saved = torch.load(ft_ckpt, weights_only=False)
    assert saved["config"]["cnn_head"] == "flatten" and "_ft_" in saved["experiment"]
    record = json.loads(open(os.path.join(cfg["results_dir"], "runs",
                                          saved["experiment"] + ".json")).read())
    assert record["init_from"] == os.path.splitext(os.path.basename(ckpt))[0]


# ------------------------------------------------------------------ gradient analysis
def test_layer_gradient_norms_on_fake_batches(tmp_path):
    torch.manual_seed(0)
    batches = [(torch.randn(8, 3, 48, 48), torch.randint(0, NUM_CLASSES, (8,))) for _ in range(2)]
    results = {}
    for name in ("week8", "deep", "deep_bn"):
        net = build_model(_cfg(**STEP_MODELS[name]))
        norms = layer_gradient_norms(net, batches, torch.device("cpu"))
        assert len(norms) == len(weight_layers(net)) and all(g > 0 for _, _, g in norms)
        results[name] = norms
    assert len(results["deep"]) == 6 + 2                 # 6 conv + 2 fully connected layers
    assert os.path.exists(plot(results, str(tmp_path / "g.png")))
    with open(save_csv(results, str(tmp_path / "g.csv"))) as f:
        assert len(list(csv.DictReader(f))) == 5 + 8 + 8     # week8: 3 conv + 2 FC


# ------------------------------------------------------------------ filters / feature maps
@pytest.mark.parametrize("name,sizes", [("week8", [46, 46, 23]), ("improved", [48, 48, 24])])
def test_feature_maps_follow_conv_relu_pool(tmp_path, name, sizes):
    net = build_model(_cfg(**STEP_MODELS[name]))
    maps, logits = capture_feature_maps(net, torch.randn(1, 3, 48, 48))
    expected_pool = "after max-pooling" if name == "week8" else "after conv 2 + max-pooling"
    assert list(maps) == ["after convolution", "after ReLU", expected_pool]
    assert [m.shape[-1] for m in maps.values()] == sizes and logits.shape == (1, NUM_CLASSES)
    assert os.path.exists(plot_filters(first_stage_layers(net)[0], str(tmp_path / "f.png")))
    assert os.path.exists(plot_feature_maps(torch.rand(48, 48, 3), maps, "t",
                                            str(tmp_path / "m.png")))


class FailingCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        self.features(x)
        raise RuntimeError("test forward failure")


@pytest.mark.parametrize("analysis_tool", [layer_table, capture_feature_maps])
def test_analysis_hooks_are_removed_after_forward_error(analysis_tool):
    model = FailingCNN()
    x = torch.randn(1, 3, 8, 8)

    with pytest.raises(RuntimeError, match="test forward failure"):
        if analysis_tool is layer_table:
            analysis_tool(model, img_size=8)
        else:
            analysis_tool(model, x)

    assert all(not module._forward_hooks for module in model.modules())


# ------------------------------------------------------------------ experiment runner
def test_plan_is_consistent():
    for group, tags in cnn_experiments.GROUPS.items():
        assert set(tags) <= set(cnn_experiments.RUNS), group
        assert group in cnn_experiments.REFERENCE_LABELS
    plan = cnn_experiments.planned_runs(list(cnn_experiments.GROUPS), [None])
    tags = [t for t, _ in plan]
    assert len(tags) == len(set(tags)) == len(cnn_experiments.RUNS)
    assert "B_ls0.1" not in cnn_experiments.RUNS                     # not a course topic
    assert all(len(v) == 3 and v[2] for v in cnn_experiments.RUNS.values())  # course topic given


def test_command_changes_one_setting_and_passes_tag_and_seed():
    joined = " ".join(cnn_experiments.command("B_sgd_nomom", 1, ["--deterministic", "false"]))
    assert "--optimizer sgd --lr 0.01 --momentum 0" in joined and "--tag B_sgd_nomom" in joined
    assert "--seed 1" in joined and joined.endswith("--deterministic false")


def _fake_run(results, tag, acc, seed=42, minute="00", init_from="", params=331531):
    name = f"cnn_img48_adam_lr0.001_bs64_{tag}_1209-10{minute}"
    os.makedirs(results / "runs", exist_ok=True)
    record = dict(experiment=name, started=f"2026-12-09 10:{minute}", model="cnn", seed=seed,
                  params=params, best_val_acc=acc, best_epoch=3, epochs_run=3,
                  train_minutes=1.0, init_from=init_from)
    (results / "runs" / f"{name}.json").write_text(json.dumps(record))
    with open(results / f"{name}_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "grad_norm", "lr"])
        for e in range(1, 4):
            w.writerow([e, 1.0 / e, 0.5 + e / 10, 1.2 / e, 0.4 + e / 10, 1.0, 0.001])
    return name


def test_find_runs_matches_tag_exactly(tmp_path):
    _fake_run(tmp_path, "B_noclip", 0.95, minute="01")
    _fake_run(tmp_path, "B_nosched_noclip", 0.90, minute="02")      # must not match "B_noclip"
    runs = cnn_experiments.find_runs("B_noclip", str(tmp_path))
    assert len(runs) == 1 and runs[0]["best_val_acc"] == 0.95
    assert cnn_experiments.tag_of(runs[0]) == "B_noclip"


def test_best_run_ignores_old_and_finetune_runs(tmp_path):
    _fake_run(tmp_path, "B_improved", 0.98, minute="01")
    _fake_run(tmp_path, "B_ls0.1", 0.999, minute="02")              # old, not in the plan
    _fake_run(tmp_path, "B_finetune", 0.995, minute="03")
    assert cnn_experiments.best_run(str(tmp_path))["best_val_acc"] == 0.98
    cmd = " ".join(cnn_experiments.finetune_command(cnn_experiments.best_run(str(tmp_path)), []))
    assert "--init_from" in cmd and "--lr 0.0001" in cmd and "--tag B_finetune" in cmd


def test_report_tables_figures_efficiency_and_finetune(tmp_path):
    results, figs = tmp_path / "results", tmp_path / "figs"
    _fake_run(results, "B_week8", 0.95, minute="01", params=321323)
    best = _fake_run(results, "B_improved", 0.98, minute="02")
    _fake_run(results, "B_improved", 0.97, seed=1, minute="03")
    _fake_run(results, "B_finetune", 0.99, minute="04", init_from=best)
    rows = cnn_experiments.report(["architecture"], str(results), str(figs))
    tags = [r["tag"] for r in rows]
    assert tags == ["B_week8", "B_improved", "B_improved", "B_finetune"]
    assert rows[1]["experiment"] == best                         # seed 42 run, not seed 1
    assert rows[1]["efficiency"] == round(98 / 0.331531, 2)      # Week 7: accuracy % / params (M)
    assert (figs / "cnn_architecture.png").exists() and (figs / "cnn_finetune.png").exists()
    with open(results / "cnn_tuning_summary.csv") as f:
        assert len(list(csv.DictReader(f))) == 4


# ------------------------------------------------------------------ curve comparison
def test_compare_curves_resolves_patterns_and_plots(tmp_path):
    a = _fake_run(tmp_path, "B_bs32", 0.9, minute="01")
    b = _fake_run(tmp_path, "B_bs128", 0.9, minute="02")
    assert resolve(["*_B_bs32_*"], str(tmp_path)) == [a]
    with pytest.raises(FileNotFoundError):
        resolve(["nothing_*"], str(tmp_path))
    curves = [(n, read_history(str(tmp_path / f"{n}_history.csv"))) for n in (a, b)]
    assert len(curves[0][1]) == 3 and curves[0][1][0]["val_loss"] == 1.2
    assert os.path.exists(plot_histories(curves, str(tmp_path / "cmp.png"), "test"))
