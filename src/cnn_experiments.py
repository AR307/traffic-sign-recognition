"""
CNN experiments for the report (Role B): Baseline -> Improved CNN, hyper-parameter tuning,
training-strategy ablation and a final fine-tuning step. Only AIT202 course topics are used.

Every tuning run changes ONE setting relative to the reference run `B_improved`
(improved CNN, Adam, lr 0.001, batch 64, dropout 0.3, L2 1e-4, lr decay + gradient clipping on),
so each difference in the results can be attributed to that setting. The "architecture" group
adds one design element at a time, from the Week 8 lecture CNN to the improved CNN.

Usage:
    python -m src.cnn_experiments --list                  # show the plan, nothing is run
    python -m src.cnn_experiments --run --dry_run         # print the commands only
    python -m src.cnn_experiments --run                   # run all missing experiments
    python -m src.cnn_experiments --run --groups architecture,optimizer
    python -m src.cnn_experiments --run --seeds 1,2 --groups training_strategy   # repeat with seeds
    python -m src.cnn_experiments --report                # tables + comparison figures
    python -m src.cnn_experiments --finetune              # fine-tune the best run (lr 0.0001)
    python -m src.cnn_experiments --report                # again, to include the fine-tuning

Extra flags are passed to every training run, e.g. `--deterministic false` for speed.
Runs that already exist in results/runs/ are skipped (use --force to run them again).

Model selection rule (decided BEFORE looking at test results): the final CNN is the run with the
highest validation accuracy (the fine-tuned model if fine-tuning improves it). The official test
set and BelgiumTSC are evaluated only once, on that model, AFTER all tuning is finished.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

from src.compare_curves import plot_histories, read_history

REFERENCE = "B_improved"
FINETUNE_TAG = "B_finetune"
FINETUNE_FLAGS = ["--lr", "0.0001", "--epochs", "5"]

# tag -> (command-line flags, what the run tests, course topic it is based on)
RUNS = {
    # step-by-step improvement, Week 8 lecture CNN -> improved CNN
    "B_week8":      (["--cnn_variant", "baseline"],
                     "Week 8 lecture CNN (3 conv, no padding, Flatten + Dense 64)",
                     "Week 8 lecture: simple CNN on CIFAR-10"),
    "B_deep":       (["--cnn_bn", "false", "--dropout", "0.0", "--cnn_head", "flatten"],
                     "Deeper VGG-style: 3 blocks of two 3x3 conv, padding 1, Flatten",
                     "Week 7: stacked 3x3 filters, padding, VGG-16"),
    "B_deep_bn":    (["--dropout", "0.0", "--cnn_head", "flatten"],
                     "+ Batch Normalization",
                     "Week 7: Batch Normalization (ResNet blocks, parameter table)"),
    "B_deep_bn_do": (["--cnn_head", "flatten"],
                     "+ Dropout 0.3",
                     "Week 4: Regularization - Dropout"),
    "B_improved":   ([],
                     "+ Global average pooling = Improved CNN (reference)",
                     "Week 7: architecture comparison (Global Average Pooling)"),
    # hyper-parameter tuning
    "B_lr0.01":     (["--lr", "0.01"], "Learning rate 0.01 (10x higher)",
                     "Lab 5: setting the learning rate"),
    "B_lr0.0001":   (["--lr", "0.0001"], "Learning rate 0.0001 (10x lower)",
                     "Lab 5: setting the learning rate"),
    "B_sgd_nomom":  (["--optimizer", "sgd", "--lr", "0.01", "--momentum", "0"],
                     "SGD without momentum, lr 0.01", "Lecture 5: gradient descent"),
    "B_sgd":        (["--optimizer", "sgd", "--lr", "0.01"], "SGD with momentum 0.9, lr 0.01",
                     "Lab 5: momentum term"),
    "B_rmsprop":    (["--optimizer", "rmsprop", "--lr", "0.001"], "RMSProp, lr 0.001",
                     "Lab 5: adaptive learning rates (RMSProp)"),
    "B_bs32":       (["--batch_size", "32"], "Batch size 32", "Week 6: DataLoader mini-batches"),
    "B_bs128":      (["--batch_size", "128"], "Batch size 128", "Week 6: DataLoader mini-batches"),
    "B_do0.0":      (["--dropout", "0.0"], "No dropout", "Week 4: Regularization - Dropout"),
    "B_do0.5":      (["--dropout", "0.5"], "Dropout 0.5", "Week 4: Regularization - Dropout"),
    "B_wd0.001":    (["--weight_decay", "0.001"], "L2 regularization 0.001 (10x stronger)",
                     "Week 4: Regularization - L2"),
    "B_leaky":      (["--cnn_activation", "leaky_relu"], "Leaky ReLU instead of ReLU",
                     "Week 6: activation functions"),
    # training strategy ablation (our training improvements switched off)
    "B_nosched":    (["--lr_scheduler", "none"], "No learning-rate decay (fixed lr 0.001)",
                     "Lab 5: setting the learning rate; Week 4: patience"),
    "B_noclip":     (["--grad_clip", "0"], "No gradient clipping",
                     "Week 8 lab: exploding gradients"),
    "B_nosched_noclip": (["--lr_scheduler", "none", "--grad_clip", "0"],
                         "No lr decay and no gradient clipping", "Lab 5; Week 8 lab"),
    # optional data ablations (coordinate with the data role before running)
    "B_noaug":      (["--augment", "false"], "No data augmentation",
                     "Week 7: architecture comparison (Data Augmentation)"),
    "B_nobal":      (["--balanced_sampling", "false"], "No class-balanced sampling",
                     "Week 4: precision / recall for unbalanced data"),
}

# group -> tags compared in one table / figure (the reference is included where relevant)
GROUPS = {
    "architecture":      ["B_week8", "B_deep", "B_deep_bn", "B_deep_bn_do", "B_improved"],
    "learning_rate":     ["B_lr0.01", "B_improved", "B_lr0.0001"],
    "optimizer":         ["B_sgd_nomom", "B_sgd", "B_rmsprop", "B_improved"],
    "batch_size":        ["B_bs32", "B_improved", "B_bs128"],
    "dropout":           ["B_do0.0", "B_improved", "B_do0.5"],
    "l2_regularization": ["B_improved", "B_wd0.001"],
    "activation":        ["B_improved", "B_leaky"],
    "training_strategy": ["B_improved", "B_nosched", "B_noclip", "B_nosched_noclip"],
    "data":              ["B_improved", "B_noaug", "B_nobal"],
}
OPTIONAL_GROUPS = {"data"}

# legend label of the reference run inside each comparison figure
REFERENCE_LABELS = {
    "architecture":      "+ GAP = Improved CNN",
    "learning_rate":     "lr 0.001 (reference)",
    "optimizer":         "Adam, lr 0.001 (reference)",
    "batch_size":        "batch 64 (reference)",
    "dropout":           "dropout 0.3 (reference)",
    "l2_regularization": "L2 1e-4 (reference)",
    "activation":        "ReLU (reference)",
    "training_strategy": "lr decay + clipping (reference)",
    "data":              "augmentation + balanced sampling (reference)",
}

MINUTES_PER_RUN = 6          # rough estimate on an RTX 4060 laptop GPU, 15 epochs


# ------------------------------------------------------------------ finding finished runs
def _tag_pattern(tag: str):
    # experiment names end with _<tag>_<mmdd-hhmm> (+ _runN if the name was taken)
    return re.compile(rf"_{re.escape(tag)}_\d{{4}}-\d{{4}}(_run\d+)?$")


def find_runs(tag: str, results_dir: str = "results") -> list:
    """All finished CNN run records with this tag, oldest first."""
    pattern, found = _tag_pattern(tag), []
    for path in glob.glob(os.path.join(results_dir, "runs", "*.json")):
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
        if record.get("model") == "cnn" and pattern.search(record.get("experiment", "")):
            found.append(record)
    return sorted(found, key=lambda r: r.get("started", ""))


def latest_run(tag: str, results_dir: str = "results", seed: int = None):
    runs = [r for r in find_runs(tag, results_dir) if seed is None or r.get("seed") == seed]
    return runs[-1] if runs else None


def tag_of(record: dict) -> str:
    """Tag of a run record (longest matching tag, e.g. B_nosched_noclip before B_noclip)."""
    for tag in sorted(list(RUNS) + [FINETUNE_TAG], key=len, reverse=True):
        if _tag_pattern(tag).search(record.get("experiment", "")):
            return tag
    return ""


def best_run(results_dir: str = "results"):
    """Run with the highest validation accuracy among the planned experiments (seed 42),
    without the fine-tuning run. This is the model selection rule."""
    records = [latest_run(tag, results_dir, 42) for tag in RUNS]
    records = [r for r in records if r is not None]
    return max(records, key=lambda r: r["best_val_acc"]) if records else None


# ------------------------------------------------------------------ planning / running
def selected_groups(args) -> list:
    groups = args.groups.split(",") if args.groups else [
        g for g in GROUPS if args.include_optional or g not in OPTIONAL_GROUPS]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        sys.exit(f"Unknown group(s): {unknown}. Choose from {list(GROUPS)}")
    return groups


def planned_runs(groups: list, seeds: list) -> list:
    """(tag, seed) pairs in run order, without duplicates (the reference is shared)."""
    plan = []
    for seed in seeds:
        for group in groups:
            for tag in GROUPS[group]:
                if (tag, seed) not in plan:
                    plan.append((tag, seed))
    return plan


def command(tag: str, seed: int, extra: list) -> list:
    flags = RUNS[tag][0]
    cmd = [sys.executable, "-m", "src.train", "--model", "cnn", *flags, "--tag", tag]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    return cmd + extra


def _run(cmd: list, label: str) -> None:
    start = time.time()
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"Run {label} failed. Fix it, then rerun this command - finished runs are skipped.")
    print(f"{label} done in {(time.time() - start) / 60:.1f} min")


def run_plan(plan: list, extra: list, force: bool, dry_run: bool, results_dir: str) -> None:
    todo = [(t, s) for t, s in plan if force or latest_run(t, results_dir, s or 42) is None]
    print(f"{len(todo)} run(s) to do, {len(plan) - len(todo)} already done "
          f"(~{len(todo) * MINUTES_PER_RUN} min on a laptop GPU).")
    for i, (tag, seed) in enumerate(todo, 1):
        cmd = command(tag, seed, extra)
        print(f"\n[{i}/{len(todo)}] {tag}{'' if seed is None else f' seed={seed}'}: "
              f"python {' '.join(cmd[1:])}")
        if not dry_run:
            _run(cmd, f"[{i}/{len(todo)}] {tag}")


def finetune_command(source: dict, extra: list, weights_dir: str = "weights") -> list:
    """Second training stage (task 1, "fine tune and reduce loss"; Lab 5 learning rate):
    continue from the best checkpoint with a 10x smaller learning rate for a few epochs."""
    ckpt = os.path.join(weights_dir, f"{source['experiment']}.pt")
    return [sys.executable, "-m", "src.train", "--init_from", ckpt, *FINETUNE_FLAGS,
            "--tag", FINETUNE_TAG] + extra


def finetune(extra: list, force: bool, dry_run: bool, results_dir: str) -> None:
    source = best_run(results_dir)
    if source is None:
        sys.exit("No finished runs yet - run the experiments first.")
    done = [r for r in find_runs(FINETUNE_TAG, results_dir)
            if r.get("init_from") == source["experiment"]]
    if done and not force:
        print(f"Fine-tuning of {source['experiment']} already done: {done[-1]['experiment']}")
        return
    cmd = finetune_command(source, extra)
    print(f"Best run (validation accuracy {source['best_val_acc']}): {source['experiment']}\n"
          f"Fine-tuning: python {' '.join(cmd[1:])}")
    if not dry_run:
        _run(cmd, FINETUNE_TAG)


# ------------------------------------------------------------------ report
SUMMARY_FIELDS = ["group", "tag", "setting", "course_topic", "experiment", "params",
                  "best_val_acc", "efficiency", "best_epoch", "epochs_run", "min_val_loss",
                  "final_train_loss", "final_val_loss", "train_minutes", "seed"]


def efficiency(accuracy: float, params: int) -> float:
    """Week 7 lab: Efficiency = Accuracy (%) / Parameters (millions)."""
    return round(accuracy * 100 / (params / 1e6), 2)


def _summary_row(group: str, tag: str, setting: str, topic: str, record: dict,
                 results_dir: str) -> dict:
    history = read_history(os.path.join(results_dir, f"{record['experiment']}_history.csv"))
    val_loss = [h["val_loss"] for h in history]
    return dict(group=group, tag=tag, setting=setting, course_topic=topic,
                experiment=record["experiment"], params=record.get("params"),
                best_val_acc=record.get("best_val_acc"),
                efficiency=efficiency(record["best_val_acc"], record["params"]),
                best_epoch=record.get("best_epoch"), epochs_run=record.get("epochs_run"),
                min_val_loss=min(val_loss) if val_loss else "",
                final_train_loss=history[-1]["train_loss"] if history else "",
                final_val_loss=val_loss[-1] if val_loss else "",
                train_minutes=record.get("train_minutes"), seed=record.get("seed"))


def _finetune_rows(results_dir: str, fig_dir: str) -> list:
    """Before/after table rows and a figure with both training stages on one time axis."""
    source = best_run(results_dir)
    if source is None:
        return []
    runs = [r for r in find_runs(FINETUNE_TAG, results_dir)
            if r.get("init_from") == source["experiment"]]
    if not runs:
        return []
    ft = runs[-1]
    before = read_history(os.path.join(results_dir, f"{source['experiment']}_history.csv"))
    after = read_history(os.path.join(results_dir, f"{ft['experiment']}_history.csv"))
    shifted = [dict(h, epoch=h["epoch"] + len(before)) for h in after]
    plot_histories([(f"stage 1: {tag_of(source)}", before),
                    (f"stage 2: fine-tuning (lr 0.0001)", shifted)],
                   os.path.join(fig_dir, "cnn_finetune.png"), "CNN - fine-tuning the best model",
                   log_loss=True)
    print(f"Figure: {os.path.join(fig_dir, 'cnn_finetune.png')}")
    return [_summary_row("finetune", tag_of(source), "Best run before fine-tuning",
                         "", source, results_dir),
            _summary_row("finetune", FINETUNE_TAG, "Fine-tuned (lr 0.0001, 5 more epochs)",
                         "Lab 5: setting the learning rate", ft, results_dir)]


def report(groups: list, results_dir: str = "results", fig_dir: str = "report/figures") -> list:
    """Write results/cnn_tuning_summary.csv and one comparison figure per group."""
    os.makedirs(fig_dir, exist_ok=True)
    rows, missing = [], []
    for group in groups:
        curves = []
        for tag in GROUPS[group]:
            record = latest_run(tag, results_dir, seed=42)
            if record is None:
                missing.append(tag)
                continue
            _, setting, topic = RUNS[tag]
            rows.append(_summary_row(group, tag, setting, topic, record, results_dir))
            history = read_history(os.path.join(results_dir, f"{record['experiment']}_history.csv"))
            label = REFERENCE_LABELS[group] if tag == REFERENCE else setting
            curves.append((f"{label}  (val acc {record['best_val_acc']:.4f})", history))
        if len(curves) >= 2:
            out = os.path.join(fig_dir, f"cnn_{group}.png")
            plot_histories(curves, out, f"CNN - {group.replace('_', ' ')}")
            print(f"Figure: {out}")
    rows += _finetune_rows(results_dir, fig_dir)
    if missing:
        print(f"Not run yet (seed 42): {sorted(set(missing))}")
    if not rows:
        return rows
    path = os.path.join(results_dir, "cnn_tuning_summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Table : {path}\n")
    print("| Group | Setting | Best val acc | Min val loss | Params | Efficiency | Epochs |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['group']} | {r['setting']} | {r['best_val_acc']} | {r['min_val_loss']} "
              f"| {r['params']:,} | {r['efficiency']} | {r['best_epoch']}/{r['epochs_run']} |")
    _selection_report(results_dir)
    _seed_report(results_dir)
    return rows


def _selection_report(results_dir: str) -> None:
    best = best_run(results_dir)
    if best is None:
        return
    final = best
    ft = [r for r in find_runs(FINETUNE_TAG, results_dir) if r.get("init_from") == best["experiment"]]
    print(f"\nHighest validation accuracy (tuning runs): {best['experiment']} ({best['best_val_acc']})")
    if ft:
        print(f"After fine-tuning: {ft[-1]['experiment']} ({ft[-1]['best_val_acc']})")
        if ft[-1]["best_val_acc"] > best["best_val_acc"]:
            final = ft[-1]
    else:
        print("Not fine-tuned yet: python -m src.cnn_experiments --finetune")
    print(f"FINAL CNN (by validation accuracy) -> weights/{final['experiment']}.pt")


def _seed_report(results_dir: str) -> None:
    """Mean and spread over seeds, for tags that were repeated with --seeds."""
    for tag in RUNS:
        by_seed = {r.get("seed"): r for r in find_runs(tag, results_dir)}
        if len(by_seed) < 2:
            continue
        accs = [r["best_val_acc"] for r in by_seed.values()]
        print(f"{tag}: {len(accs)} seeds, val acc mean {sum(accs) / len(accs):.4f}, "
              f"range {max(accs) - min(accs):.4f} (seeds {sorted(by_seed)})")


# ------------------------------------------------------------------ CLI
def main():
    parser = argparse.ArgumentParser(description="CNN experiments (Role B)")
    parser.add_argument("--list", action="store_true", help="show the experiment plan")
    parser.add_argument("--run", action="store_true", help="run missing experiments")
    parser.add_argument("--finetune", action="store_true", help="fine-tune the best run")
    parser.add_argument("--report", action="store_true", help="summary table + figures")
    parser.add_argument("--groups", help=f"comma-separated subset of {list(GROUPS)}")
    parser.add_argument("--include_optional", action="store_true", help="also run the data group")
    parser.add_argument("--seeds", help="extra seeds to repeat the selected runs, e.g. 1,2")
    parser.add_argument("--force", action="store_true", help="run again even if done")
    parser.add_argument("--dry_run", action="store_true", help="print commands, do not run")
    parser.add_argument("--results_dir", default="results")
    args, extra = parser.parse_known_args()

    groups = selected_groups(args)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [None]

    if args.list or not (args.run or args.report or args.finetune):
        for group in groups:
            print(f"{group}:")
            for tag in GROUPS[group]:
                done = "done" if latest_run(tag, args.results_dir, 42) else "todo"
                print(f"   [{done}] {tag:17s} {RUNS[tag][1]}   <- {RUNS[tag][2]}")
        print(f"\nReference run: {REFERENCE}. Optional groups: {sorted(OPTIONAL_GROUPS)} "
              f"(use --include_optional). Then: --finetune, --report.")
    if args.run:
        run_plan(planned_runs(groups, seeds), extra, args.force, args.dry_run, args.results_dir)
    if args.finetune:
        finetune(extra, args.force, args.dry_run, args.results_dir)
    if args.report:
        report(groups, args.results_dir)


if __name__ == "__main__":
    main()
