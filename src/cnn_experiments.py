"""
CNN experiments for the report (Role B): Baseline vs Improved CNN + hyper-parameter tuning.

Every experiment changes ONE setting relative to the reference run `B_improved`
(improved CNN, Adam, lr 0.001, batch 64, dropout 0.3, weight decay 1e-4, config.yaml defaults),
so each difference in the results can be attributed to that setting.

Usage:
    python -m src.cnn_experiments --list                  # show the plan, nothing is run
    python -m src.cnn_experiments --run --dry_run         # print the commands only
    python -m src.cnn_experiments --run                   # run all missing experiments
    python -m src.cnn_experiments --run --groups learning_rate,dropout
    python -m src.cnn_experiments --run --include_optional          # + data ablations
    python -m src.cnn_experiments --run --seeds 1,2 --groups architecture   # repeat with seeds
    python -m src.cnn_experiments --report                # tables + comparison figures

Extra flags are passed to every training run, e.g. `--deterministic false` for speed.
Runs that already exist in results/runs/ are skipped (use --force to run them again).

Model selection rule (decide BEFORE looking at test results): the final CNN is the run with
the highest validation accuracy. The official test set and BelgiumTSC are evaluated only once,
on that model, AFTER all tuning is finished.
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

# tag -> (command-line flags, what the run tests)
RUNS = {
    "B_baseline":   (["--cnn_variant", "baseline"],
                     "Baseline CNN: 2 conv layers + flatten + FC, no BN / Dropout / GAP"),
    "B_improved":   ([], "Improved CNN (reference): 3 BN blocks + Dropout 0.3 + GAP; Adam lr 0.001, bs 64"),
    "B_lr0.01":     (["--lr", "0.01"], "Learning rate 0.01 (10x higher)"),
    "B_lr0.0001":   (["--lr", "0.0001"], "Learning rate 0.0001 (10x lower)"),
    "B_sgd":        (["--optimizer", "sgd", "--lr", "0.01"], "SGD with momentum 0.9, lr 0.01 (instead of Adam)"),
    "B_bs32":       (["--batch_size", "32"], "Batch size 32"),
    "B_bs128":      (["--batch_size", "128"], "Batch size 128"),
    "B_do0.0":      (["--dropout", "0.0"], "No dropout"),
    "B_do0.5":      (["--dropout", "0.5"], "Dropout 0.5"),
    "B_wd0.001":    (["--weight_decay", "0.001"], "Weight decay 0.001 (10x stronger L2)"),
    "B_ls0.1":      (["--label_smoothing", "0.1"], "Label smoothing 0.1"),
    # optional data ablations (coordinate with the data role before running)
    "B_noaug":      (["--augment", "false"], "No data augmentation"),
    "B_nobal":      (["--balanced_sampling", "false"], "No class-balanced sampling"),
}

# group -> tags compared in one table / figure (the reference is included where relevant)
GROUPS = {
    "architecture":   ["B_baseline", "B_improved"],
    "learning_rate":  ["B_lr0.01", "B_improved", "B_lr0.0001"],
    "optimizer":      ["B_improved", "B_sgd"],
    "batch_size":     ["B_bs32", "B_improved", "B_bs128"],
    "dropout":        ["B_do0.0", "B_improved", "B_do0.5"],
    "regularisation": ["B_improved", "B_wd0.001", "B_ls0.1"],
    "data":           ["B_improved", "B_noaug", "B_nobal"],
}
OPTIONAL_GROUPS = {"data"}

# legend label of the reference run inside each comparison figure
REFERENCE_LABELS = {
    "architecture":   "Improved CNN",
    "learning_rate":  "lr 0.001 (reference)",
    "optimizer":      "Adam, lr 0.001 (reference)",
    "batch_size":     "batch 64 (reference)",
    "dropout":        "dropout 0.3 (reference)",
    "regularisation": "wd 1e-4, no smoothing (reference)",
    "data":           "augmentation + balanced sampling (reference)",
}

MINUTES_PER_RUN = 5          # rough estimate on an RTX 4060 laptop GPU, 15 epochs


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
    flags, _ = RUNS[tag]
    cmd = [sys.executable, "-m", "src.train", "--model", "cnn", *flags, "--tag", tag]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    return cmd + extra


def run_plan(plan: list, extra: list, force: bool, dry_run: bool, results_dir: str) -> None:
    todo = [(t, s) for t, s in plan if force or latest_run(t, results_dir, s or 42) is None]
    skipped = len(plan) - len(todo)
    print(f"{len(todo)} run(s) to do, {skipped} already done "
          f"(~{len(todo) * MINUTES_PER_RUN} min on a laptop GPU).")
    for i, (tag, seed) in enumerate(todo, 1):
        cmd = command(tag, seed, extra)
        printable = " ".join(cmd[1:])
        print(f"\n[{i}/{len(todo)}] {tag}{'' if seed is None else f' seed={seed}'}: python {printable}")
        if dry_run:
            continue
        start = time.time()
        result = subprocess.run(cmd)
        if result.returncode != 0:
            sys.exit(f"Run {tag} failed (exit code {result.returncode}). Fix it, then rerun this "
                     f"command - finished runs are skipped.")
        print(f"[{i}/{len(todo)}] {tag} done in {(time.time() - start) / 60:.1f} min")


# ------------------------------------------------------------------ report
SUMMARY_FIELDS = ["group", "tag", "setting", "experiment", "params", "best_val_acc", "best_epoch",
                  "epochs_run", "min_val_loss", "final_train_loss", "final_val_loss",
                  "train_minutes", "seed"]


def _summary_row(group: str, tag: str, record: dict, results_dir: str) -> dict:
    history = read_history(os.path.join(results_dir, f"{record['experiment']}_history.csv"))
    val_loss = [h["val_loss"] for h in history]
    return dict(group=group, tag=tag, setting=RUNS[tag][1], experiment=record["experiment"],
                params=record.get("params"), best_val_acc=record.get("best_val_acc"),
                best_epoch=record.get("best_epoch"), epochs_run=record.get("epochs_run"),
                min_val_loss=min(val_loss) if val_loss else "",
                final_train_loss=history[-1]["train_loss"] if history else "",
                final_val_loss=val_loss[-1] if val_loss else "",
                train_minutes=record.get("train_minutes"), seed=record.get("seed"))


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
            rows.append(_summary_row(group, tag, record, results_dir))
            history = read_history(os.path.join(results_dir, f"{record['experiment']}_history.csv"))
            label = (REFERENCE_LABELS[group] if tag == REFERENCE
                     else RUNS[tag][1].split(":")[0].split(" (")[0])
            curves.append((f"{label}  (val acc {record['best_val_acc']:.4f})", history))
        if len(curves) >= 2:
            out = os.path.join(fig_dir, f"cnn_{group}.png")
            plot_histories(curves, out, f"CNN - {group.replace('_', ' ')}")
            print(f"Figure: {out}")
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
    print("| Group | Setting | Best val acc | Min val loss | Params | Epochs | Minutes |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['group']} | {r['setting']} | {r['best_val_acc']} | {r['min_val_loss']} "
              f"| {r['params']:,} | {r['best_epoch']}/{r['epochs_run']} | {r['train_minutes']} |")
    best = max({r["tag"]: r for r in rows}.values(), key=lambda r: r["best_val_acc"])
    print(f"\nHighest validation accuracy: {best['tag']} ({best['best_val_acc']}) -> "
          f"weights/{best['experiment']}.pt")
    _seed_report(results_dir)
    return rows


def _seed_report(results_dir: str) -> None:
    """Mean and spread over seeds, for tags that were repeated with --seeds."""
    for tag in RUNS:
        runs = find_runs(tag, results_dir)
        by_seed = {r.get("seed"): r for r in runs}
        if len(by_seed) < 2:
            continue
        accs = [r["best_val_acc"] for r in by_seed.values()]
        mean = sum(accs) / len(accs)
        spread = max(accs) - min(accs)
        print(f"{tag}: {len(accs)} seeds, val acc mean {mean:.4f}, range {spread:.4f} "
              f"(seeds {sorted(by_seed)})")


# ------------------------------------------------------------------ CLI
def main():
    parser = argparse.ArgumentParser(description="CNN baseline/improved + tuning experiments")
    parser.add_argument("--list", action="store_true", help="show the experiment plan")
    parser.add_argument("--run", action="store_true", help="run missing experiments")
    parser.add_argument("--report", action="store_true", help="summary table + figures")
    parser.add_argument("--groups", help=f"comma-separated subset of {list(GROUPS)}")
    parser.add_argument("--include_optional", action="store_true", help="also run the data group")
    parser.add_argument("--seeds", help="extra seeds to repeat the selected runs, e.g. 1,2")
    parser.add_argument("--force", action="store_true", help="run again even if done")
    parser.add_argument("--dry_run", action="store_true", help="print commands, do not run")
    parser.add_argument("--results_dir", default="results")
    args, extra = parser.parse_known_args()

    groups = selected_groups(args)
    seeds = [None] + ([int(s) for s in args.seeds.split(",")] if args.seeds else [])
    if args.seeds:            # with --seeds, only the extra seeds are run
        seeds = seeds[1:]

    if args.list or not (args.run or args.report):
        for group in groups:
            print(f"{group}:")
            for tag in GROUPS[group]:
                done = "done" if latest_run(tag, args.results_dir, 42) else "todo"
                print(f"   [{done}] {tag:12s} {RUNS[tag][1]}")
        print(f"\nReference run: {REFERENCE}. Optional groups: {sorted(OPTIONAL_GROUPS)} "
              f"(use --include_optional).")
    if args.run:
        run_plan(planned_runs(groups, seeds), extra, args.force, args.dry_run, args.results_dir)
    if args.report:
        report(groups, args.results_dir)


if __name__ == "__main__":
    main()
