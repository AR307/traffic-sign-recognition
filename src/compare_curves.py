"""
Overlay the training curves of several runs in one figure (for the report).

Each run is drawn in one colour: validation = solid line, training = dashed line.
Left: cross-entropy loss per epoch.  Right: accuracy per epoch.

Usage:
    python -m src.compare_curves EXP1 EXP2 ... [--labels "lr 0.01,lr 0.001"] \
           [--out report/figures/my_comparison.png] [--title "Learning rate"]
EXP can be a full experiment name or a pattern with *, matched against
results/<experiment>_history.csv, e.g.  "cnn_*_B_lr0.01_*".
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def read_history(path: str) -> list:
    """Rows of a *_history.csv file as dicts of numbers ([] if the file is missing)."""
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: float(v) if k != "epoch" else int(v) for k, v in row.items() if v != ""}
                for row in csv.DictReader(f)]


def plot_histories(curves: list, out_path: str, title: str = "", log_loss: bool = False) -> str:
    """curves: list of (label, history rows). Saves and returns out_path.
    log_loss=True draws the loss on a log scale, so small late changes stay visible."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (label, history) in enumerate(curves):
        if not history:
            continue
        c = colours[i % len(colours)]
        epochs = [h["epoch"] for h in history]
        ax_loss.plot(epochs, [h["val_loss"] for h in history], color=c, label=label)
        ax_loss.plot(epochs, [h["train_loss"] for h in history], color=c, linestyle="--", alpha=0.7)
        ax_acc.plot(epochs, [h["val_acc"] for h in history], color=c, label=label)
        ax_acc.plot(epochs, [h["train_acc"] for h in history], color=c, linestyle="--", alpha=0.7)
    ax_loss.set(title="Loss (solid = validation, dashed = training)", xlabel="epoch",
                ylabel="cross-entropy loss")
    ax_acc.set(title="Accuracy (solid = validation, dashed = training)", xlabel="epoch",
               ylabel="accuracy")
    if log_loss:
        ax_loss.set_yscale("log")
        ax_loss.set_ylabel("cross-entropy loss (log scale)")
    for ax in (ax_loss, ax_acc):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    ax_acc.legend(fontsize=8, loc="lower right")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def resolve(patterns: list, results_dir: str = "results") -> list:
    """Experiment names for names / glob patterns (newest match last)."""
    names = []
    for p in patterns:
        matches = sorted(glob.glob(os.path.join(results_dir, f"{p}_history.csv")),
                         key=os.path.getmtime)
        if not matches:
            raise FileNotFoundError(f"No results/<name>_history.csv matches {p!r}")
        names += [os.path.basename(m)[:-len("_history.csv")] for m in matches]
    return names


def main():
    parser = argparse.ArgumentParser(description="Overlay loss / accuracy curves of several runs")
    parser.add_argument("experiments", nargs="+", help="experiment names or patterns with *")
    parser.add_argument("--labels", help="comma-separated legend labels (same order)")
    parser.add_argument("--out", default="report/figures/curve_comparison.png")
    parser.add_argument("--title", default="")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    names = resolve(args.experiments, args.results_dir)
    labels = args.labels.split(",") if args.labels else names
    if len(labels) != len(names):
        parser.error(f"{len(names)} runs matched but {len(labels)} labels were given: {names}")
    curves = [(label, read_history(os.path.join(args.results_dir, f"{n}_history.csv")))
              for label, n in zip(labels, names)]
    print("Saved", plot_histories(curves, args.out, args.title))


if __name__ == "__main__":
    main()
