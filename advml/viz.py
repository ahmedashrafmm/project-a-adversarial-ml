"""Figures for the report."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


def plot_examples(x: torch.Tensor, x_adv: torch.Tensor, path: Path, clean_pred=None,
                  adv_pred=None, title: str = "", n: int = 6) -> None:
    """3 rows: original / adversarial / |difference| x5."""
    n = min(n, len(x))
    fig, axes = plt.subplots(3, n, figsize=(1.8 * n, 6), squeeze=False)
    for i in range(n):
        diff = (x_adv[i, 0] - x[i, 0]).abs() * 5
        for row, (img, label) in enumerate([
            (x[i, 0], CLASSES[int(clean_pred[i])] if clean_pred is not None else "original"),
            (x_adv[i, 0], CLASSES[int(adv_pred[i])] if adv_pred is not None else "adversarial"),
            (diff.clamp(0, 1), "|diff| x5"),
        ]):
            ax = axes[row, i]
            ax.imshow(img.numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_title(label, fontsize=8)
            ax.axis("off")
    axes[0, 0].set_ylabel("original")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_curve(histories, path: Path, title: str, ylabel: str = "best fitness") -> None:
    """One curve, or the mean of several (shorter runs padded with their last value)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    if histories and isinstance(histories[0], (list, tuple)):
        length = max(len(h) for h in histories)
        padded = np.array([list(h) + [h[-1]] * (length - len(h)) for h in histories])
        ax.plot(padded.mean(axis=0), label=f"mean of {len(histories)} runs")
        ax.fill_between(range(length), padded.min(axis=0), padded.max(axis=0), alpha=0.2, label="min-max")
        ax.legend()
    else:
        ax.plot(histories)
    ax.set_xlabel("generation")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


TARGETS = ["baseline", "wide_cnn", "mlp", "ensemble_soft"]
TARGET_NAMES = ["Baseline CNN", "WideCNN", "MLP", "Ensemble\n(soft vote)"]
ATTACKS = ["random", "ga", "gp"]


def summary_values(metrics: dict) -> dict:
    """Clean accuracy on the FULL test set (the eval set was picked from images the baseline
    gets right, so its clean accuracy is biased) and adversarial accuracy on the eval set."""
    return {
        "clean": [metrics["clean_accuracy"][t] for t in TARGETS],
        **{a: [metrics[t][a]["adv_accuracy"] for t in TARGETS] for a in ATTACKS},
    }


def plot_summary_bars(metrics: dict, path: Path) -> None:
    """Clean vs adversarial accuracy, per target and attack."""
    targets = TARGETS
    values = summary_values(metrics)
    labels = {"clean": "clean (full test set)", "random": "after random noise (baseline attack)",
              "ga": "after GA attack", "gp": "after GP attack"}
    groups = ["clean", *ATTACKS]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.2
    for j, g in enumerate(groups):
        offset = (j - (len(groups) - 1) / 2) * width
        bars = ax.bar(np.arange(len(targets)) + offset, values[g], width, label=labels[g])
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(range(len(targets)), TARGET_NAMES)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8, ncols=2, loc="upper center")
    ax.set_title("Robustness: clean vs adversarial accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
