"""Success rate vs. query budget for every attacked model, from saved per-image results.

Usage: python scripts/plot_success_vs_queries.py   (after run_experiments.py)
Writes results/figures/success_vs_queries.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from advml.config import GA_GENS, GA_POP, RESULTS_DIR  # noqa: E402

TARGETS = [("baseline", "Baseline CNN"), ("wide_cnn", "WideCNN"), ("mlp", "MLP"),
           ("ensemble_soft", "Ensemble (soft vote)")]


def success_curve(rows, attack, budgets):
    rows = [r for r in rows if r["clean_correct"]]
    q = np.array([r[f"{attack}_queries"] if r[f"{attack}_success"] else np.inf for r in rows])
    return np.array([(q <= b).mean() for b in budgets])


def main(results_dir: Path = RESULTS_DIR):
    metrics = json.loads((results_dir / "metrics.json").read_text())
    budgets = np.unique(np.logspace(0, np.log10(GA_POP * GA_GENS), 200).astype(int))
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, (key, name) in zip(axes, TARGETS):
        rows = json.loads((results_dir / f"per_image_{key}.json").read_text())
        ax.plot(budgets, success_curve(rows, "ga", budgets), label="GA", color="C2")
        ax.plot(budgets, success_curve(rows, "random", budgets), label="Random noise", color="C1")
        ax.scatter([1], [metrics[key]["gp"]["asr"]], marker="*", s=140, color="C3", zorder=3,
                   label="GP program (1 query)")
        ax.scatter([1], [metrics[key]["random_1try"]["asr_mean"]], marker="o", s=40, color="C1",
                   zorder=3, label="Random, 1 try")
        ax.set_xscale("log")
        ax.set_title(name)
        ax.set_xlabel("queries per image (log scale)")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("attack success rate")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out = results_dir / "figures" / "success_vs_queries.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
