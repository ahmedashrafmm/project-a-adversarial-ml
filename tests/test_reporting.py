"""Tests for the review fixes: statistics only over images that count, success-only norms,
GA skipping images the target already gets wrong, and example selection."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_experiments import pick_examples, run_ga, summarise  # noqa: E402


def _batch():
    x = torch.zeros(4, 1, 28, 28)
    x_adv = x.clone()
    x_adv[0, 0, 0, 0] = 0.1   # attacked, success
    x_adv[1, 0, 0, 0] = 0.05  # attacked, failed
    x_adv[2, 0, 0, 0] = 0.1   # attacked, success
    x_adv[3, 0, 0, 0] = 0.9   # initially misclassified: must not count anywhere
    y = torch.tensor([0, 0, 0, 0])
    clean_pred = torch.tensor([0, 0, 0, 5])
    adv_pred = torch.tensor([1, 0, 2, 5])
    queries = [100, 5000, 300, 50]
    return x, x_adv, y, clean_pred, adv_pred, queries


def test_summary_stats_exclude_initially_misclassified():
    s = summarise(*_batch(), seconds=1.0)
    assert s["asr_denominator"] == 3
    assert abs(s["asr"] - 2 / 3) < 1e-6
    assert s["queries_mean"] == (100 + 5000 + 300) / 3
    assert s["queries_total"] == 5400
    assert abs(s["linf_mean"] - (0.1 + 0.05 + 0.1) / 3) < 1e-6


def test_summary_success_only_norms():
    s = summarise(*_batch(), seconds=1.0)
    assert s["n_success"] == 2
    assert abs(s["linf_success_mean"] - 0.1) < 1e-6
    assert abs(s["l2_success_mean"] - 0.1) < 1e-6
    assert s["queries_success_mean"] == 200


def test_summary_no_success_gives_none():
    x, x_adv, y, clean_pred, _, queries = _batch()
    s = summarise(x, x_adv, y, clean_pred, clean_pred.clone(), queries, seconds=1.0)
    assert s["n_success"] == 0
    assert s["linf_success_mean"] is None


def test_run_ga_skips_initially_misclassified():
    always_one = lambda imgs: torch.eye(10)[[1] * imgs.shape[0]]  # noqa: E731
    X = torch.rand(3, 1, 28, 28)
    Y = torch.tensor([1, 4, 1])  # image 1 is already wrong
    x_adv, queries, success, histories, _ = run_ga(always_one, X, Y, eps=0.1, gens=2, pop=4)
    assert queries[1] == 0
    assert torch.equal(x_adv[1], X[1])
    assert success == [False, False, False]
    assert histories[1] == []


def test_pick_examples_prefers_successes():
    y = torch.tensor([0, 0, 0, 0, 0])
    clean_pred = torch.tensor([0, 0, 3, 0, 0])
    adv_pred = torch.tensor([0, 1, 1, 2, 0])
    assert pick_examples(clean_pred, adv_pred, y, n=3) == [1, 3, 0]


def test_summary_bars_use_full_test_clean_accuracy():
    from advml.viz import TARGETS, summary_values

    assert TARGETS == ["baseline", "wide_cnn", "mlp", "ensemble_soft"]
    clean = {"baseline": 0.907, "wide_cnn": 0.927, "mlp": 0.871, "ensemble_soft": 0.919}
    metrics = {"clean_accuracy": clean}
    for k, t in enumerate(TARGETS):
        metrics[t] = {"clean_eval_accuracy": 1.0,
                      "random": {"adv_accuracy": 0.9 + k / 100},
                      "ga": {"adv_accuracy": 0.1 + k / 100},
                      "gp": {"adv_accuracy": 0.6 + k / 100}}
    vals = summary_values(metrics)
    assert vals["clean"] == [0.907, 0.927, 0.871, 0.919]
    assert vals["random"] == pytest.approx([0.9, 0.91, 0.92, 0.93])
    assert vals["ga"] == pytest.approx([0.1, 0.11, 0.12, 0.13])
    assert vals["gp"] == pytest.approx([0.6, 0.61, 0.62, 0.63])
