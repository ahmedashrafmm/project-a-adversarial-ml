import torch

from advml.attacks.random_noise import random_attack
from advml.metrics import linf
from advml.oracle import QueryCounter


def test_random_respects_eps_and_range():
    x = torch.rand(1, 28, 28)
    never = lambda imgs: torch.eye(10)[[0] * imgs.shape[0]]  # noqa: E731
    res = random_attack(x, 0, QueryCounter(never), eps=0.1, budget=100, batch=20, seed=1)
    assert res.success is False
    assert linf(x.unsqueeze(0), res.x_adv.unsqueeze(0)).item() <= 0.1 + 1e-6
    assert res.x_adv.min() >= 0 and res.x_adv.max() <= 1


def test_random_uses_whole_budget_when_failing():
    never = lambda imgs: torch.eye(10)[[0] * imgs.shape[0]]  # noqa: E731
    qc = QueryCounter(never)
    res = random_attack(torch.rand(1, 28, 28), 0, qc, eps=0.1, budget=100, batch=20, seed=1)
    assert res.queries == 100 == qc.queries


def test_random_stops_at_first_success():
    always_wrong = lambda imgs: torch.eye(10)[[1] * imgs.shape[0]]  # noqa: E731
    res = random_attack(torch.rand(1, 28, 28), 0, QueryCounter(always_wrong), eps=0.1,
                        budget=100, batch=20, seed=1)
    assert res.success is True
    assert res.queries == 20


def test_random_deterministic():
    never = lambda imgs: torch.eye(10)[[0] * imgs.shape[0]]  # noqa: E731
    x = torch.rand(1, 28, 28)
    a = random_attack(x, 0, QueryCounter(never), eps=0.1, budget=40, batch=20, seed=5)
    b = random_attack(x, 0, QueryCounter(never), eps=0.1, budget=40, batch=20, seed=5)
    assert torch.equal(a.x_adv, b.x_adv)


def test_single_try_random_stats():
    from advml.attacks.random_noise import single_try_random

    X = torch.rand(6, 1, 28, 28)
    Y = torch.zeros(6, dtype=torch.long)
    always_wrong = lambda imgs: torch.eye(10)[[1] * imgs.shape[0]]  # noqa: E731
    never = lambda imgs: torch.eye(10)[[0] * imgs.shape[0]]  # noqa: E731
    # always_wrong misclassifies the clean images too, so there is nothing to attack
    s = single_try_random(always_wrong, X, Y, eps=0.1, tries=5, seed=1)
    assert s["asr_denominator"] == 0 and s["asr_mean"] == 0.0
    s = single_try_random(never, X, Y, eps=0.1, tries=5, seed=1)
    assert s == {"asr_mean": 0.0, "asr_std": 0.0, "asr_denominator": 6, "adv_accuracy_mean": 1.0,
                 "tries": 5, "queries_per_image": 1}


def test_single_try_random_counts_flips_and_is_deterministic():
    from advml.attacks.random_noise import single_try_random

    X = torch.full((4, 1, 28, 28), 0.5)
    Y = torch.zeros(4, dtype=torch.long)

    def bright_flips(imgs):  # class 1 when the top-left pixel was pushed up, else class 0
        up = imgs[:, 0, 0, 0] > 0.5
        return torch.eye(10)[up.long()]

    a = single_try_random(bright_flips, X, Y, eps=0.1, tries=50, seed=3)
    b = single_try_random(bright_flips, X, Y, eps=0.1, tries=50, seed=3)
    assert a == b
    assert 0.3 < a["asr_mean"] < 0.7  # each pixel goes up with probability 1/2
    assert abs(a["adv_accuracy_mean"] - (1 - a["asr_mean"])) < 1e-9
