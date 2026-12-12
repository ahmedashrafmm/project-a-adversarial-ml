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
