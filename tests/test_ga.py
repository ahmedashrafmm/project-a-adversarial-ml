import torch

from advml.attacks.ga import AttackResult, ga_attack
from advml.metrics import linf
from advml.oracle import QueryCounter


def _linear_oracle(seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(10, 784, generator=g)
    return lambda x: torch.softmax(x.reshape(x.shape[0], -1) @ W.T * 0.5, dim=1)


def _setup(seed=0):
    oracle = _linear_oracle(seed)
    x = torch.rand(1, 28, 28, generator=torch.Generator().manual_seed(seed + 1))
    y = int(oracle(x.unsqueeze(0)).argmax())
    return oracle, x, y


def test_ga_respects_eps_and_range():
    oracle, x, y = _setup()
    res = ga_attack(x, y, QueryCounter(oracle), eps=0.1, pop=20, gens=10, seed=1)
    assert isinstance(res, AttackResult)
    assert res.x_adv.shape == (1, 28, 28)
    assert linf(x.unsqueeze(0), res.x_adv.unsqueeze(0)).item() <= 0.1 + 1e-6
    assert res.x_adv.min() >= 0 and res.x_adv.max() <= 1


def test_ga_fools_linear_model():
    oracle, x, y = _setup()
    res = ga_attack(x, y, QueryCounter(oracle), eps=0.3, pop=30, gens=50, seed=1)
    assert res.success is True
    assert int(oracle(res.x_adv.unsqueeze(0)).argmax()) != y


def test_ga_query_budget():
    oracle, x, y = _setup()
    qc = QueryCounter(oracle)
    res = ga_attack(x, y, qc, eps=0.01, pop=10, gens=5, seed=1)
    assert res.queries <= 10 * 5
    assert res.queries == qc.queries


def test_ga_early_stop_at_generation_zero():
    x = torch.rand(1, 28, 28)
    y = 3
    always_wrong = lambda imgs: torch.eye(10)[[y + 1] * imgs.shape[0]]  # noqa: E731
    res = ga_attack(x, y, QueryCounter(always_wrong), eps=0.1, pop=12, gens=50, seed=1)
    assert res.success is True
    assert res.queries == 12
    assert len(res.history) == 1


def test_ga_deterministic():
    oracle, x, y = _setup()
    a = ga_attack(x, y, QueryCounter(oracle), eps=0.1, pop=10, gens=5, seed=3)
    b = ga_attack(x, y, QueryCounter(oracle), eps=0.1, pop=10, gens=5, seed=3)
    assert torch.equal(a.x_adv, b.x_adv)


def test_norms_measured_after_clip():
    x = torch.ones(1, 28, 28)
    y = 0
    never_fooled = lambda imgs: torch.eye(10)[[y] * imgs.shape[0]]  # noqa: E731
    res = ga_attack(x, y, QueryCounter(never_fooled), eps=0.1, pop=10, gens=3, seed=1)
    assert res.success is False
    # positive perturbations are clipped away at pixel value 1
    assert (res.x_adv <= x).all()
    assert linf(x.unsqueeze(0), res.x_adv.unsqueeze(0)).item() <= 0.1 + 1e-6
