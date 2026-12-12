import torch

from advml.metrics import accuracy, attack_success_rate, l2, linf
from advml.seed import set_seed


def test_linf_l2_known_values():
    x = torch.zeros(1, 1, 28, 28)
    x_adv = x.clone()
    x_adv[0, 0, 3, 4] = 0.1
    assert torch.allclose(linf(x, x_adv), torch.tensor([0.1]))
    assert torch.allclose(l2(x, x_adv), torch.tensor([0.1]))


def test_accuracy():
    probs = torch.eye(10)[[0, 1, 2]]
    y = torch.tensor([0, 1, 0])
    assert abs(accuracy(probs, y) - 2 / 3) < 1e-6


def test_asr_excludes_initially_misclassified():
    y = torch.tensor([0, 0, 0, 0])
    clean = torch.tensor([0, 0, 0, 1])
    adv = torch.tensor([1, 0, 2, 1])
    asr, denom = attack_success_rate(clean, adv, y)
    assert denom == 3
    assert abs(asr - 2 / 3) < 1e-9


def test_set_seed_reproducible():
    set_seed(42)
    a = torch.rand(3)
    set_seed(42)
    b = torch.rand(3)
    assert torch.equal(a, b)
