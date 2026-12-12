import torch

from advml.ensemble import hard_vote, soft_vote
from advml.oracle import QueryCounter


def _const(probs):
    p = torch.tensor(probs, dtype=torch.float32)
    return lambda x: p.unsqueeze(0).repeat(x.shape[0], 1)


def _onehotish(label, conf):
    p = [(1 - conf) / 9] * 10
    p[label] = conf
    return p


def test_query_counter_counts_images():
    qc = QueryCounter(_const(_onehotish(0, 0.9)))
    qc(torch.rand(3, 1, 28, 28))
    qc(torch.rand(5, 1, 28, 28))
    assert qc.queries == 8
    qc.reset()
    assert qc.queries == 0


def test_soft_vote_averages():
    a = _const([1.0] + [0.0] * 9)
    b = _const([0.0, 1.0] + [0.0] * 8)
    out = soft_vote([a, b])(torch.rand(2, 1, 28, 28))
    expected = torch.tensor([0.5, 0.5] + [0.0] * 8)
    assert torch.allclose(out[0], expected)
    assert out.shape == (2, 10)


def test_hard_vote_majority():
    members = [_const(_onehotish(2, 0.6)), _const(_onehotish(2, 0.7)), _const(_onehotish(7, 0.99))]
    out = hard_vote(members)(torch.rand(3, 1, 28, 28))
    assert out.argmax(dim=1).tolist() == [2, 2, 2]


def test_hard_vote_tie_breaks_by_confidence():
    members = [_const(_onehotish(1, 0.6)), _const(_onehotish(2, 0.9)), _const(_onehotish(3, 0.7))]
    out = hard_vote(members)(torch.rand(1, 1, 28, 28))
    assert out.argmax(dim=1).item() == 2
