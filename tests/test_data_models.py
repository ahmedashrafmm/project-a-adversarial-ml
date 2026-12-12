import torch
from torch.utils.data import TensorDataset

from advml.data import select_indices
from advml.models import MLP, SmallCNN, WideCNN, to_oracle


def test_models_output_shape():
    x = torch.rand(4, 1, 28, 28)
    for cls in (SmallCNN, WideCNN, MLP):
        model = cls()
        assert model(x).shape == (4, 10)
        probs = to_oracle(model)(x)
        assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)


def _even_only_dataset(n=40):
    xs = torch.zeros(n, 1, 28, 28)
    for i in range(n):
        xs[i, 0, 0, 0] = i  # encode the index in a pixel
    ys = torch.zeros(n, dtype=torch.long)
    return TensorDataset(xs, ys)


def _even_only_oracle(x):
    idx = x[:, 0, 0, 0].long()
    labels = torch.where(idx % 2 == 0, 0, 1)
    return torch.eye(10)[labels]


def test_select_indices_correct_and_disjoint():
    ds = _even_only_dataset()
    exclude = {0, 2, 4}
    idx = select_indices(_even_only_oracle, ds, n=10, seed=42, exclude=exclude)
    assert len(idx) == 10
    assert all(i % 2 == 0 for i in idx)
    assert not set(idx) & exclude
    assert len(set(idx)) == 10


def test_select_indices_deterministic():
    ds = _even_only_dataset()
    a = select_indices(_even_only_oracle, ds, n=8, seed=7)
    b = select_indices(_even_only_oracle, ds, n=8, seed=7)
    assert a == b
