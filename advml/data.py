"""Fashion-MNIST loading and selection of the fixed evaluation / GP-evolve sets."""
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset

from advml.config import DATA_DIR


def load_fashion_mnist() -> tuple[Dataset, Dataset]:
    """Return (train, test) as TensorDatasets: images [N,1,28,28] in [0,1], labels [N]."""
    from torchvision.datasets import FashionMNIST

    out = []
    for train in (True, False):
        ds = FashionMNIST(DATA_DIR, train=train, download=True)
        x = ds.data.float().div(255.0).unsqueeze(1)
        out.append(TensorDataset(x, ds.targets.clone()))
    return out[0], out[1]


def select_indices(oracle: Callable[[torch.Tensor], torch.Tensor], test_ds: Dataset,
                   n: int, seed: int, exclude=frozenset()) -> list[int]:
    """Pick n random test indices (seeded) that `oracle` classifies correctly,
    skipping anything in `exclude`."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(test_ds))
    chosen: list[int] = []
    batch = 256
    for start in range(0, len(order), batch):
        cand = [int(i) for i in order[start:start + batch] if int(i) not in exclude]
        if not cand:
            continue
        xs = torch.stack([test_ds[i][0] for i in cand])
        ys = torch.tensor([int(test_ds[i][1]) for i in cand])
        with torch.no_grad():
            pred = oracle(xs).argmax(dim=1)
        for i, ok in zip(cand, (pred == ys).tolist()):
            if ok:
                chosen.append(i)
                if len(chosen) == n:
                    return chosen
    raise ValueError(f"only {len(chosen)} correctly classified samples available, need {n}")
