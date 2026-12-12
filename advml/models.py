"""Classifiers: the baseline (SmallCNN) and two extra ensemble members."""
from typing import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from advml.seed import set_seed


class SmallCNN(nn.Module):
    """Baseline: conv32-pool-conv64-pool-fc128-fc10."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


class WideCNN(nn.Module):
    """conv64-conv64-pool-conv128-pool-fc256-dropout0.3-fc10."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 7 * 7, 256), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(256, 10))

    def forward(self, x):
        return self.head(self.features(x))


class MLP(nn.Module):
    """784-256-128-10 fully connected network."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


def train_model(model: nn.Module, train_ds: Dataset, epochs: int, seed: int) -> nn.Module:
    """Adam, lr 1e-3, batch 128, cross-entropy."""
    set_seed(seed)
    loader = DataLoader(train_ds, batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        print(f"  epoch {epoch + 1}/{epochs} loss {total / len(train_ds):.4f}", flush=True)
    model.eval()
    return model


def to_oracle(model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    """Freeze a model and expose it as x -> softmax probabilities (the only access attacks get)."""
    model.eval()

    def oracle(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(model(x), dim=1)

    return oracle
