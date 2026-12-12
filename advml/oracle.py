from typing import Callable

import torch


class QueryCounter:
    """Wraps an oracle and counts how many images have been passed through it."""

    def __init__(self, oracle: Callable[[torch.Tensor], torch.Tensor]):
        self.oracle = oracle
        self.queries = 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.queries += x.shape[0]
        return self.oracle(x)

    def reset(self) -> None:
        self.queries = 0
