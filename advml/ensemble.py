"""Voting ensembles. Each member is an oracle: x -> probabilities [N, 10]."""
from typing import Callable

import torch

Oracle = Callable[[torch.Tensor], torch.Tensor]


def soft_vote(oracles: list[Oracle]) -> Oracle:
    """Average the members' class probabilities."""

    def ensemble(x: torch.Tensor) -> torch.Tensor:
        return torch.stack([o(x) for o in oracles]).mean(dim=0)

    return ensemble


def hard_vote(oracles: list[Oracle]) -> Oracle:
    """Majority vote on predicted labels, returned as one-hot probabilities.

    Ties go to the label predicted by the most confident member among the tied labels.
    """

    def ensemble(x: torch.Tensor) -> torch.Tensor:
        probs = torch.stack([o(x) for o in oracles])           # [M, N, 10]
        conf, labels = probs.max(dim=2)                         # [M, N]
        votes = torch.nn.functional.one_hot(labels, 10).sum(0)  # [N, 10]
        top = votes.max(dim=1, keepdim=True).values
        tied = votes == top                                     # [N, 10]
        # best confidence each member gives to its own label, only for tied labels
        member_tied = tied.gather(1, labels.T).T                # [M, N]
        score = torch.where(member_tied, conf, torch.full_like(conf, -1.0))
        winner_member = score.argmax(dim=0)                     # [N]
        winner = labels.gather(0, winner_member.unsqueeze(0)).squeeze(0)
        return torch.nn.functional.one_hot(winner, 10).float()

    return ensemble
