"""Evaluation metrics. Norms are computed per image on the final (clipped) images."""
import torch


def _flat_diff(x: torch.Tensor, x_adv: torch.Tensor) -> torch.Tensor:
    return (x_adv - x).reshape(x.shape[0], -1)


def linf(x: torch.Tensor, x_adv: torch.Tensor) -> torch.Tensor:
    return _flat_diff(x, x_adv).abs().max(dim=1).values


def l2(x: torch.Tensor, x_adv: torch.Tensor) -> torch.Tensor:
    return _flat_diff(x, x_adv).norm(p=2, dim=1)


def accuracy(probs: torch.Tensor, y: torch.Tensor) -> float:
    return (probs.argmax(dim=1) == y).float().mean().item()


def attack_success_rate(clean_pred: torch.Tensor, adv_pred: torch.Tensor,
                        y: torch.Tensor) -> tuple[float, int]:
    """Fraction of initially-correct images that the attack flips.

    Returns (ASR, denominator). Images the model already gets wrong are excluded.
    """
    correct = clean_pred == y
    denom = int(correct.sum().item())
    if denom == 0:
        return 0.0, 0
    flipped = (adv_pred != y) & correct
    return flipped.sum().item() / denom, denom
