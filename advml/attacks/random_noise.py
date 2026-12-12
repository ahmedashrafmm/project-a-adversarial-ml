"""Baseline attack: random sign noise.

Each try adds an independent random pattern of +eps / -eps to every pixel (the largest change
allowed by the L-inf limit), clipped to [0, 1]. Tries are sent in batches; the attack stops at
the first misclassification or when the query budget is used up. It gets the same budget as the
GA (GA_POP * GA_GENS queries), so any gap between them is due to the GA's search, not to more
queries or a larger perturbation.
"""
import numpy as np
import torch

from advml import config as C
from advml.attacks.ga import AttackResult
from advml.oracle import QueryCounter


def random_attack(x: torch.Tensor, y: int, oracle: QueryCounter, eps: float,
                  budget: int = C.GA_POP * C.GA_GENS, batch: int = C.GA_POP,
                  seed: int = C.SEED) -> AttackResult:
    rng = np.random.default_rng(seed)
    start_queries = oracle.queries
    xf = x.reshape(1, -1).numpy()
    best_img, best_margin = None, np.inf
    used = 0
    while used < budget:
        n = min(batch, budget - used)
        noise = rng.choice([-eps, eps], size=(n, xf.shape[1]))
        imgs = np.clip(xf + noise, 0.0, 1.0).astype(np.float32)
        probs = oracle(torch.from_numpy(imgs).reshape(-1, 1, 28, 28)).numpy()
        used += n
        p_true = probs[:, y].copy()
        probs[:, y] = -np.inf
        margin = p_true - probs.max(axis=1)
        i = int(np.argmin(margin))
        if margin[i] < best_margin:
            best_margin, best_img = margin[i], imgs[i]
        if margin[i] < 0:
            return AttackResult(_img(best_img), True, oracle.queries - start_queries, [])
    return AttackResult(_img(best_img), False, oracle.queries - start_queries, [])


def _img(flat: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(flat).reshape(1, 28, 28)


def single_try_random(oracle, X: torch.Tensor, Y: torch.Tensor, eps: float, tries: int = 20,
                      seed: int = C.SEED) -> dict:
    """Equal-cost reference for GP: ONE random +-eps pattern per image (1 query per image).

    Repeated `tries` times with independent noise; returns the mean and spread of the attack
    success rate (over images the model gets right when clean) and of adversarial accuracy.
    """
    from advml.metrics import attack_success_rate

    rng = np.random.default_rng(seed)
    with torch.no_grad():
        clean_pred = oracle(X).argmax(1)
    asrs, accs, denom = [], [], int((clean_pred == Y).sum().item())
    for _ in range(tries):
        noise = torch.from_numpy(rng.choice([-eps, eps], size=tuple(X.shape)).astype(np.float32))
        with torch.no_grad():
            adv_pred = oracle((X + noise).clamp(0.0, 1.0)).argmax(1)
        asrs.append(attack_success_rate(clean_pred, adv_pred, Y)[0])
        accs.append((adv_pred == Y).float().mean().item())
    return {"asr_mean": float(np.mean(asrs)), "asr_std": float(np.std(asrs)), "asr_denominator": denom,
            "adv_accuracy_mean": float(np.mean(accs)), "tries": tries, "queries_per_image": 1}
