"""Black-box Genetic Algorithm attack.

Chromosome : perturbation vector delta in [-eps, eps]^784 (one gene per pixel).
Phenotype  : x_adv = clip(x + delta, 0, 1).
Fitness    : margin + lambda * ||x_adv - x||_2   (minimised)
             margin = p_true - max_{j != y} p_j ; margin < 0 means misclassified.
Selection  : tournament (k = GA_TOURNAMENT) + elitism (GA_ELITE best copied unchanged).
Crossover  : uniform (each gene from either parent with probability 0.5).
Mutation   : each gene with prob GA_MUT_PROB gets N(0, GA_MUT_SIGMA), then clipped to [-eps, eps].
"""
from dataclasses import dataclass, field

import numpy as np
import torch

from advml import config as C
from advml.oracle import QueryCounter


@dataclass
class AttackResult:
    x_adv: torch.Tensor          # [1, 28, 28]
    success: bool
    queries: int
    history: list[float] = field(default_factory=list)  # best fitness per generation


def _evaluate(x: np.ndarray, pop: np.ndarray, y: int, oracle: QueryCounter, lam: float):
    imgs = np.clip(x[None] + pop, 0.0, 1.0)                       # [P, D]
    t = torch.from_numpy(imgs.astype(np.float32)).reshape(-1, 1, 28, 28)
    probs = oracle(t).numpy()
    p_true = probs[:, y].copy()
    probs[:, y] = -np.inf
    margin = p_true - probs.max(axis=1)
    dist = np.linalg.norm(imgs - x[None], axis=1)
    return imgs, margin, margin + lam * dist


def _tournament(rng: np.random.Generator, fitness: np.ndarray, k: int) -> int:
    cand = rng.choice(len(fitness), size=k, replace=False)
    return int(cand[np.argmin(fitness[cand])])


def ga_attack(x: torch.Tensor, y: int, oracle: QueryCounter, eps: float,
              pop: int = C.GA_POP, gens: int = C.GA_GENS, seed: int = C.SEED,
              tournament: int = C.GA_TOURNAMENT, elite: int = C.GA_ELITE,
              mut_prob: float = C.GA_MUT_PROB, mut_sigma: float = C.GA_MUT_SIGMA,
              lam: float = C.GA_LAMBDA_L2) -> AttackResult:
    rng = np.random.default_rng(seed)
    start_queries = oracle.queries
    xf = x.reshape(-1).numpy().astype(np.float64)
    dim = xf.size

    population = rng.choice([-eps, 0.0, eps], size=(pop, dim))
    history: list[float] = []
    best_img, best_fit = None, np.inf

    for _ in range(gens):
        imgs, margin, fitness = _evaluate(xf, population, y, oracle, lam)
        order = np.argsort(fitness)
        history.append(float(fitness[order[0]]))

        success = np.flatnonzero(margin < 0)
        if success.size:
            winner = success[np.argmin(fitness[success])]
            return AttackResult(_to_img(imgs[winner]), True, oracle.queries - start_queries, history)

        if fitness[order[0]] < best_fit:
            best_fit, best_img = fitness[order[0]], imgs[order[0]]

        children = [population[i].copy() for i in order[:elite]]
        while len(children) < pop:
            p1 = population[_tournament(rng, fitness, tournament)]
            p2 = population[_tournament(rng, fitness, tournament)]
            child = np.where(rng.random(dim) < 0.5, p1, p2)
            mutate = rng.random(dim) < mut_prob
            child[mutate] += rng.normal(0.0, mut_sigma, size=int(mutate.sum()))
            children.append(np.clip(child, -eps, eps))
        population = np.stack(children)

    return AttackResult(_to_img(best_img), False, oracle.queries - start_queries, history)


def _to_img(flat: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(flat.astype(np.float32)).reshape(1, 28, 28)
