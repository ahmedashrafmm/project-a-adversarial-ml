"""Genetic Programming attack: evolve one image-transformation program that fools the
model on many images at once.

Program    : strongly typed tree over 28x28 images (type Img), built from 7 image operations.
Terminals  : the input image x, random Float constants U(-1, 2), random Int constants {-2..2}.
Projection : x_adv = clip(x + clip(P(x) - x, -eps, eps), 0, 1)  (same L-inf limit as the GA).
Fitness    : ASR + 0.1 * closeness - GP_PARSIMONY * size   (maximised)
             closeness = mean((1 - margin) / 2) in [0, 1]; rises as the true class loses its lead.
"""
import operator
import random

import numpy as np
import torch
from deap import algorithms, base, creator, gp, tools

from advml import config as C
from advml.oracle import QueryCounter

Img = np.ndarray


def _finish(img: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


# ---- image operations (every one returns a 28x28 array in [0, 1]) ----------------------

def blur(img):
    """3x3 mean filter (edges padded by replication)."""
    p = np.pad(img, 1, mode="edge")
    out = sum(p[i:i + 28, j:j + 28] for i in range(3) for j in range(3)) / 9.0
    return _finish(out)


def sharpen(img):
    """Unsharp mask: 2x - blur(x)."""
    return _finish(2.0 * img - blur(img))


def brightness(img, c):
    """Add a constant to every pixel."""
    return _finish(img + c)


def contrast(img, c):
    """Scale distances from mid-grey by c."""
    return _finish((img - 0.5) * c + 0.5)


def shift(img, k):
    """Roll the image k pixels horizontally."""
    return _finish(np.roll(img, int(k), axis=1))


def stripes(img, k):
    """Add a vertical +-0.5 stripe pattern with period |k| + 2."""
    period = abs(int(k)) + 2
    cols = np.arange(28) % period < period / 2
    pattern = np.where(cols, 0.5, -0.5)[None, :]
    return _finish(img + pattern)


def blend(a, b):
    """Average of two images."""
    return _finish((a + b) / 2.0)


# small helpers so the typed tree generator can always build Float / Int sub-trees
def half(c):
    return c / 2.0


def neg(k):
    return -k


def _rand_float():
    return round(random.uniform(-1.0, 2.0), 3)


def _rand_int():
    return random.randint(-2, 2)


def build_pset() -> gp.PrimitiveSetTyped:
    pset = gp.PrimitiveSetTyped("ATTACK", [Img], Img)
    pset.renameArguments(ARG0="x")
    pset.addPrimitive(blur, [Img], Img)
    pset.addPrimitive(sharpen, [Img], Img)
    pset.addPrimitive(brightness, [Img, float], Img)
    pset.addPrimitive(contrast, [Img, float], Img)
    pset.addPrimitive(shift, [Img, int], Img)
    pset.addPrimitive(stripes, [Img, int], Img)
    pset.addPrimitive(blend, [Img, Img], Img)
    pset.addPrimitive(half, [float], float)
    pset.addPrimitive(neg, [int], int)
    pset.addEphemeralConstant("gp_rand_float", _rand_float, float)
    pset.addEphemeralConstant("gp_rand_int", _rand_int, int)
    return pset


PSET = build_pset()

if not hasattr(creator, "GPFitnessMax"):
    creator.create("GPFitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "GPIndividual"):
    creator.create("GPIndividual", gp.PrimitiveTree, fitness=creator.GPFitnessMax)


def apply_program(tree, x: torch.Tensor, eps: float, pset=None) -> torch.Tensor:
    """Run the program on each image [N,1,28,28] and project into the eps-ball."""
    func = gp.compile(tree, pset or PSET)
    imgs = x[:, 0].numpy()
    with np.errstate(all="ignore"):
        out = np.stack([np.asarray(func(img.copy()), dtype=np.float32) for img in imgs])
    out = torch.from_numpy(np.nan_to_num(out)).unsqueeze(1)
    delta = torch.clamp(out - x, -eps, eps)
    return torch.clamp(x + delta, 0.0, 1.0)


def _margins(probs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    idx = torch.arange(len(ys))
    p_true = probs[idx, ys]
    other = probs.clone()
    other[idx, ys] = -float("inf")
    return p_true - other.max(dim=1).values


def _fitness(tree, xs, ys, oracle, eps, parsimony) -> tuple[float]:
    margin = _margins(oracle(apply_program(tree, xs, eps)), ys)
    asr = (margin < 0).float().mean().item()
    closeness = ((1.0 - margin) / 2.0).mean().item()
    return (asr + 0.1 * closeness - parsimony * len(tree),)


def evolve_program(xs: torch.Tensor, ys: torch.Tensor, oracle: QueryCounter, eps: float,
                   seed: int = C.SEED, pop: int = C.GP_POP, gens: int = C.GP_GENS,
                   max_depth: int = C.GP_MAX_DEPTH, parsimony: float = C.GP_PARSIMONY,
                   cxpb: float = 0.7, mutpb: float = 0.2):
    """Return (best_tree, best fitness per generation including generation 0)."""
    random.seed(seed)
    np.random.seed(seed)

    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=PSET, min_=1, max_=4)
    tb.register("individual", tools.initIterate, creator.GPIndividual, tb.expr)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", _fitness, xs=xs, ys=ys, oracle=oracle, eps=eps, parsimony=parsimony)
    tb.register("select", tools.selTournament, tournsize=5)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=PSET)
    limit = gp.staticLimit(key=operator.attrgetter("height"), max_value=max_depth)
    tb.decorate("mate", limit)
    tb.decorate("mutate", limit)

    def evaluate(individuals):
        for ind in individuals:
            if not ind.fitness.valid:
                ind.fitness.values = tb.evaluate(ind)

    population = tb.population(n=pop)
    evaluate(population)
    best = tools.selBest(population, 1)[0]
    history = [best.fitness.values[0]]

    for _ in range(gens):
        elite = tb.clone(best)
        offspring = algorithms.varAnd(tb.select(population, pop - 1), tb, cxpb, mutpb)
        evaluate(offspring)
        population = [elite] + offspring
        best = tools.selBest(population, 1)[0]
        history.append(best.fitness.values[0])

    return best, history


def program_to_str(tree) -> str:
    """Readable nested expression with constants rounded."""
    stack = []
    for node in tree:
        stack.append((node, []))
        while len(stack[-1][1]) == stack[-1][0].arity:
            prim, args = stack.pop()
            if isinstance(prim, gp.Terminal) and isinstance(prim.value, (int, float)) \
                    and not isinstance(prim.value, bool):
                text = f"{prim.value:.3g}" if isinstance(prim.value, float) else str(prim.value)
            else:
                text = prim.format(*args)
            if not stack:
                return text
            stack[-1][1].append(text)
    return str(tree)
