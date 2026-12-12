import random

import numpy as np
import torch
from deap import gp

from advml.attacks import gp as G
from advml.metrics import linf
from advml.oracle import QueryCounter

IMAGE_OPS = ["blur", "sharpen", "brightness", "contrast", "shift", "stripes", "blend"]


def _brightness_oracle(threshold):
    """Class 0 when mean brightness < threshold, else class 1 (smooth)."""
    def oracle(x):
        m = x.reshape(x.shape[0], -1).mean(dim=1)
        logit = 60.0 * (m - threshold)
        p1 = torch.sigmoid(logit)
        probs = torch.zeros(x.shape[0], 10)
        probs[:, 0] = 1 - p1
        probs[:, 1] = p1
        return probs
    return oracle


def _images(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return 0.2 + 0.4 * torch.rand(n, 1, 28, 28, generator=g)  # mean ~0.4, no clipping at +0.1


def test_pset_has_at_least_five_image_primitives():
    pset = G.build_pset()
    img_prims = pset.primitives[G.Img]
    assert len(img_prims) >= 5
    assert {p.name for p in img_prims} >= set(IMAGE_OPS)


def test_primitives_preserve_shape_and_range():
    x = np.random.default_rng(0).random((28, 28)).astype(np.float32)
    outs = [G.blur(x), G.sharpen(x), G.brightness(x, 0.7), G.contrast(x, 1.8),
            G.shift(x, 2), G.stripes(x, 1), G.blend(x, G.blur(x))]
    for out in outs:
        assert out.shape == (28, 28)
        assert out.min() >= 0 and out.max() <= 1


def test_primitives_finite_on_edge_inputs():
    zeros = np.zeros((28, 28), dtype=np.float32)
    x = np.random.default_rng(1).random((28, 28)).astype(np.float32)
    for out in (G.contrast(x, 0.0), G.brightness(x, 2.0), G.sharpen(zeros), G.blur(zeros),
                G.contrast(zeros, -1.0), G.stripes(zeros, -2)):
        assert np.isfinite(out).all()


def test_apply_program_respects_eps():
    pset = G.build_pset()
    random.seed(0)
    xs = _images()
    for _ in range(10):
        tree = gp.PrimitiveTree(gp.genHalfAndHalf(pset, min_=1, max_=4, type_=G.Img))
        x_adv = G.apply_program(tree, xs, eps=0.1, pset=pset)
        assert x_adv.shape == xs.shape
        assert linf(xs, x_adv).max().item() <= 0.1 + 1e-6
        assert x_adv.min() >= 0 and x_adv.max() <= 1


def test_identity_program_has_zero_success():
    pset = G.build_pset()
    tree = gp.PrimitiveTree.from_string("x", pset)
    xs = _images()
    oracle = _brightness_oracle(threshold=0.45)
    ys = oracle(xs).argmax(dim=1)
    x_adv = G.apply_program(tree, xs, eps=0.1, pset=pset)
    assert torch.equal(x_adv, xs)
    assert (oracle(x_adv).argmax(dim=1) == ys).all()


def test_evolve_improves_on_stub():
    xs = _images(n=8)
    threshold = xs.reshape(8, -1).mean(dim=1).max().item() + 0.05
    oracle = QueryCounter(_brightness_oracle(threshold))
    ys = torch.zeros(8, dtype=torch.long)
    tree, history = G.evolve_program(xs, ys, oracle, eps=0.1, seed=1, pop=20, gens=8)
    assert len(history) == 9  # generation 0 + 8 generations
    assert all(b >= a - 1e-12 for a, b in zip(history, history[1:]))  # elitism: never worse
    x_adv = G.apply_program(tree, xs, eps=0.1)
    asr = (oracle(x_adv).argmax(dim=1) != ys).float().mean().item()
    assert asr >= 0.9
    assert oracle.queries > 0


def test_program_to_str_readable():
    pset = G.build_pset()
    tree = gp.PrimitiveTree.from_string("blend(blur(x), brightness(x, 0.5))", pset)
    s = G.program_to_str(tree)
    assert "blur(" in s and "brightness(" in s
