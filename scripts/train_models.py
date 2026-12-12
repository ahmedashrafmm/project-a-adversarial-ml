"""Train the baseline and the two extra ensemble members, then fix the eval / evolve sets.

Usage: python scripts/train_models.py
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from advml.config import MODEL_DIR, N_EVAL, N_EVOLVE, RESULTS_DIR, SEED  # noqa: E402
from advml.data import load_fashion_mnist, select_indices  # noqa: E402
from advml.metrics import accuracy  # noqa: E402
from advml.models import MLP, SmallCNN, WideCNN, to_oracle, train_model  # noqa: E402
from advml.seed import set_seed  # noqa: E402

MODELS = {"baseline": (SmallCNN, SEED), "wide_cnn": (WideCNN, SEED + 1), "mlp": (MLP, SEED + 2)}
EPOCHS = 5


def test_accuracy(model, test_ds) -> float:
    oracle = to_oracle(model)
    x, y = test_ds.tensors
    probs = torch.cat([oracle(x[i:i + 1000]) for i in range(0, len(x), 1000)])
    return accuracy(probs, y)


def main():
    set_seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    train_ds, test_ds = load_fashion_mnist()
    accs = {}
    for name, (cls, seed) in MODELS.items():
        print(f"Training {name} ...", flush=True)
        start = time.time()
        set_seed(seed)
        model = train_model(cls(), train_ds, epochs=EPOCHS, seed=seed)
        torch.save(model.state_dict(), MODEL_DIR / f"{name}.pt")
        accs[name] = test_accuracy(model, test_ds)
        print(f"  {name}: test accuracy {accs[name]:.4f} ({time.time() - start:.0f}s)", flush=True)

    baseline = SmallCNN()
    baseline.load_state_dict(torch.load(MODEL_DIR / "baseline.pt"))
    oracle = to_oracle(baseline)
    eval_idx = select_indices(oracle, test_ds, N_EVAL, seed=SEED)
    evolve_idx = select_indices(oracle, test_ds, N_EVOLVE, seed=SEED + 100, exclude=set(eval_idx))
    (RESULTS_DIR / "eval_indices.json").write_text(json.dumps(eval_idx))
    (RESULTS_DIR / "evolve_indices.json").write_text(json.dumps(evolve_idx))
    (RESULTS_DIR / "clean_accuracy.json").write_text(json.dumps(accs, indent=2))
    print(f"Saved {len(eval_idx)} eval and {len(evolve_idx)} evolve indices.")


if __name__ == "__main__":
    main()
