import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from advml.config import MODEL_DIR  # noqa: E402

METRIC_FIELDS = {
    "adv_accuracy", "asr", "asr_denominator", "linf_mean", "linf_median", "l2_mean",
    "l2_median", "queries_mean", "queries_median", "queries_total", "seconds",
}

needs_models = pytest.mark.skipif(
    not all((MODEL_DIR / f"{n}.pt").exists() for n in ("baseline", "wide_cnn", "mlp")),
    reason="trained weights missing: run scripts/train_models.py",
)


@needs_models
def test_runner_smoke(tmp_path):
    from run_experiments import run_all

    metrics = run_all(n_eval=4, ga_gens=2, gp_gens=2, eps=0.1, out_dir=tmp_path, gp_pop=6, n_evolve=4)
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved == json.loads(json.dumps(metrics))
    for target in ("baseline", "wide_cnn", "mlp", "ensemble_soft"):
        for attack in ("random", "ga", "gp"):
            assert METRIC_FIELDS <= set(saved[target][attack]), (target, attack)
    assert "clean_accuracy" in saved
    assert set(saved["transfer"]) >= {"wide_cnn", "mlp", "ensemble_soft", "ensemble_hard"}
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "gp_program_baseline.txt").exists()
    assert list((tmp_path / "figures").glob("*.png"))
    header = (tmp_path / "metrics.csv").read_text().splitlines()[0].split(",")
    assert {"evolve_queries", "evolve_set_asr", "n_success", "linf_success_mean"} <= set(header)
    assert (tmp_path / "per_image_baseline.json").exists()
    assert (tmp_path / "per_image_mlp.json").exists()
    for target in ("baseline", "wide_cnn", "mlp", "ensemble_soft"):
        assert saved[target]["random_1try"]["queries_per_image"] == 1
    assert "random_1try" in (tmp_path / "metrics.csv").read_text()
    assert (tmp_path / "figures" / "examples_random_baseline.png").exists()
    assert saved["baseline"]["gp"]["queries_mean"] == 1
