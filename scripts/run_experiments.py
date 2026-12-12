"""Run every attack on every target and write all numbers and figures for the report.

Usage:
    python scripts/run_experiments.py             # full run (eps 0.1)
    python scripts/run_experiments.py --eps 0.2   # another perturbation limit
    python scripts/run_experiments.py --quick     # small budgets, for a quick check
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from advml import config as C  # noqa: E402
from advml import viz  # noqa: E402
from advml.attacks import gp as G  # noqa: E402
from advml.attacks.ga import ga_attack  # noqa: E402
from advml.data import load_fashion_mnist, select_indices  # noqa: E402
from advml.ensemble import hard_vote, soft_vote  # noqa: E402
from advml.metrics import accuracy, attack_success_rate, l2, linf  # noqa: E402
from advml.models import MLP, SmallCNN, WideCNN, to_oracle  # noqa: E402
from advml.oracle import QueryCounter  # noqa: E402
from advml.seed import set_seed  # noqa: E402

ATTACKED_TARGETS = ["baseline", "ensemble_soft"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_oracles() -> dict:
    members = {}
    for name, cls in (("baseline", SmallCNN), ("wide_cnn", WideCNN), ("mlp", MLP)):
        model = cls()
        model.load_state_dict(torch.load(C.MODEL_DIR / f"{name}.pt"))
        members[name] = to_oracle(model)
    trio = [members["baseline"], members["wide_cnn"], members["mlp"]]
    members["ensemble_soft"] = soft_vote(trio)
    members["ensemble_hard"] = hard_vote(trio)
    return members


def load_indices(oracle, test_ds) -> tuple[list[int], list[int]]:
    eval_path, evolve_path = C.RESULTS_DIR / "eval_indices.json", C.RESULTS_DIR / "evolve_indices.json"
    if eval_path.exists() and evolve_path.exists():
        return json.loads(eval_path.read_text()), json.loads(evolve_path.read_text())
    eval_idx = select_indices(oracle, test_ds, C.N_EVAL, seed=C.SEED)
    evolve_idx = select_indices(oracle, test_ds, C.N_EVOLVE, seed=C.SEED + 100, exclude=set(eval_idx))
    return eval_idx, evolve_idx


def predict(oracle, x: torch.Tensor) -> torch.Tensor:
    return torch.cat([oracle(x[i:i + 500]) for i in range(0, len(x), 500)])


def score(oracle, x, x_adv, y, queries: list[int], seconds: float) -> dict:
    clean_pred = predict(oracle, x).argmax(1)
    adv_pred = predict(oracle, x_adv).argmax(1)
    asr, denom = attack_success_rate(clean_pred, adv_pred, y)
    li, l2n = linf(x, x_adv), l2(x, x_adv)
    q = torch.tensor(queries, dtype=torch.float)
    return {
        "adv_accuracy": (adv_pred == y).float().mean().item(),
        "asr": asr,
        "asr_denominator": denom,
        "linf_mean": li.mean().item(), "linf_median": li.median().item(),
        "l2_mean": l2n.mean().item(), "l2_median": l2n.median().item(),
        "queries_mean": q.mean().item(), "queries_median": q.median().item(),
        "queries_total": int(q.sum().item()),
        "seconds": round(seconds, 2),
    }


def run_ga(oracle, X, Y, eps, gens, pop):
    advs, queries, histories = [], [], []
    start = time.time()
    for i in range(len(X)):
        qc = QueryCounter(oracle)
        res = ga_attack(X[i], int(Y[i]), qc, eps=eps, pop=pop, gens=gens, seed=C.SEED + i)
        advs.append(res.x_adv)
        queries.append(res.queries)
        histories.append(res.history)
        if (i + 1) % 10 == 0:
            log(f"    GA {i + 1}/{len(X)}")
    return torch.stack(advs), queries, histories, time.time() - start


def run_gp(oracle, X_evolve, Y_evolve, X, eps, gens, pop):
    qc = QueryCounter(oracle)
    start = time.time()
    tree, history = G.evolve_program(X_evolve, Y_evolve, qc, eps=eps, seed=C.SEED, pop=pop, gens=gens)
    evolve_queries = qc.queries
    x_adv = G.apply_program(tree, X, eps)
    # cost per eval image: the one-off evolution cost shared across images, plus 1 query to apply
    per_image = [evolve_queries / len(X) + 1] * len(X)
    return x_adv, tree, history, evolve_queries, per_image, time.time() - start


def run_all(n_eval: int = C.N_EVAL, ga_gens: int = C.GA_GENS, gp_gens: int = C.GP_GENS,
            eps: float = C.EPS, out_dir: Path = C.RESULTS_DIR, ga_pop: int = C.GA_POP,
            gp_pop: int = C.GP_POP, n_evolve: int = C.N_EVOLVE) -> dict:
    set_seed(C.SEED)
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    _, test_ds = load_fashion_mnist()
    X_all, Y_all = test_ds.tensors
    oracles = load_oracles()
    eval_idx, evolve_idx = load_indices(oracles["baseline"], test_ds)
    X, Y = X_all[eval_idx[:n_eval]], Y_all[eval_idx[:n_eval]]
    Xe, Ye = X_all[evolve_idx[:n_evolve]], Y_all[evolve_idx[:n_evolve]]

    metrics: dict = {"settings": {"eps": eps, "n_eval": len(X), "n_evolve": len(Xe), "ga_pop": ga_pop,
                                  "ga_gens": ga_gens, "gp_pop": gp_pop, "gp_gens": gp_gens, "seed": C.SEED},
                     "clean_accuracy": {}, "transfer": {}}
    log("Clean accuracy on the full test set")
    for name, oracle in oracles.items():
        metrics["clean_accuracy"][name] = accuracy(predict(oracle, X_all), Y_all)

    adv_sets = {}
    for target in ATTACKED_TARGETS:
        oracle = oracles[target]
        clean_pred = predict(oracle, X).argmax(1)
        metrics[target] = {"clean_eval_accuracy": (clean_pred == Y).float().mean().item()}

        log(f"GA attack on {target} ({len(X)} images)")
        x_ga, q_ga, h_ga, secs = run_ga(oracle, X, Y, eps, ga_gens, ga_pop)
        metrics[target]["ga"] = score(oracle, X, x_ga, Y, q_ga, secs)
        viz.plot_examples(X, x_ga, fig_dir / f"examples_ga_{target}.png", clean_pred,
                          predict(oracle, x_ga).argmax(1), title=f"GA attack on {target} (eps={eps})")
        viz.plot_curve(h_ga, fig_dir / f"curve_ga_{target}.png", f"GA convergence on {target}",
                       ylabel="best fitness (lower is better)")

        log(f"GP evolution on {target} ({len(Xe)} evolve images)")
        x_gp, tree, h_gp, evolve_q, q_gp, secs = run_gp(oracle, Xe, Ye, X, eps, gp_gens, gp_pop)
        metrics[target]["gp"] = score(oracle, X, x_gp, Y, q_gp, secs)
        evolve_adv = G.apply_program(tree, Xe, eps)
        evolve_pred = predict(oracle, Xe).argmax(1)
        metrics[target]["gp"]["evolve_set_asr"] = attack_success_rate(
            evolve_pred, predict(oracle, evolve_adv).argmax(1), Ye)[0]
        metrics[target]["gp"]["evolve_queries"] = evolve_q
        metrics[target]["gp"]["program"] = G.program_to_str(tree)
        metrics[target]["gp"]["program_size"] = len(tree)
        (out_dir / f"gp_program_{target}.txt").write_text(G.program_to_str(tree) + "\n")
        viz.plot_examples(X, x_gp, fig_dir / f"examples_gp_{target}.png", clean_pred,
                          predict(oracle, x_gp).argmax(1), title=f"GP attack on {target} (eps={eps})")
        viz.plot_curve(h_gp, fig_dir / f"curve_gp_{target}.png", f"GP evolution on {target}",
                       ylabel="best fitness (higher is better)")
        adv_sets[target] = {"ga": x_ga, "gp": x_gp}
        torch.save(adv_sets[target], out_dir / f"adv_{target}.pt")

    log("Transfer: baseline's adversarial examples on other models")
    for name in ("wide_cnn", "mlp", "ensemble_soft", "ensemble_hard"):
        oracle = oracles[name]
        clean_pred = predict(oracle, X).argmax(1)
        metrics["transfer"][name] = {"clean_eval_accuracy": (clean_pred == Y).float().mean().item()}
        for attack in ("ga", "gp"):
            adv_pred = predict(oracle, adv_sets["baseline"][attack]).argmax(1)
            asr, denom = attack_success_rate(clean_pred, adv_pred, Y)
            metrics["transfer"][name][attack] = {"adv_accuracy": (adv_pred == Y).float().mean().item(),
                                                 "asr": asr, "asr_denominator": denom}

    viz.plot_summary_bars(metrics, fig_dir / "summary_accuracy.png")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_csv(metrics, out_dir / "metrics.csv")
    log(f"Done. Results in {out_dir}")
    return metrics


def write_csv(metrics: dict, path: Path) -> None:
    fields = ["target", "attack", "adv_accuracy", "asr", "asr_denominator", "linf_mean", "linf_median",
              "l2_mean", "l2_median", "queries_mean", "queries_median", "queries_total", "seconds"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for target in ATTACKED_TARGETS:
            for attack in ("ga", "gp"):
                w.writerow({"target": target, "attack": attack, **metrics[target][attack]})
        for target, row in metrics["transfer"].items():
            for attack in ("ga", "gp"):
                w.writerow({"target": f"{target} (transfer from baseline)", "attack": attack, **row[attack]})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eps", type=float, default=C.EPS)
    p.add_argument("--n-eval", type=int, default=C.N_EVAL)
    p.add_argument("--quick", action="store_true", help="10 images, small GA/GP budgets")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = a.out or (C.RESULTS_DIR if a.eps == C.EPS else C.RESULTS_DIR / f"eps_{a.eps}")
    if a.quick:
        run_all(n_eval=10, ga_gens=20, gp_gens=5, eps=a.eps, out_dir=out / "quick", gp_pop=30, n_evolve=30)
    else:
        run_all(n_eval=a.n_eval, eps=a.eps, out_dir=out)


if __name__ == "__main__":
    main()
