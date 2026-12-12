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
from advml.attacks.random_noise import random_attack, single_try_random  # noqa: E402
from advml.data import load_fashion_mnist, select_indices  # noqa: E402
from advml.ensemble import hard_vote, soft_vote  # noqa: E402
from advml.metrics import accuracy, attack_success_rate, l2, linf  # noqa: E402
from advml.models import MLP, SmallCNN, WideCNN, to_oracle  # noqa: E402
from advml.oracle import QueryCounter  # noqa: E402
from advml.seed import set_seed  # noqa: E402

# Every model is attacked directly so the ensemble can be compared with each of its members.
# The hard-vote ensemble outputs one-hot labels (no gradient-like signal for the GA), so it is
# only evaluated with transferred adversarial examples.
ATTACKED_TARGETS = ["baseline", "wide_cnn", "mlp", "ensemble_soft"]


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


def summarise(x, x_adv, y, clean_pred, adv_pred, queries: list[int], seconds: float) -> dict:
    """Attack statistics. Only images the target classifies correctly when clean count
    (the ASR denominator); norms are also given over successful attacks only."""
    asr, denom = attack_success_rate(clean_pred, adv_pred, y)
    valid = clean_pred == y
    success = valid & (adv_pred != y)
    li, l2n = linf(x, x_adv), l2(x, x_adv)
    q = torch.tensor(queries, dtype=torch.float)

    def stat(values, mask, fn):
        return fn(values[mask]).item() if mask.any() else None

    return {
        "adv_accuracy": (adv_pred == y).float().mean().item(),
        "asr": asr,
        "asr_denominator": denom,
        "n_success": int(success.sum().item()),
        "linf_mean": stat(li, valid, torch.mean), "linf_median": stat(li, valid, torch.median),
        "l2_mean": stat(l2n, valid, torch.mean), "l2_median": stat(l2n, valid, torch.median),
        "linf_success_mean": stat(li, success, torch.mean),
        "l2_success_mean": stat(l2n, success, torch.mean),
        "queries_mean": stat(q, valid, torch.mean), "queries_median": stat(q, valid, torch.median),
        "queries_success_mean": stat(q, success, torch.mean),
        "queries_total": int(q[valid].sum().item()),
        "seconds": round(seconds, 2),
    }


def pick_examples(clean_pred, adv_pred, y, n: int = 6) -> list[int]:
    """Indices for example figures: successful attacks first, then failed ones."""
    valid = (clean_pred == y).tolist()
    fooled = (adv_pred != y).tolist()
    wins = [i for i, (v, f) in enumerate(zip(valid, fooled)) if v and f]
    losses = [i for i, (v, f) in enumerate(zip(valid, fooled)) if v and not f]
    return (wins + losses)[:n]


def _run_per_image(attack, oracle, X, Y, label):
    """Run a per-image attack on each eval image. Images the target already misclassifies
    are not attacked."""
    clean_pred = predict(oracle, X).argmax(1)
    advs, queries, success, histories = [], [], [], []
    start = time.time()
    for i in range(len(X)):
        if clean_pred[i] != Y[i]:
            advs.append(X[i].clone()); queries.append(0); success.append(False); histories.append([])
            continue
        res = attack(X[i], int(Y[i]), QueryCounter(oracle), C.SEED + i)
        advs.append(res.x_adv)
        queries.append(res.queries)
        success.append(res.success)
        histories.append(res.history)
        if (i + 1) % 25 == 0:
            log(f"    {label} {i + 1}/{len(X)}")
    return torch.stack(advs), queries, success, histories, time.time() - start


def run_ga(oracle, X, Y, eps, gens, pop):
    """GA attack per eval image."""
    return _run_per_image(lambda x, y, qc, seed: ga_attack(x, y, qc, eps=eps, pop=pop, gens=gens, seed=seed),
                          oracle, X, Y, "GA")


def run_random(oracle, X, Y, eps, budget, batch):
    """Random sign-noise baseline attack per eval image, with the same query budget as the GA."""
    return _run_per_image(lambda x, y, qc, seed: random_attack(x, y, qc, eps=eps, budget=budget,
                                                               batch=batch, seed=seed),
                          oracle, X, Y, "Random")


def run_gp(oracle, X_evolve, Y_evolve, X, eps, gens, pop):
    qc = QueryCounter(oracle)
    start = time.time()
    tree, history = G.evolve_program(X_evolve, Y_evolve, qc, eps=eps, seed=C.SEED, pop=pop, gens=gens)
    evolve_queries = qc.queries
    x_adv = G.apply_program(tree, X, eps)
    # GP pays its cost once (evolve_queries); attacking a new image then costs 1 query to check it.
    per_image = [1] * len(X)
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

        log(f"Random-noise baseline attack on {target} ({len(X)} images)")
        x_rn, q_rn, s_rn, _, secs = run_random(oracle, X, Y, eps, ga_pop * ga_gens, ga_pop)
        rn_pred = predict(oracle, x_rn).argmax(1)
        metrics[target]["random"] = summarise(X, x_rn, Y, clean_pred, rn_pred, q_rn, secs)
        # equal-cost reference for GP (1 query per image), averaged over 20 independent tries
        metrics[target]["random_1try"] = single_try_random(oracle, X, Y, eps, tries=20, seed=C.SEED)
        show = pick_examples(clean_pred, rn_pred, Y)
        viz.plot_examples(X[show], x_rn[show], fig_dir / f"examples_random_{target}.png", clean_pred[show],
                          rn_pred[show], title=f"Random-noise baseline on {target} (eps={eps})")

        log(f"GA attack on {target} ({len(X)} images)")
        x_ga, q_ga, s_ga, h_ga, secs = run_ga(oracle, X, Y, eps, ga_gens, ga_pop)
        ga_pred = predict(oracle, x_ga).argmax(1)
        metrics[target]["ga"] = summarise(X, x_ga, Y, clean_pred, ga_pred, q_ga, secs)
        show = pick_examples(clean_pred, ga_pred, Y)
        viz.plot_examples(X[show], x_ga[show], fig_dir / f"examples_ga_{target}.png", clean_pred[show],
                          ga_pred[show], title=f"GA attack on {target} (eps={eps})")
        viz.plot_curve([h for h in h_ga if h], fig_dir / f"curve_ga_{target}.png",
                       f"GA convergence on {target}", ylabel="best fitness (lower is better)")

        log(f"GP evolution on {target} ({len(Xe)} evolve images)")
        x_gp, tree, h_gp, evolve_q, q_gp, secs = run_gp(oracle, Xe, Ye, X, eps, gp_gens, gp_pop)
        gp_pred = predict(oracle, x_gp).argmax(1)
        metrics[target]["gp"] = summarise(X, x_gp, Y, clean_pred, gp_pred, q_gp, secs)
        evolve_adv = G.apply_program(tree, Xe, eps)
        evolve_pred = predict(oracle, Xe).argmax(1)
        metrics[target]["gp"]["evolve_set_asr"] = attack_success_rate(
            evolve_pred, predict(oracle, evolve_adv).argmax(1), Ye)[0]
        metrics[target]["gp"]["evolve_queries"] = evolve_q
        metrics[target]["gp"]["program"] = G.program_to_str(tree)
        metrics[target]["gp"]["program_size"] = len(tree)
        (out_dir / f"gp_program_{target}.txt").write_text(G.program_to_str(tree) + "\n")
        show = pick_examples(clean_pred, gp_pred, Y)
        viz.plot_examples(X[show], x_gp[show], fig_dir / f"examples_gp_{target}.png", clean_pred[show],
                          gp_pred[show], title=f"GP attack on {target} (eps={eps})")
        viz.plot_curve(h_gp, fig_dir / f"curve_gp_{target}.png", f"GP evolution on {target}",
                       ylabel="best fitness (higher is better)")
        per_image = [{"index": int(eval_idx[i]), "label": int(Y[i]), "clean_correct": bool(clean_pred[i] == Y[i]),
                      "random_success": bool(s_rn[i]), "random_queries": q_rn[i],
                      "ga_success": bool(s_ga[i]), "ga_queries": q_ga[i],
                      "gp_success": bool(clean_pred[i] == Y[i] and gp_pred[i] != Y[i])} for i in range(len(X))]
        (out_dir / f"per_image_{target}.json").write_text(json.dumps(per_image, indent=1))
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
    fields = ["target", "attack", "adv_accuracy", "asr", "asr_denominator", "n_success",
              "linf_mean", "linf_median", "l2_mean", "l2_median", "linf_success_mean", "l2_success_mean",
              "queries_mean", "queries_median", "queries_success_mean", "queries_total",
              "evolve_queries", "evolve_set_asr", "program", "seconds"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for target in ATTACKED_TARGETS:
            for attack in ("random", "ga", "gp"):
                w.writerow({"target": target, "attack": attack, **metrics[target][attack]})
            one = metrics[target]["random_1try"]
            w.writerow({"target": target, "attack": "random_1try (mean of 20 single tries)",
                        "adv_accuracy": one["adv_accuracy_mean"], "asr": one["asr_mean"],
                        "asr_denominator": one["asr_denominator"], "queries_mean": 1, "queries_median": 1})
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
    out = a.out or (C.RESULTS_DIR if a.eps == C.EPS else C.RESULTS_DIR / f"eps_{a.eps}")
    if a.quick:
        run_all(n_eval=10, ga_gens=20, gp_gens=5, eps=a.eps, out_dir=out / "quick", gp_pop=30, n_evolve=30)
    else:
        run_all(n_eval=a.n_eval, eps=a.eps, out_dir=out)


if __name__ == "__main__":
    main()
