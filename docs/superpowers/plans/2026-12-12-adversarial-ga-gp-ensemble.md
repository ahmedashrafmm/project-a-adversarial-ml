# Project A: Adversarial Attacks & Robustness (GA, GP, Ensemble) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible pipeline that trains a baseline image classifier, attacks it with a Genetic Algorithm and with Genetic Programming, builds an ensemble, and reports how robust each model is to both attacks.

**Architecture:** This is a small Python package `advml/`. Every model is exposed as an *oracle*, a callable `predict_proba(x) -> probs`, wrapped in a query counter. The GA and GP attacks only see that oracle (black-box), so they run unchanged against either the baseline or the ensemble. A single runner script produces every number and figure the report needs.

**Tech Stack:** Python 3.11, PyTorch + torchvision (dataset, CNNs), DEAP (GA + GP), NumPy, matplotlib, pytest. Runs on CPU; a laptop or free Colab is enough.

**Spec:** `~/Downloads/Project ML.docx`, Section 3 (Project A) and Section 6 (General Requirements).

## Global Constraints

- Dataset: **Fashion-MNIST** (28×28 grayscale, 10 classes, 60k train / 10k test), loaded via `torchvision.datasets.FashionMNIST`. Cite it in the report (Xiao et al., 2017).
- Pixel range `[0, 1]`. Every adversarial image is clipped to `[0, 1]`.
- Perturbation limit: **L∞ ≤ EPS = 0.1** for both GA and GP, so the comparison is fair. Optional sweep: `EPS ∈ {0.05, 0.1, 0.2}`.
- Global seed `SEED = 42`. It's set for `random`, `numpy` and `torch` at the start of every entry point.
- Fixed **eval set**: 100 test images the baseline classifies correctly, chosen with `SEED`. Every attack on every model uses exactly these images.
- **GP evolve set**: 100 *other* correctly classified test images, disjoint from the eval set. GP evolves on this set and is reported on the eval set (the spec requires testing on images not used to evolve the program).
- Target models are frozen during attacks (`model.eval()`, `torch.no_grad()`).
- One "query" = one image passed through the oracle. A batch of N images counts as N queries.
- GA budget: population 50, at most 100 generations, so ≤ 5,000 queries per image. Stop early once the image is misclassified.
- GP: at least **5 image-operation primitives** (we use 7), tree depth ≤ 8, population 100, 40 generations.
- Ensemble: at least 2 members (we use 3). Report **soft** voting as the main result and **hard** voting as a comparison.
- Metrics required: clean accuracy, adversarial accuracy, attack success rate (ASR), mean/median L∞ and L2, queries, and wall-clock time.

## Review Focus

1. **Eval images the ensemble already gets wrong.** The eval set is chosen from the baseline's correct predictions, so some may be wrong for the ensemble. ASR against the ensemble must use only images it classifies correctly when clean, and the report states that denominator. Test: `test_asr_excludes_initially_misclassified` (Task 1).
2. **GA succeeds at generation 0.** Random noise may already fool the model. The attack must return immediately with the correct query count (= population size) and must not crash. Test: `test_ga_early_stop_at_generation_zero` (Task 4).
3. **GP programs that are no-ops or produce NaN/inf.** Examples are an identity tree or `contrast` with a factor of 0. These need fitness 0 and finite outputs. Test: `test_primitives_finite_on_edge_inputs` and `test_identity_program_has_zero_success` (Task 5).
4. **Perturbation measured after clipping.** Norms are computed from the final `x_adv - x`, not from the raw gene vector. Test: `test_norms_measured_after_clip` (Task 4).
5. **Hard-vote ties.** With 3 members and 3 different labels, the tie-break is deterministic: the label of the highest-confidence member. Test: `test_hard_vote_tie_breaks_by_confidence` (Task 3).

---

## File Structure

```
advml/
  config.py          # all constants above + paths
  seed.py            # set_seed(seed)
  metrics.py         # linf, l2, accuracy, attack_success_rate
  data.py            # dataset loading + eval/evolve index selection
  models.py          # SmallCNN, WideCNN, MLP, train_model, to_oracle
  oracle.py          # QueryCounter
  ensemble.py        # soft_vote, hard_vote
  attacks/ga.py      # ga_attack
  attacks/gp.py      # primitive set, evolve_program, apply_program
  viz.py             # figures
scripts/train_models.py
scripts/run_experiments.py
tests/test_*.py
results/             # metrics.json, metrics.csv, figures/*.png (generated)
models/              # *.pt weights (generated)
```

---

### Task 1: Project skeleton, config, seeding, metrics

**Files:**
- Create: `requirements.txt`, `pytest.ini`, `advml/__init__.py`, `advml/config.py`, `advml/seed.py`, `advml/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `config`: `SEED=42`, `EPS=0.1`, `N_EVAL=100`, `N_EVOLVE=100`, `GA_POP=50`, `GA_GENS=100`, `GA_TOURNAMENT=3`, `GA_ELITE=2`, `GA_MUT_PROB=0.05`, `GA_MUT_SIGMA=0.05`, `GA_LAMBDA_L2=0.01`, `GP_POP=100`, `GP_GENS=40`, `GP_MAX_DEPTH=8`, `GP_PARSIMONY=0.002`, `DATA_DIR`, `MODEL_DIR`, `RESULTS_DIR`
  - `set_seed(seed: int) -> None`
  - `linf(x: Tensor, x_adv: Tensor) -> Tensor[N]`, `l2(x, x_adv) -> Tensor[N]`
  - `accuracy(probs: Tensor[N,10], y: Tensor[N]) -> float`
  - `attack_success_rate(clean_pred: Tensor[N], adv_pred: Tensor[N], y: Tensor[N]) -> tuple[float, int]`: returns (ASR, denominator). Only images where `clean_pred == y` count.

- [ ] **Step 1:** `git init`. Write `requirements.txt` (`torch`, `torchvision`, `deap`, `numpy`, `matplotlib`, `pytest`) and install it in a venv.
- [ ] **Step 2: Write failing tests** in `tests/test_metrics.py`:
  - `test_linf_l2_known_values`: x=zeros(1,1,28,28) and x_adv with one pixel = 0.1 give `linf == 0.1` and `l2 == 0.1`.
  - `test_accuracy`: probs argmax `[0,1,2]` vs y `[0,1,0]` gives `2/3`.
  - `test_asr_excludes_initially_misclassified`: y=`[0,0,0,0]`, clean=`[0,0,0,1]`, adv=`[1,0,2,1]` gives `(2/3, 3)`.
  - `test_set_seed_reproducible`: two `torch.rand(3)` calls after `set_seed(42)` are equal.
- [ ] **Step 3:** Run `pytest tests/test_metrics.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 4:** Implement `config.py`, `seed.py` and `metrics.py`. Norms are taken per-image over flattened pixels.
- [ ] **Step 5:** Run `pytest tests/test_metrics.py -v`. Expected: 4 passed.
- [ ] **Step 6:** Commit: `git commit -m "project skeleton, config, metrics"`

---

### Task 2: Data, models, training, fixed eval/evolve sets

**Files:**
- Create: `advml/data.py`, `advml/models.py`, `scripts/train_models.py`
- Test: `tests/test_data_models.py`

**Interfaces:**
- Consumes: `config`, `set_seed`, `accuracy`
- Produces:
  - `load_fashion_mnist() -> tuple[Dataset, Dataset]`: train and test sets as tensors in `[0,1]`, shape `[1,28,28]`
  - `SmallCNN` (baseline): conv32-pool-conv64-pool-fc128-fc10. `WideCNN`: conv64-conv64-pool-conv128-pool-fc256-dropout0.3-fc10. `MLP`: 784-256-128-10.
  - `train_model(model, train_ds, epochs: int, seed: int) -> nn.Module`: Adam, lr 1e-3, batch 128
  - `to_oracle(model) -> Callable[[Tensor], Tensor]`: eval mode, no grad, returns softmax probs
  - `select_indices(oracle, test_ds, n: int, seed: int, exclude: set[int] = frozenset()) -> list[int]`: n random indices (seeded) the oracle classifies correctly, none of them in `exclude`
  - Saved weights: `models/baseline.pt`, `models/wide_cnn.pt`, `models/mlp.pt`. Saved indices: `results/eval_indices.json`, `results/evolve_indices.json`

- [ ] **Step 1: Write failing tests:**
  - `test_models_output_shape`: each model maps `rand(4,1,28,28)` to `[4,10]`, and oracle rows sum to 1 (±1e-5).
  - `test_select_indices_correct_and_disjoint`: with a stub oracle that is correct only on even indices, every returned index is even, `len == n`, and the result doesn't overlap `exclude`.
  - `test_select_indices_deterministic`: the same seed gives the same list.
- [ ] **Step 2:** Run `pytest tests/test_data_models.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `data.py` and `models.py`.
- [ ] **Step 4:** Run the tests. Expected: 3 passed.
- [ ] **Step 5:** Implement `scripts/train_models.py`. It trains all 3 models (baseline 5 epochs; the others 5 epochs with seeds 42/43/44), saves the weights, prints the clean test accuracy of each, then selects and saves the eval set and the evolve set (evolve excludes eval).
- [ ] **Step 6:** Run `python scripts/train_models.py`. Expected: baseline accuracy ≥ 0.88, and both index files exist with 100 entries each.
- [ ] **Step 7:** Commit: `git commit -m "data loading, models, training, fixed eval sets"`

---

### Task 3: Query counter and ensemble

**Files:**
- Create: `advml/oracle.py`, `advml/ensemble.py`
- Test: `tests/test_oracle_ensemble.py`

**Interfaces:**
- Consumes: `to_oracle`
- Produces:
  - `class QueryCounter`: `__init__(oracle)`, `__call__(x: Tensor[N,...]) -> Tensor[N,10]` (adds N to `.queries`), `reset() -> None`
  - `soft_vote(oracles: list[Callable]) -> Callable`: averages the members' probabilities
  - `hard_vote(oracles: list[Callable]) -> Callable`: returns one-hot probs for the majority label. On a tie, it uses the label of the member with the highest max-probability.

- [ ] **Step 1: Write failing tests:**
  - `test_query_counter_counts_images`: calls with batches of 3 and then 5 give `queries == 8`, and `reset()` brings it back to 0.
  - `test_soft_vote_averages`: two stub oracles returning `[1,0,…]` and `[0,1,…]` give `[0.5,0.5,…]`.
  - `test_hard_vote_majority`: member labels `[2,2,7]` give argmax 2.
  - `test_hard_vote_tie_breaks_by_confidence`: labels `[1,2,3]` with max-probs `[0.6,0.9,0.7]` give argmax 2.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement `oracle.py` and `ensemble.py`.
- [ ] **Step 4:** Run the tests. Expected: 4 passed.
- [ ] **Step 5:** Commit: `git commit -m "query counter and voting ensembles"`

---

### Task 4: GA attack

**Files:**
- Create: `advml/attacks/__init__.py`, `advml/attacks/ga.py`
- Test: `tests/test_ga.py`

**Interfaces:**
- Consumes: `QueryCounter`, `linf`, `l2`, GA constants from `config`
- Produces:
  - `@dataclass AttackResult`: `x_adv: Tensor[1,28,28]`, `success: bool`, `queries: int`, `history: list[float]` (best fitness per generation)
  - `ga_attack(x: Tensor[1,28,28], y: int, oracle: QueryCounter, eps: float, pop: int, gens: int, seed: int) -> AttackResult`

**Design (for the report):**
- **Chromosome:** a perturbation vector `δ ∈ [-eps, eps]^784`. The candidate image is `clip(x + δ.reshape, 0, 1)`.
- **Fitness (minimise):** `margin + GA_LAMBDA_L2 * ||x_adv - x||₂`, where `margin = p_true - max_{j≠y} p_j`. The attack succeeds when `margin < 0`.
- **Selection:** tournament selection with k=3, plus elitism (the top 2 are copied unchanged).
- **Crossover:** uniform (each gene from either parent with probability 0.5).
- **Mutation:** each gene, with probability 0.05, gets `N(0, 0.05)` added, then is clipped to `[-eps, eps]`.
- **Initialisation:** each gene is drawn uniformly from `{-eps, 0, +eps}`. Sign-like noise finds attacks faster than small Gaussian noise.
- The whole population is evaluated in one batched oracle call per generation. Stop as soon as the best individual succeeds.

- [ ] **Step 1: Write failing tests.** Use a stub oracle: a linear model `W` (10×784, seeded) followed by softmax.
  - `test_ga_respects_eps_and_range`: `linf(x, x_adv) ≤ eps + 1e-6` and `0 ≤ x_adv ≤ 1`.
  - `test_ga_fools_linear_model`: with eps=0.3, `success is True` on a stub where the attack is possible.
  - `test_ga_query_budget`: `queries ≤ pop * gens`.
  - `test_ga_early_stop_at_generation_zero`: with a stub oracle that always predicts class `(y+1)`, `success is True`, `queries == pop` and `len(history) == 1`.
  - `test_ga_deterministic`: the same seed gives an identical `x_adv`.
  - `test_norms_measured_after_clip`: with x=ones, the positive perturbations are clipped away, so the `linf` computed on the result equals what is actually applied.
- [ ] **Step 2:** Run `pytest tests/test_ga.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `ga_attack`. Using a hand-written NumPy loop is fine and easier to explain in the report than DEAP for vectors. Use `np.random.default_rng(seed)`.
- [ ] **Step 4:** Run the tests. Expected: 6 passed.
- [ ] **Step 5:** Sanity check: run the GA on 5 eval images against `baseline.pt`. Print the success count, mean queries and mean L∞.
- [ ] **Step 6:** Commit: `git commit -m "GA adversarial attack"`

---

### Task 5: GP attack

**Files:**
- Create: `advml/attacks/gp.py`
- Test: `tests/test_gp.py`

**Interfaces:**
- Consumes: `QueryCounter`, `AttackResult`, GP constants
- Produces:
  - `build_pset() -> deap.gp.PrimitiveSetTyped`, with input type `Img` (an ndarray of shape 28×28) and output type `Img`
  - `evolve_program(xs: Tensor[N,1,28,28], ys: Tensor[N], oracle: QueryCounter, eps: float, seed: int) -> tuple[PrimitiveTree, list[float]]`: the best tree plus the best fitness per generation
  - `apply_program(tree, x: Tensor[N,1,28,28], eps: float) -> Tensor[N,1,28,28]`: runs the tree on each image, then projects the result: `x_adv = clip(x + clip(P(x) - x, -eps, eps), 0, 1)`
  - `program_to_str(tree) -> str`: a readable nested expression

**Primitive set (7 image operations + typed constants):**

| Primitive | Signature | Operation |
|---|---|---|
| `blur` | Img→Img | 3×3 mean filter |
| `sharpen` | Img→Img | unsharp mask (`2x − blur(x)`) |
| `brightness` | Img, Float→Img | `x + c` |
| `contrast` | Img, Float→Img | `(x − 0.5)·c + 0.5` |
| `shift` | Img, Int→Img | roll by k pixels (k ∈ {-2..2}) along x |
| `stripes` | Img, Int→Img | add ±0.5 vertical stripe pattern of period k |
| `blend` | Img, Img→Img | `(a + b)/2` |

Terminals: the input image `x`, plus ephemeral constants: `Float` drawn from U(-1, 2) and `Int` drawn from {-2..2} (for `stripes`, using `abs(k)+2`). Every primitive clips its output to `[0,1]` and applies `nan_to_num`.

**Fitness (maximise):** `ASR_on_evolve_set + 0.1 * mean(clip(-margin, 0, 1)) − GP_PARSIMONY * len(tree)`. The second term rewards getting close to an attack. Use DEAP `gp.genHalfAndHalf` (depth 1–4), tournament selection (k=5), `cxOnePoint`, `mutUniform`, and `staticLimit(height, GP_MAX_DEPTH)` on both crossover and mutation.

- [ ] **Step 1: Write failing tests:**
  - `test_pset_has_at_least_five_image_primitives`: the count of primitives that return `Img` is ≥ 5.
  - `test_primitives_preserve_shape_and_range`: each primitive applied to `rand(28,28)` returns shape (28,28) with values in `[0,1]`.
  - `test_primitives_finite_on_edge_inputs`: `contrast(x, 0)`, `brightness(x, 2)` and an all-zeros image all give finite outputs.
  - `test_apply_program_respects_eps`: for a random tree, `linf ≤ eps + 1e-6`.
  - `test_identity_program_has_zero_success`: the tree `x` gives ASR 0 on the stub oracle.
  - `test_evolve_improves_on_stub`: on a stub oracle that is sensitive to brightness, the final best fitness is greater than the generation-0 best fitness.
  - `test_program_to_str_readable`: the result contains primitive names such as `blur(`.
- [ ] **Step 2:** Run `pytest tests/test_gp.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `gp.py`. Evaluate the whole evolve set per individual in one batched oracle call.
- [ ] **Step 4:** Run the tests. Expected: 7 passed.
- [ ] **Step 5:** Sanity check: run `evolve_program` against the baseline with `GP_GENS=5`, then print the best program and its ASR on the eval set.
- [ ] **Step 6:** Commit: `git commit -m "GP adversarial transformation programs"`

---

### Task 6: Experiment runner and figures

**Files:**
- Create: `advml/viz.py`, `scripts/run_experiments.py`
- Test: `tests/test_runner_smoke.py`

**Interfaces:**
- Consumes: everything above
- Produces:
  - `run_all(n_eval: int, ga_gens: int, gp_gens: int, eps: float, out_dir: Path) -> dict`, which writes `metrics.json` and `metrics.csv`
  - `viz.plot_examples(x, x_adv, path)`: a 3-row grid showing original / adversarial / amplified difference (|δ|×5) with predicted labels
  - `viz.plot_curve(history, path, title)`: the GA and GP convergence curves
  - `viz.plot_summary_bars(metrics, path)`: adversarial accuracy per model × attack

**Experiment matrix:**

| Target | Clean acc (full test set) | GA attack | GP attack (evolved on that target) | Transfer: baseline's adv. examples → target |
|---|---|---|---|---|
| Baseline (SmallCNN) | ✓ | ✓ | ✓ | n/a |
| WideCNN, MLP (individual members) | ✓ | – | – | ✓ |
| Ensemble (soft vote) | ✓ | ✓ | ✓ | ✓ |
| Ensemble (hard vote) | ✓ | – | – | ✓ |

For each attack, the runner records: adversarial accuracy, ASR and its denominator, mean/median L∞ and L2, mean/median/total queries, and wall-clock seconds. It also saves the best GP program string to `gp_program_<target>.txt`.

- [ ] **Step 1: Write failing test** `test_runner_smoke`: `run_all(n_eval=4, ga_gens=2, gp_gens=2, eps=0.1, out_dir=tmp_path)` creates `metrics.json` with keys `baseline` and `ensemble_soft`, each holding `ga` and `gp` entries with all of the metric fields listed above. At least one `.png` file must exist. Weights are loaded from `models/`; skip the test if they're missing.
- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement `viz.py` and `run_experiments.py`. The CLI flags are `--eps`, `--n-eval` and `--quick`.
- [ ] **Step 4:** Run the test. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -m "experiment runner and figures"`

---

### Task 7: Full run and results check

- [ ] **Step 1:** Run `python scripts/run_experiments.py --eps 0.1`. Expected runtime on CPU is roughly 20–60 minutes, most of it the GA on 100 images × 2 targets.
- [ ] **Step 2:** Check that `results/metrics.json` exists and that the baseline GA ASR is > 0. If the GA ASR is near 0 at eps 0.1, rerun with `--eps 0.2` and report both.
- [ ] **Step 3 (optional):** Run the eps sweep `0.05 / 0.1 / 0.2` for the ASR-vs-eps plot.
- [ ] **Step 4:** Run `pytest -v`. Expected: all tests pass.
- [ ] **Step 5:** Commit: `git commit -m "full experimental results"`

---

## Report checklist (the student writes this; mapped to the spec)

- Dataset choice and justification, with citation (Part 1)
- Baseline architecture and test accuracy (Part 1)
- GA: chromosome, fitness, operators and their justification, eps, queries (Part 2)
- GP: terminals, the 7 functions, fitness and parsimony, the best program printed and explained, held-out results (Part 3)
- Ensemble: members, soft vs. hard voting, clean and adversarial accuracy vs. baseline (Part 4)
- Results table and figures: ASR, adversarial accuracy, L∞/L2, queries, example images (Part 5)
- Seeds, parameters, test/evolve separation, limitations (Section 6)
