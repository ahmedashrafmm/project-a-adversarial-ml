# Adversarial Attacks and Robustness Evaluation (Project A)

**Author:** Ahmed Ashraf Mohamed (ID 320230075)

This project attacks image classifiers with a **Genetic Algorithm (GA)** and with **Genetic Programming (GP)**, and tests whether an **ensemble** of classifiers is more robust. It uses Fashion-MNIST.

The full write-up is in [`Project_A_Report.docx`](Project_A_Report.docx).

## Results at a glance

Attack success rate: the share of correctly classified images that each attack made the model get wrong. Measured on 100 test images with a perturbation limit of L∞ ≤ 0.1.

| Model | Clean accuracy | Random, 1 try | GP (1 query, unseen images) | Random search (≤ 5,000 queries) | GA (≤ 5,000 queries) |
|---|---|---|---|---|---|
| Baseline CNN | 90.7% | 8% | 37% | 48% | **86%** |
| WideCNN | 92.7% | 21% | 55% | 66% | **91%** |
| MLP | 87.1% | 10% | 38% | 26% | **76%** |
| Ensemble (soft vote) | 91.9% | 8% | 32% | 38% | **81%** |

- **GA vs random search:** the GA is the strongest attack on every model and beats random search with the same query budget.
- **GP vs random noise at equal cost:** each GP program is evolved once, then costs 1 query per new image. At that cost it is 2.5–4.7× more successful than one random-noise try.
- **Ensemble:** it is more robust than both CNNs while keeping high clean accuracy, but a direct GA attack still fools it on 81% of images.

Every attack is **black-box**: it only sees the model's output probabilities, and each image sent to the model counts as one query. The attacks therefore run unchanged against a single model or the ensemble.

## Setup

Requires Python 3.11 or newer. A CPU is enough.

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

## How to run

```bash
# 1. Train the three models and fix the evaluation sets (about 10 minutes on CPU)
.venv/bin/python scripts/train_models.py

# 2. Run every attack on every model and write all metrics and figures (about 15 minutes)
.venv/bin/python scripts/run_experiments.py --eps 0.1

# 3. Success-rate-vs-queries figure, from the saved per-image results (a few seconds)
.venv/bin/python scripts/plot_success_vs_queries.py

# Optional: another perturbation limit (results go to results/eps_0.2/)
.venv/bin/python scripts/run_experiments.py --eps 0.2

# Quick check with small budgets (results go to results/quick/)
.venv/bin/python scripts/run_experiments.py --quick

# Tests
.venv/bin/python -m pytest
```

## Project layout

| Path | Contents |
|---|---|
| `advml/config.py` | All settings: seed, eps, GA/GP parameters, set sizes |
| `advml/data.py` | Fashion-MNIST loading; selects the fixed eval set and the GP evolve set |
| `advml/models.py` | `SmallCNN` (baseline), `WideCNN`, `MLP`; training; `to_oracle` (model → probabilities) |
| `advml/oracle.py` | `QueryCounter`: counts every image sent to a model |
| `advml/ensemble.py` | Soft voting (average probabilities) and hard voting (majority label) |
| `advml/attacks/random_noise.py` | Baseline attack: random ±eps noise, same query budget as the GA |
| `advml/attacks/ga.py` | GA attack (one search per image) |
| `advml/attacks/gp.py` | GP attack (one evolved image-transformation program for all images) |
| `advml/metrics.py` | L∞ / L2 norms, accuracy, attack success rate |
| `advml/viz.py` | Example images, convergence curves, summary chart |
| `scripts/` | `train_models.py`, `run_experiments.py`, `plot_success_vs_queries.py` |
| `Project_A_Report.docx` | The project report |
| `tests/` | Unit tests plus an end-to-end smoke test |

## Experimental setup

- **Dataset:** Fashion-MNIST: 28×28 grayscale images, 10 classes, 60,000 training and 10,000 test images. Pixels are scaled to [0, 1].
- **Models:**

  | Model | Architecture | Seed |
  |---|---|---|
  | Baseline `SmallCNN` | 2 conv layers | 42 |
  | `WideCNN` | 3 conv layers with dropout | 43 |
  | `MLP` | fully connected | 44 |

  All three are trained for 5 epochs with Adam (lr 1e-3, batch 128). The ensemble combines all three.
- **Eval set:** 100 test images the baseline classifies correctly, chosen with seed 42. Every attack on every model uses exactly these images.
- **GP evolve set:** 100 other correctly classified test images. GP evolves only on these and is reported on the unseen eval set.
- **Perturbation limit:** L∞ ≤ eps (0.1 by default) for every attack, followed by clipping to [0, 1]. Norms are measured on the final image.
- **Attack success rate (ASR):** counts only images the target model classifies correctly before the attack. The denominator is reported with every ASR.

### Random-noise baseline attack
- Each try adds random ±eps to every pixel.
- It has the same budget as the GA (5,000 queries) and stops at the first success.
- It shows how much of each attack's success is due to search rather than noise.
- **Equal-cost check for GP (`random_1try`):** one random ±eps pattern per image (1 query, the same as applying an evolved GP program), repeated 20 times. The mean and standard deviation of the success rate are reported.

### GA attack (`advml/attacks/ga.py`)
- **Chromosome:** a perturbation δ ∈ [−eps, eps]^784, one gene per pixel.
- **Fitness (minimised):** `margin + 0.01·‖x_adv − x‖₂`, where `margin = p(true class) − max p(other class)`. The attack succeeds when the margin is below 0.
- **Selection:** tournament selection (k = 3) plus elitism (the 2 best are kept).
- **Crossover:** uniform.
- **Mutation:** Gaussian (p = 0.05, σ = 0.05).
- **Budget:** population 50, at most 100 generations (≤ 5,000 queries per image). The search stops at the first success.

### GP attack (`advml/attacks/gp.py`)
- **Program:** a strongly typed tree that maps an image to an image.
- **Image functions (7):** `blur`, `sharpen`, `brightness`, `contrast`, `shift`, `stripes`, `blend`.
- **Terminals:** the input image `x`, random float constants and random integer constants.
- **Projection:** the program's output is projected into the same eps limit as the other attacks.
- **Fitness (maximised):** `ASR + 0.1·closeness − 0.002·program size`, measured over all 100 evolve images. The size penalty, plus a maximum depth of 8, discourages unnecessarily complex programs.
- **Search settings:** population 100, 40 generations, tournament selection (k = 5), one-point crossover, uniform subtree mutation.
- **Cost:** evolution is a one-off cost (`evolve_queries`). After that, attacking a new image costs 1 query.

### Ensemble
- **Soft voting:** averages the three models' probabilities. It is attacked directly by every attack.
- **Hard voting:** takes the majority label; ties go to the most confident model. It outputs only labels, which gives the GA no signal to follow, so it is evaluated with adversarial examples transferred from the baseline.
- **Comparison:** each member (baseline, WideCNN, MLP) is also attacked directly, so the ensemble can be compared with every component.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `metrics.json`, `metrics.csv` | Every number: clean accuracy, adversarial accuracy, ASR (with denominator), L∞/L2 (all images and successful only), queries, runtime, GP programs and evolve-set ASR, transfer results |
| `per_image_<model>.json` | Per-image success and query counts for each attack |
| `gp_program_<model>.txt` | The best evolved GP program for each model |
| `adv_<model>.pt` | The adversarial images (PyTorch tensors) |
| `figures/` | Original / adversarial / difference examples for every attack and model, GA and GP convergence curves, summary accuracy chart, success rate vs queries (`success_vs_queries.png`) |
| `eval_indices.json`, `evolve_indices.json`, `clean_accuracy.json` | Written by `train_models.py` |

## Reproducibility

Every entry point fixes the seed to 42 (Python `random`, NumPy and PyTorch). Each GA and random attack uses seed 42 plus the image index. Rerunning the same commands gives the same numbers.

## Known limitations

- **GA perturbation size:** the GA starts from ±eps noise and stops at the first success. It has no step that shrinks the perturbation afterwards, so L∞ is usually exactly eps.
- **Transfer results:** the baseline is one of the ensemble's three members, which makes transfer from the baseline to the ensemble easier.
- **Hard-vote ensemble:** it is not attacked directly (see above).
- **GP fitness:** the GP fitness curve shows fitness, not ASR. A program that changes nothing scores about 0.01 because of the closeness term.

## References

- H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747, 2017.
- F.-A. Fortin et al. *DEAP: Evolutionary Algorithms Made Easy.* Journal of Machine Learning Research 13, 2012.
- A. Paszke et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019.
