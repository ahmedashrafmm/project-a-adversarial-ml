"""All experiment constants in one place (see the plan's Global Constraints)."""
from pathlib import Path

SEED = 42
EPS = 0.1  # L-infinity perturbation limit, pixels in [0, 1]

N_EVAL = 100    # fixed attack set, correctly classified by the baseline
N_EVOLVE = 100  # separate set used only to evolve GP programs

# Genetic Algorithm
GA_POP = 50
GA_GENS = 100
GA_TOURNAMENT = 3
GA_ELITE = 2
GA_MUT_PROB = 0.05
GA_MUT_SIGMA = 0.05
GA_LAMBDA_L2 = 0.01

# Genetic Programming
GP_POP = 100
GP_GENS = 40
GP_MAX_DEPTH = 8
GP_PARSIMONY = 0.002

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
