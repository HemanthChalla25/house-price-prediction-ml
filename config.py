"""Central configuration for the project.

Keeping every setting in one place means experiments are reproducible and
nothing is hard-coded deep inside the code.
"""
from pathlib import Path

# ----- Paths -----
ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"
README_PATH = ROOT_DIR / "README.md"

# ----- Reproducibility -----
SEED = 42

# ----- Data split -----
TEST_SIZE = 0.2

# ----- From-scratch linear regression -----
SCRATCH_LEARNING_RATE = 0.1
SCRATCH_EPOCHS = 1000

# ----- Evaluation -----
CV_FOLDS = 5

# ----- Dataset columns -----
TARGET_NAME = "MedHouseVal"
