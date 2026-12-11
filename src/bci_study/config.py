"""Configuration constants and locked experimental parameters."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "eegmmidb"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

MASTER_SEED = 42
DEV_FRACTION = 0.30

# PhysioNet EEGMMIDB imagery runs only (exclude baseline 1-2 and real movement 3,5,7,9,11,13)
IMAGERY_RUNS_LR = (4, 8, 12)   # T1 = left_fist, T2 = right_fist
IMAGERY_RUNS_FF = (6, 10, 14)  # T1 = both_fists, T2 = both_feet
ALL_IMAGERY_RUNS = (4, 6, 8, 10, 12, 14)

CLASS_NAMES = ("left_fist", "right_fist", "both_fists", "both_feet")
NAVIGATION_MAP = {
    "left_fist": "up",
    "right_fist": "down",
    "both_feet": "select",
    "both_fists": "cancel_undo",
}

EXPECTED_SFREQ = 160.0
EXPECTED_N_EEG_CHANNELS = 64

# Epoch timing (seconds relative to cue onset T1/T2)
TMIN = 0.0
TMAX = 4.0
MIN_TRIALS_PER_CLASS = 15
MIN_CUE_DURATION_SEC = 3.5
