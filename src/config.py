"""Project-wide paths and constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

SEED = 42

KAGGLE_DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
DATASET_VARIANT = "HI-Small"

TRANSACTIONS_CSV = RAW_DIR / f"{DATASET_VARIANT}_Trans.csv"
PATTERNS_TXT = RAW_DIR / f"{DATASET_VARIANT}_Patterns.txt"
TRANSACTIONS_PARQUET = PROCESSED_DIR / f"{DATASET_VARIANT}_transactions.parquet"

# Chronological split. The test set is whatever remains.
TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.2

# The simulator stops generating normal activity after 10 September. The few
# transactions after that are mostly laundering (59% against 0.1% before), so
# keeping them would make the test set unrealistically easy.
SIMULATION_END = "2022-09-11"

FEATURES_PARQUET = PROCESSED_DIR / f"{DATASET_VARIANT}_features.parquet"
RESULTS_DIR = ROOT / "results"
BASELINE_RESULTS = RESULTS_DIR / "baselines.json"

# Trailing windows for the graph features, in hours.
WINDOWS_HOURS = (24, 72)
