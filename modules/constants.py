from pathlib import Path
import sys
import os

PROJECT_ROOT = Path.cwd().parent

DATA_DIR = Path("../data")
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

for dir in [INTERIM_DIR, PROCESSED_DIR, MODELS_DIR]:
    if not dir.exists():
        dir.mkdir()

RAW_DATA = RAW_DIR / "rent_v24.csv"
TEST_DATA = INTERIM_DIR / "test.csv"
VAL_DATA = INTERIM_DIR / "val.csv"
TRAIN_DATA = INTERIM_DIR / "train.csv"

# журнал кладём вне data/, потому что папка data/ в .gitignore
LOG_DIR = PROJECT_ROOT / "log"
if not LOG_DIR.exists():
    LOG_DIR.mkdir()
LOG_PATH = LOG_DIR / "cleaning_log.csv"

RANDOM_STATE = 42
