from pathlib import Path


#Configuration des chemins


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"



# 2. Paramètres
WINDOWS = (20, 60, 252)

TRADING_DAYS = 252
MIN_HISTORY = 252

QUANTILES = (5, 25, 50, 75, 90, 95)

ENTRY_PERCENTILE = 90
EXIT_QUANTILE = 0.75