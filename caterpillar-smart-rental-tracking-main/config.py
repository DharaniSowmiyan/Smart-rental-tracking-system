from pathlib import Path
import datetime as dt

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "rental.db"
SCHEMA_PATH = ROOT / "data" / "schema.sql"
ARTIFACTS = ROOT / "artifacts"

# ---- the one cut date -------------------------------------------------
SIM_START = dt.date(2024, 1, 1)     
HISTORY_END = dt.date(2025, 10, 31)
REPLAY_START = dt.date(2025, 11, 1)
SIM_END = dt.date(2025, 12, 31)

# ---- world ------------------------------------------------------------
SITES = ["S001", "S002", "S003", "S004", "S005", "S006"]
TYPES = ["Excavator", "Crane", "Bulldozer", "Grader"]
FLEET_MIX = {"Excavator": 20, "Bulldozer": 12, "Grader": 10, "Crane": 8}
RATE_PER_DAY = {"Excavator": 8000, "Crane": 15000,
                "Bulldozer": 7000, "Grader": 5000}
SEED = 42

# ---- thresholds -------------------------------------------------------
UNDERUTIL_FRACTION = 0.50      # below 50% of that type's median
UNDERUTIL_SUSTAIN_DAYS = 5
DUE_SOON_DAYS = 3
LONG_UNRENTED_DAYS = 14
BAND_PERCENTILE = 99           # cutoff from historical distances
MIN_ROWS_FOR_CLOUD = 30        # else fall back to per-field bands
ANOMALY_SUSTAIN_DAYS = 2

# ---- forecasting ------------------------------------------------------
FORECAST_HORIZON_WEEKS = 2