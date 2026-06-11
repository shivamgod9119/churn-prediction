"""Central configuration: paths, columns, and model hyperparameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
MODEL_PATH = ROOT / "models" / "churn_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
REPORTS_DIR = ROOT / "reports"

TARGET = "Churn"
DROP_COLS = ["customerID"]

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Columns that are numeric in the raw data
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
