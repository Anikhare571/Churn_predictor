"""Central configuration for the churn project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Put the Kaggle file here (E Commerce Dataset.xlsx) or pass --data to train.py
DEFAULT_DATA_FILES = [
    DATA_DIR / "E Commerce Dataset.xlsx",
    DATA_DIR / "E Commerce Dataset.csv",
    ROOT / "E Commerce Dataset.xlsx",
]

MODEL_PATH = MODELS_DIR / "churn_pipeline.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"

TARGET = "Churn"
ID_COL = "CustomerID"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Columns with a few numeric levels are kept numeric (they are ordinal / flags)
CATEGORICAL_COLS = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
]

# Same label clean-up the original notebook started (Mobile -> Mobile Phone),
# extended to the other duplicated categories in the dataset.
CATEGORY_FIXES = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone", "Mobile": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
}

# Assumptions for the business cost-benefit analysis (edit to match reality)
OFFER_COST = 10.0          # cost of one retention offer (coupon, call, ...)
CUSTOMER_VALUE = 120.0     # revenue kept if a churner is saved
OFFER_SUCCESS_RATE = 0.30  # share of at-risk customers an offer actually saves
