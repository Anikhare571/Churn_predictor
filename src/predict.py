"""Score raw customer records with the saved pipeline."""
import joblib
import pandas as pd

from .config import MODEL_PATH
from .data import normalize_categories

TIERS = [(0.7, "High"), (0.4, "Medium"), (0.0, "Low")]
ACTIONS = {
    "High": "Send a retention offer and follow up personally.",
    "Medium": "Send a targeted coupon or loyalty reminder.",
    "Low": "No action needed; keep engaged.",
}


def load_model(path=MODEL_PATH) -> dict:
    return joblib.load(path)  # {"pipeline", "threshold", "feature_columns", ...}


def risk_tier(p: float) -> str:
    for cut, name in TIERS:
        if p >= cut:
            return name
    return "Low"


def predict_frame(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    X = normalize_categories(df)[bundle["feature_columns"]]
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    out = df.copy()
    out["churn_probability"] = proba.round(4)
    out["predicted_churn"] = (proba >= bundle["threshold"]).astype(int)
    out["risk_tier"] = [risk_tier(p) for p in proba]
    return out


def predict_one(bundle: dict, record: dict) -> dict:
    row = predict_frame(bundle, pd.DataFrame([record])).iloc[0]
    tier = row["risk_tier"]
    return {
        "churn_probability": float(row["churn_probability"]),
        "predicted_churn": int(row["predicted_churn"]),
        "risk_tier": tier,
        "recommended_action": ACTIONS[tier],
    }
