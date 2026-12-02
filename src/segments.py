"""Named customer segments (extends the notebook's K-Means idea)."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE
from .features import FeatureEngineer

SEG_FEATURES = ["Tenure", "OrdersPerMonth", "EngagementScore",
                "CashbackAmount", "DaySinceLastOrder", "SatisfactionScore"]

ACTIONS = {
    "high": "Immediate win-back offer + personal outreach",
    "medium": "Targeted coupon / loyalty reminder",
    "low": "Keep engaged; upsell and referral programme",
}


def build_segments(X: pd.DataFrame, y: pd.Series, k: int = 4) -> pd.DataFrame:
    """Cluster customers and describe each cluster with a name and an action."""
    feats = FeatureEngineer().transform(X)[SEG_FEATURES]
    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(feats))
    labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(Z)

    d = feats.copy()
    d["segment_id"] = labels
    d["Churn"] = y.values
    summary = d.groupby("segment_id").agg(
        customers=("Churn", "size"),
        churn_rate=("Churn", "mean"),
        avg_tenure=("Tenure", "mean"),
        orders_per_month=("OrdersPerMonth", "mean"),
        engagement=("EngagementScore", "mean"),
        days_since_last_order=("DaySinceLastOrder", "mean"),
        satisfaction=("SatisfactionScore", "mean"),
    )

    med = summary[["avg_tenure", "engagement"]].median()
    overall = y.mean()
    names, actions = [], []
    for _, r in summary.iterrows():
        tenure = "Longer-tenure" if r["avg_tenure"] >= med["avg_tenure"] else "Shorter-tenure"
        engage = "engaged" if r["engagement"] >= med["engagement"] else "low-engagement"
        names.append(f"{tenure}, {engage}")
        level = ("high" if r["churn_rate"] > overall * 1.25
                 else "low" if r["churn_rate"] < overall * 0.75 else "medium")
        actions.append(ACTIONS[level])
    summary["name"] = names
    summary["recommended_action"] = actions
    return summary.round(3).sort_values("churn_rate", ascending=False)
