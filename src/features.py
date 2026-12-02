"""Engineered features (the original notebook only encoded categoricals)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED = [
    "OrdersPerMonth",
    "CashbackPerOrder",
    "CouponRate",
    "EngagementScore",
    "IsInactive",
    "IsNewCustomer",
    "ComplaintLowSatisfaction",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds ratio / flag features. Stateless, so it is leak-free inside a Pipeline."""

    inactive_days = 7
    new_customer_months = 3

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        tenure = X["Tenure"].astype(float)
        orders = X["OrderCount"].astype(float)

        X["OrdersPerMonth"] = orders / (tenure + 1)
        X["CashbackPerOrder"] = X["CashbackAmount"] / (orders + 1)
        X["CouponRate"] = X["CouponUsed"] / (orders + 1)
        X["EngagementScore"] = X["HourSpendOnApp"] * X["NumberOfDeviceRegistered"]
        X["IsInactive"] = (X["DaySinceLastOrder"] > self.inactive_days).astype(float)
        X["IsNewCustomer"] = (tenure <= self.new_customer_months).astype(float)
        X["ComplaintLowSatisfaction"] = (
            (X["Complain"] == 1) & (X["SatisfactionScore"] <= 2)
        ).astype(float)
        # keep NaN where inputs were missing so the imputer can handle them
        X.loc[X[["Tenure", "OrderCount"]].isna().any(axis=1), "OrdersPerMonth"] = np.nan
        return X
