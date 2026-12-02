"""Leak-free pipeline: feature engineering -> impute/scale/one-hot -> model."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_COLS, RANDOM_STATE
from .features import ENGINEERED, FeatureEngineer

RAW_NUMERIC = [
    "Tenure", "CityTier", "WarehouseToHome", "HourSpendOnApp",
    "NumberOfDeviceRegistered", "SatisfactionScore", "NumberOfAddress",
    "Complain", "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
    "DaySinceLastOrder", "CashbackAmount",
]
NUMERIC_COLS = RAW_NUMERIC + ENGINEERED


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        ("cat", categorical, CATEGORICAL_COLS),
    ])


def build_pipeline(model) -> Pipeline:
    return Pipeline([
        ("features", FeatureEngineer()),
        ("prep", build_preprocessor()),
        ("model", model),
    ])


def get_models() -> dict:
    """Class imbalance is handled with class weights inside each CV fold
    (no SMOTE-before-split leakage)."""
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_STATE),
    }
    try:  # optional, only used if installed
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.1, max_depth=5, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1)
    except ImportError:
        pass
    return models


PARAM_SPACES = {
    "RandomForest": {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "HistGradientBoosting": {
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__max_depth": [None, 4, 6, 8],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__l2_regularization": [0.0, 0.1, 1.0],
    },
    "LogisticRegression": {"model__C": [0.01, 0.1, 1, 10]},
    "XGBoost": {
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.03, 0.1, 0.2],
        "model__n_estimators": [200, 400],
    },
}
