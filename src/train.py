"""Train, compare, tune, evaluate and save the churn model.

Usage:
    python -m src.train                      # uses data/E Commerce Dataset.xlsx
    python -m src.train --data path/to/file  # custom path
    python -m src.train --tune               # randomized hyper-parameter search
"""
import argparse
import json

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate,
                                     train_test_split)

from . import business, evaluate, explain, segments
from .config import (METRICS_PATH, MODEL_PATH, MODELS_DIR, RANDOM_STATE,
                     REPORTS_DIR, TARGET, TEST_SIZE)
from .data import clean, load_data
from .pipeline import PARAM_SPACES, build_pipeline, get_models


def main(data_path=None, tune=False):
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = clean(load_data(data_path))
    X, y = df.drop(columns=TARGET), df[TARGET].astype(int)
    print(f"Data: {X.shape[0]} rows, {X.shape[1]} features, churn rate {y.mean():.1%}")

    # 1) Stratified split BEFORE any resampling / scaling / encoding
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    # 2) Compare models with stratified CV on the training set only
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1",
               "recall": "recall"}
    rows = []
    for name, model in get_models().items():
        res = cross_validate(build_pipeline(model), X_tr, y_tr, cv=cv, scoring=scoring)
        row = {"model": name}
        row.update({k: round(float(res[f"test_{k}"].mean()), 4) for k in scoring})
        rows.append(row)
        print(row)
    comparison = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    best_name = comparison.iloc[0]["model"]
    print(f"\nBest model by CV PR-AUC: {best_name}")

    best_pipe = build_pipeline(get_models()[best_name])

    # 3) Optional hyper-parameter tuning (randomized search, 15 candidates)
    if tune and best_name in PARAM_SPACES:
        search = RandomizedSearchCV(
            best_pipe, PARAM_SPACES[best_name], n_iter=15, cv=cv,
            scoring="average_precision", random_state=RANDOM_STATE, n_jobs=1)
        search.fit(X_tr, y_tr)
        best_pipe = search.best_estimator_
        print("Best params:", search.best_params_)

    # 4) Threshold chosen on out-of-fold train predictions (never on test)
    oof = cross_val_predict(clone(best_pipe), X_tr, y_tr, cv=cv,
                            method="predict_proba")[:, 1]
    threshold = evaluate.best_f1_threshold(y_tr, oof)

    # 5) Final fit and honest evaluation on the untouched test set
    best_pipe.fit(X_tr, y_tr)
    proba = best_pipe.predict_proba(X_te)[:, 1]
    metrics = evaluate.compute_metrics(y_te, proba, threshold)
    print("\nTest metrics:", metrics)

    evaluate.save_plots(y_te, proba, threshold)
    business.save_profit_plot(y_te, proba)
    importance = explain.permutation_importance_report(best_pipe, X_te, y_te)
    explain.shap_summary(best_pipe, X_te.sample(min(500, len(X_te)), random_state=0))
    seg = segments.build_segments(X, y)
    seg.to_csv(REPORTS_DIR / "customer_segments.csv")
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    report = {
        "best_model": best_name,
        "test_metrics": metrics,
        "lift_by_decile": evaluate.lift_table(y_te, proba),
        "campaign": business.best_targeting(y_te, proba),
        "top_features": importance.head(10)["feature"].tolist(),
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2))

    # 6) Refit on all data for deployment, keep the threshold
    final = clone(best_pipe).fit(X, y)
    joblib.dump({"pipeline": final, "threshold": threshold,
                 "feature_columns": list(X.columns), "model_name": best_name,
                 "metrics": metrics}, MODEL_PATH)
    print(f"\nSaved model -> {MODEL_PATH}\nReports -> {REPORTS_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    main(a.data, a.tune)
