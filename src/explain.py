"""Explainability: permutation importance (always) and SHAP (if installed)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import FIGURES_DIR, RANDOM_STATE


def permutation_importance_report(pipe, X_test, y_test, top=15) -> pd.DataFrame:
    """Importance of the *raw input columns* (the pipeline is evaluated end-to-end)."""
    res = permutation_importance(
        pipe, X_test, y_test, scoring="average_precision",
        n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
    df = (pd.DataFrame({"feature": X_test.columns,
                        "importance": res.importances_mean,
                        "std": res.importances_std})
          .sort_values("importance", ascending=False).reset_index(drop=True))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    d = df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(d["feature"], d["importance"], xerr=d["std"])
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.set_title("Permutation importance (test set)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=130)
    plt.close(fig)
    return df


def shap_summary(pipe, X_sample):
    """Optional SHAP beeswarm for tree models. Skipped silently if shap is missing."""
    try:
        import shap
    except ImportError:
        return False
    model = pipe.named_steps["model"]
    try:
        Xt = pipe[:-1].transform(X_sample)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
        names = pipe.named_steps["prep"].get_feature_names_out()
        explainer = shap.Explainer(model, Xt)
        values = explainer(Xt)
        vals = values.values
        if vals.ndim == 3:  # (n, features, classes) -> churn class
            vals = vals[:, :, 1]
        shap.summary_plot(vals, Xt, feature_names=names, show=False)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=130)
        plt.close()
        return True
    except Exception as e:  # SHAP can be fussy about model types
        print(f"SHAP skipped: {e}")
        return False
