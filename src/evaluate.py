"""Metrics, threshold selection and report plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, average_precision_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from .config import FIGURES_DIR


def best_f1_threshold(y_true, proba) -> float:
    """Pick the threshold with the best F1 (use out-of-fold probabilities, not test)."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.argmax(f1))])


def compute_metrics(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
    }


def lift_table(y_true, proba, bins=10):
    """Churn rate per risk decile (decile 1 = highest predicted risk)."""
    order = np.argsort(-proba)
    y_sorted = np.asarray(y_true)[order]
    base = y_sorted.mean()
    rows = []
    for i, chunk in enumerate(np.array_split(y_sorted, bins), start=1):
        rate = chunk.mean()
        rows.append({"decile": i, "churn_rate": round(float(rate), 4),
                     "lift": round(float(rate / base), 2)})
    return rows


def save_plots(y_true, proba, threshold, tag="test"):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pred = (proba >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_true, proba, ax=ax)
    ax.set_title("ROC curve")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "roc_curve.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_true, proba, ax=ax)
    ax.set_title("Precision-Recall curve")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "pr_curve.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, pred, ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix (threshold={threshold:.2f})")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=130); plt.close(fig)

    p, r, t = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(t, p[:-1], label="Precision"); ax.plot(t, r[:-1], label="Recall")
    ax.axvline(threshold, color="gray", ls="--", label="Chosen threshold")
    ax.set_xlabel("Threshold"); ax.set_title("Threshold trade-off"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "threshold_tradeoff.png", dpi=130); plt.close(fig)

    lt = lift_table(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([r_["decile"] for r_ in lt], [r_["churn_rate"] for r_ in lt])
    ax.axhline(np.mean(y_true), color="red", ls="--", label="Overall churn rate")
    ax.set_xlabel("Risk decile (1 = highest predicted risk)")
    ax.set_ylabel("Actual churn rate"); ax.set_title("Lift by risk decile"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "lift_by_decile.png", dpi=130); plt.close(fig)
