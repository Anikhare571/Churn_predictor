"""Cost-benefit view: who should we send a retention offer to?"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import (CUSTOMER_VALUE, FIGURES_DIR, OFFER_COST,
                     OFFER_SUCCESS_RATE)


def net_benefit_curve(y_true, proba, offer_cost=OFFER_COST,
                      customer_value=CUSTOMER_VALUE,
                      success_rate=OFFER_SUCCESS_RATE):
    """Expected profit of targeting the top-k% riskiest customers.

    Each targeted customer costs `offer_cost`. If they are a real churner, the
    offer saves them with probability `success_rate`, worth `customer_value`.
    """
    y = np.asarray(y_true)
    order = np.argsort(-np.asarray(proba))
    y_sorted = y[order]
    n = len(y)
    ks = np.arange(1, n + 1)
    saved = np.cumsum(y_sorted) * success_rate * customer_value
    cost = ks * offer_cost
    profit = saved - cost
    return ks / n, profit


def best_targeting(y_true, proba, **kw) -> dict:
    frac, profit = net_benefit_curve(y_true, proba, **kw)
    i = int(np.argmax(profit))
    return {
        "target_top_fraction": round(float(frac[i]), 3),
        "expected_profit": round(float(profit[i]), 2),
        "customers_targeted": int(i + 1),
        "assumptions": {
            "offer_cost": kw.get("offer_cost", OFFER_COST),
            "customer_value": kw.get("customer_value", CUSTOMER_VALUE),
            "offer_success_rate": kw.get("success_rate", OFFER_SUCCESS_RATE),
        },
    }


def save_profit_plot(y_true, proba):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    frac, profit = net_benefit_curve(y_true, proba)
    i = int(np.argmax(profit))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(frac * 100, profit)
    ax.axvline(frac[i] * 100, color="gray", ls="--",
               label=f"Best: top {frac[i]*100:.0f}%")
    ax.set_xlabel("% of customers targeted (highest risk first)")
    ax.set_ylabel("Expected profit"); ax.set_title("Retention campaign profit")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "campaign_profit.png", dpi=130); plt.close(fig)
