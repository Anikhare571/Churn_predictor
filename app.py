"""Streamlit demo:  streamlit run app.py   (run `python -m src.train` first)."""
import json

import streamlit as st

from src.config import FIGURES_DIR, METRICS_PATH, MODEL_PATH
from src.predict import load_model, predict_one

st.set_page_config(page_title="E-commerce Churn Predictor", layout="wide")
st.title("E-commerce Customer Churn Predictor")

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()


@st.cache_resource
def get_bundle():
    return load_model()


bundle = get_bundle()
tab_pred, tab_perf = st.tabs(["Predict", "Model performance"])

with tab_pred:
    c1, c2, c3 = st.columns(3)
    with c1:
        tenure = st.number_input("Tenure (months)", 0, 70, 6)
        device = st.selectbox("Preferred login device", ["Mobile Phone", "Computer"])
        city = st.selectbox("City tier", [1, 2, 3])
        wh = st.number_input("Warehouse to home (km)", 1, 150, 15)
        pay = st.selectbox("Preferred payment mode", [
            "Debit Card", "UPI", "Credit Card", "Cash on Delivery", "E wallet"])
        gender = st.selectbox("Gender", ["Female", "Male"])
    with c2:
        hours = st.number_input("Hours spent on app", 0, 6, 3)
        devices = st.number_input("Devices registered", 1, 10, 3)
        cat = st.selectbox("Preferred order category", [
            "Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"])
        sat = st.slider("Satisfaction score", 1, 5, 3)
        marital = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
        addr = st.number_input("Number of addresses", 1, 25, 3)
    with c3:
        complain = st.selectbox("Complained last month?", [0, 1],
                                format_func=lambda v: "Yes" if v else "No")
        hike = st.number_input("Order amount hike from last year (%)", 0, 50, 15)
        coupon = st.number_input("Coupons used", 0, 20, 1)
        orders = st.number_input("Order count", 0, 50, 2)
        days = st.number_input("Days since last order", 0, 60, 5)
        cash = st.number_input("Cashback amount", 0.0, 500.0, 150.0)

    if st.button("Predict churn risk", type="primary"):
        record = {
            "Tenure": tenure, "PreferredLoginDevice": device, "CityTier": city,
            "WarehouseToHome": wh, "PreferredPaymentMode": pay, "Gender": gender,
            "HourSpendOnApp": hours, "NumberOfDeviceRegistered": devices,
            "PreferedOrderCat": cat, "SatisfactionScore": sat,
            "MaritalStatus": marital, "NumberOfAddress": addr, "Complain": complain,
            "OrderAmountHikeFromlastYear": hike, "CouponUsed": coupon,
            "OrderCount": orders, "DaySinceLastOrder": days, "CashbackAmount": cash,
        }
        out = predict_one(bundle, record)
        st.metric("Churn probability", f"{out['churn_probability']:.1%}")
        st.write(f"**Risk tier:** {out['risk_tier']}")
        st.write(f"**Suggested action:** {out['recommended_action']}")

with tab_perf:
    if METRICS_PATH.exists():
        rep = json.loads(METRICS_PATH.read_text())
        st.write(f"Best model: **{rep['best_model']}**")
        st.json(rep["test_metrics"])
        st.write("Top drivers:", ", ".join(rep["top_features"]))
        camp = rep["campaign"]
        st.write(f"Most profitable campaign: target the top "
                 f"{camp['target_top_fraction']:.0%} riskiest customers "
                 f"(expected profit {camp['expected_profit']}, under assumptions "
                 f"{camp['assumptions']}).")
    for img in ["roc_curve", "pr_curve", "feature_importance", "lift_by_decile",
                "campaign_profit", "shap_summary"]:
        f = FIGURES_DIR / f"{img}.png"
        if f.exists():
            st.image(str(f), caption=img.replace("_", " ").title(), width=520)
