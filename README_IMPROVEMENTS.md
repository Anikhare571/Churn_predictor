# Improvements added on top of the original notebook

The original notebook (`E_commerce_Retail_User_Churn_.ipynb`)
This folder adds a production-style version of the same project in `src/`, plus an app.

> Credit: the original notebook and dataset come from the public
> `Khizer-Data/Churn-Prediction-Ecommerce-ML` repo and the Kaggle "E-commerce customer churn"
> dataset. Everything listed below was added on top of it.

## What was added and why

| Area | Notebook | Added here |
|---|---|---|
| Split | K-Fold loop, last fold kept | Stratified train/test split first |
| Imbalance | SMOTE on the training fold | Class weights inside each CV fold (no leakage) |
| Preprocessing | Rows with nulls dropped, `LabelEncoder` | Median/mode imputation, scaling, one-hot encoding in one `Pipeline` |
| Category clean-up | Only Mobile -> Mobile Phone | Also Phone, CC, COD duplicates merged |
| Features | Encoding only | 7 engineered features (`src/features.py`) |
| PCA | Always applied | Removed; the models work on the real features so results are explainable |
| Models | Several, scored on test | Compared by CV (ROC-AUC, PR-AUC, F1, recall); optional `--tune` |
| Threshold | Fixed 0.5 | Chosen on out-of-fold predictions, never on the test set |
| Metrics | Accuracy/F1 | + ROC-AUC, PR-AUC, lift by risk decile, plots |
| Explainability | None | Permutation importance, SHAP if installed |
| Business view | Text insights | Campaign profit curve, named segments with actions |
| Prediction | Raw values sent through PCA | `predict_one()` takes a raw customer dict |
| Demo | None | Streamlit app (`app.py`) |

### Engineered features
`OrdersPerMonth`, `CashbackPerOrder`, `CouponRate`, `EngagementScore`,
`IsInactive` (>7 days since last order), `IsNewCustomer` (tenure <= 3), `ComplaintLowSatisfaction`.

## How to run
```powershell
pip install -r requirements.txt
# put "E Commerce Dataset.xlsx" in the data/ folder (Kaggle: E-commerce customer churn)
python -m src.train            # add --tune for hyper-parameter search
streamlit run app.py
```
Outputs: `models/churn_pipeline.joblib`, `reports/metrics.json`, `reports/model_comparison.csv`,
`reports/feature_importance.csv`, `reports/customer_segments.csv`, `reports/figures/*.png`.

## Notes
- The campaign cost-benefit numbers use assumptions in `src/config.py` (offer cost, customer
  value, success rate). Change them to realistic values before quoting results.
- Metrics from your real run will differ from the notebook's; quote the numbers from
  `reports/metrics.json`, not from the notebook.
