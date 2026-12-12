# Digital Payment Fraud Detection System

A machine learning system that scores mobile-money transactions for fraud risk, explains why a transaction looks suspicious, and serves it all through an interactive **Streamlit** monitoring app. Transactions are *flagged for investigation*; the system never declares a customer fraudulent.

**Live app:** https://vamsigavara-digital-payment-fraud-detection.streamlit.app/

> Built during my Data Science internship at Codec Technologies.

## What it does

| Streamlit page | Functionality |
|---|---|
| **Overview** | Transactions screened, detected fraud, fraud rate, false alerts, financial exposure intercepted |
| **Transaction Screening** | Enter a transaction, get a fraud probability, risk tier, recommended action and risk indicators |
| **Fraud Monitoring** | Filter suspicious transactions (caught / false alert / missed), see patterns, explain any row with SHAP |
| **Anomaly Analysis** | Isolation Forest scores, unsupervised vs supervised comparison, unusual transactions the model did not flag |
| **Model Performance** | Model comparison, PR/ROC curves, confusion matrix, SHAP drivers |
| **Batch Detection** | Upload a transaction CSV, download flagged records |

## Pipeline

```
PaySim -> prepare (history features) -> time-based split -> engineered features -> model
                                                                                     |
    Streamlit app  <-  Joblib artifact (pipeline + calibrator)  <-  compare, select, calibrate
```

1. **Data:** [PaySim mobile-money simulation](https://www.kaggle.com/datasets/ealaxi/paysim1): 6.3M transactions over 30 days, about 0.13% fraud. It is **synthetic** data, not real Paytm records.
2. **Feature engineering** (`src/feature_engineering.py`, `src/data_processing.py`):
   - balance changes before/after vs the transaction amount (sender and recipient)
   - amount relative to sender balance, account-emptied flag, empty-recipient flags
   - amount deviation: z-score of the amount within its transaction type (learned on training data only)
   - transaction frequency: earlier transactions by the sender / to the recipient (strictly causal, using only past rows)
   - hour of day, night-time flag, merchant flag
3. **Models compared:** Logistic Regression, Random Forest, XGBoost, XGBoost + SMOTE, LightGBM, Isolation Forest (anomaly detection).
4. **Metrics:** PR-AUC (primary), ROC-AUC, precision, recall, F1, confusion matrix, number of false alerts. Accuracy is deliberately not used.
5. **Explainability:** SHAP on the selected model, turned into plain-English risk indicators.

### Design decisions

- **Time-based split.** Train on the earliest 70% of hours, validate on the next 15%, test on the most recent 15%. A random split would let the model learn from transactions that happen *after* the ones it is tested on.
- **Class imbalance.** Legitimate transactions in the training period are down-sampled (`--max-train-legit`, default 400,000), combined with class weights / `scale_pos_weight`; one variant uses SMOTE. Validation and test periods always use *all* transactions, so reported precision reflects real conditions.
- **Calibrated probabilities.** Down-sampling and class weights distort raw scores. The selected model is wrapped with an isotonic calibrator fitted on the full-distribution validation period, so the app shows realistic fraud probabilities.
- **Thresholds chosen on validation, never on test.** The operating threshold maximizes F1 on validation data. The tiers are High (at or above the flag threshold, "flag for manual review"), Medium (step-up verification) and Low (allow).
- **Leakage guard.** `isFlaggedFraud` (the simulator's own rule) and raw `step` are not used as features.

## Screenshots

![Overview](images/overview.png)
![Screening](images/screenng.png)
![Performance](images/performance.png)

## Results

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | False alerts |
|---|---|---|---|---|---|---|
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 0.9960 | 0.9980 | 0 |
| XGBoost + SMOTE | 1.0000 | 1.0000 | 1.0000 | 0.9920 | 0.9960 | 0 |
| XGBoost | 0.9999 | 1.0000 | 1.0000 | 0.9930 | 0.9965 | 0 |
| LightGBM | 0.9998 | 1.0000 | 1.0000 | 0.9858 | 0.9928 | 0 |
| Logistic Regression | 0.9954 | 0.9984 | 0.9951 | 0.9668 | 0.9808 | 19 |
| Isolation Forest (anomaly) | 0.2000 | 0.9840 | 0.3531 | 0.1797 | 0.2382 | 1,319 |

The test period contains [N] transactions, of which [F] are fraud. The selected model is Random Forest.

### Key takeaways

- **Tree-based supervised models performed best.** Random Forest, XGBoost (with and without SMOTE) and LightGBM all reached a PR-AUC of about 1.00. They caught 98.6% to 99.6% of fraud with no false alerts on the test period.
- **Random Forest was selected.** It had the highest recall (99.6%) and F1 (0.998), with zero false alerts.
- **SMOTE did not help.** XGBoost without SMOTE did as well as XGBoost with it, so the extra step added nothing here.
- **Logistic Regression is a solid baseline.** It caught 96.7% of fraud, but it raised 19 false alerts, which the tree models avoided.
- **The anomaly model was much weaker.** Isolation Forest has no access to fraud labels, so it ranks transactions reasonably (ROC-AUC 0.984) but has a PR-AUC of only 0.20, with 1,319 false alerts for every 18% of fraud caught. It is useful as an extra signal for new fraud patterns, not as the main detector.
- **Accuracy would have been misleading.** A model that flags nothing would be 99.87% accurate and catch no fraud, which is why PR-AUC, recall and false alerts are the measures used.

### Important caveat

PaySim is a **synthetic** dataset, and in it fraud follows very clear patterns. Fraud only occurs in TRANSFER and CASH_OUT transactions and typically empties the sender's account, so the balance-based features separate the classes almost perfectly. Scores this high should not be expected on real bank data, where fraud is subtler, labels are noisy and patterns change over time. These results show that the pipeline works correctly and leak-free, not what a production system would achieve.

The system flags transactions for investigation. It never declares a customer fraudulent.

### Curves

![ROC and PR curves](reports/roc_pr_curves.png)
![Confusion matrix and calibration](reports/confusion_calibration.png)

## Run it

```bash
cd "Internship Projects/digital-payment-fraud-detection"
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. download PaySim (about 470 MB) and put the CSV in data/raw/
python -m src.train                 # trains, evaluates, saves models/ and reports/

# 2. launch the app
streamlit run app.py
```

- `python -m src.train --demo`: quick run on synthetic data (the app shows a warning banner for demo models).
- `--max-train-legit 200000`: smaller, faster training. `--nrows 1000000`: use only the first 1M rows for quick experiments (the time split then covers fewer hours).
- Batch file format: required columns `step, type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest`. If `nameOrig` / `nameDest` are present, merchant status and transaction-frequency features are computed from them; otherwise optional `dest_is_merchant, orig_prior_txn, dest_prior_txn` columns are used (default 0). The app offers a sample file to download.

## Deploy (Streamlit Community Cloud)

1. Push this folder to GitHub (`models/` and `reports/` are committed; `data/raw/` is git-ignored). If `best_model.joblib` is over 100 MB, use a smaller model (`--max-train-legit`) or Git LFS.
2. On [share.streamlit.io](https://share.streamlit.io) choose the repo and set the main file to `app.py`.
3. Pin the library versions you trained with (`pip freeze | grep -iE "scikit-learn|imbalanced|xgboost|lightgbm|shap|pandas|numpy"`) in `requirements.txt` to avoid scikit-learn pickle mismatches.

## Project structure

```
digital-payment-fraud-detection/
├── app.py                  # Streamlit application
├── requirements.txt        # pinned library versions
├── README.md
├── .gitignore
├── images/                 # app screenshots used in this README
├── data/
│   ├── raw/                # PaySim CSV goes here (git-ignored)
│   └── processed/          # optional processed data (git-ignored)
├── models/
│   └── best_model.joblib   # trained, calibrated model used by the app
├── reports/                # metrics, ROC/PR curves, confusion matrix, monitoring datasets
└── src/
    ├── config.py           # paths and settings
    ├── data_processing.py  # loading, history features, time-based split
    ├── feature_engineering.py
    ├── models.py           # pipelines, model zoo, Isolation Forest wrapper, calibrated model
    ├── train.py            # training, comparison, selection, saving
    ├── evaluate.py         # metrics, curves, plots
    ├── explain.py          # SHAP helpers and risk-indicator text
    ├── predict.py          # load model, score transactions
    └── make_demo_data.py   # synthetic data for test runs only
```

## Limitations and next steps

- PaySim is simulated, and its balance-mismatch signals make fraud unusually easy to detect, so scores on it will look better than on real payment data. Treat results as a methodology demonstration, not production performance.
- Account names rarely repeat in PaySim, so frequency / velocity features carry little signal here; they matter much more on real platforms.
- Next: rolling-window velocity features, cost-sensitive thresholds (cost of missed fraud vs review cost), drift monitoring, and a FastAPI prediction service if multiple clients need the model.

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP, Plotly, Streamlit, Joblib.
