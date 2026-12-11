| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | False alerts |
|---|---|---|---|---|---|---|
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 0.9960 | 0.9980 | 0 |
| XGBoost + SMOTE | 1.0000 | 1.0000 | 1.0000 | 0.9920 | 0.9960 | 0 |
| XGBoost | 0.9999 | 1.0000 | 1.0000 | 0.9930 | 0.9965 | 0 |
| LightGBM | 0.9998 | 1.0000 | 1.0000 | 0.9858 | 0.9928 | 0 |
| Logistic Regression | 0.9954 | 0.9984 | 0.9951 | 0.9668 | 0.9808 | 19 |
| Isolation Forest (anomaly) | 0.2000 | 0.9840 | 0.3531 | 0.1797 | 0.2382 | 1,319 |
