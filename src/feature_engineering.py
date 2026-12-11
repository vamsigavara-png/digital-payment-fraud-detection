"""Feature engineering for fraud detection (works on the output of prepare_transactions)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def add_features(X):
    """Stateless features. Legitimate transactions keep the books balanced; fraud often does not."""
    amount = X["amount"].astype(float)
    old_o, new_o = X["oldbalanceOrg"].astype(float), X["newbalanceOrig"].astype(float)
    old_d, new_d = X["oldbalanceDest"].astype(float), X["newbalanceDest"].astype(float)

    err_orig = new_o + amount - old_o        # 0 when the sender's balance dropped by exactly `amount`
    err_dest = old_d + amount - new_d        # 0 when the recipient's balance rose by exactly `amount`

    out = pd.DataFrame(index=X.index)
    out["type"] = X["type"].astype(str)
    out["hour"] = (X["step"] % 24).astype(float)
    out["is_night"] = (out["hour"] <= 5).astype(int)
    out["log_amount"] = np.log1p(amount)
    out["log_old_orig"] = np.log1p(old_o.clip(lower=0))
    out["log_old_dest"] = np.log1p(old_d.clip(lower=0))
    out["err_orig"] = _signed_log(err_orig)                    # balance change vs amount (sender)
    out["err_dest"] = _signed_log(err_dest)                    # balance change vs amount (recipient)
    out["err_orig_nonzero"] = (err_orig.abs() > 0.01).astype(int)
    out["err_dest_nonzero"] = (err_dest.abs() > 0.01).astype(int)
    out["amount_to_balance"] = (amount / (old_o + 1)).clip(0, 10)
    out["orig_emptied"] = ((new_o == 0) & (old_o > 0)).astype(int)
    out["dest_old_zero"] = (old_d == 0).astype(int)
    out["dest_new_zero"] = (new_d == 0).astype(int)
    out["dest_is_merchant"] = X["dest_is_merchant"].astype(int)
    out["orig_prior_txn"] = np.log1p(X["orig_prior_txn"].astype(float))   # transaction frequency
    out["dest_prior_txn"] = np.log1p(X["dest_prior_txn"].astype(float))
    return out


class TypeAmountDeviation(BaseEstimator, TransformerMixin):
    """Adds `amount_zscore`: how unusual the amount is for its transaction type
    (mean and std of log-amount per type, learned on the training data only)."""

    def fit(self, X, y=None):
        g = X.groupby("type")["log_amount"]
        self.mean_, self.std_ = g.m