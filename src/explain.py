"""SHAP explanations for flagged transactions."""
import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from .models import IsolationScorer

warnings.filterwarnings("ignore", message="LightGBM binary classifier")

FRIENDLY = {
    "hour": "Hour of day", "is_night": "Night-time transaction", "log_amount": "Transaction amount",
    "log_old_orig": "Sender balance before", "log_old_dest": "Recipient balance before",
    "err_orig": "Sender balance change vs. amount", "err_dest": "Recipient balance change vs. amount",
    "err_orig_nonzero": "Sender balance does not match amount",
    "err_dest_nonzero": "Recipient balance does not match amount",
    "amount_to_balance": "Amount relative to sender balance", "orig_emptied": "Sender account emptied",
    "dest_old_zero": "Recipient account was empty", "dest_new_zero": "Recipient balance still zero afterwards",
    "dest_is_merchant": "Recipient is a merchant", "orig_prior_txn": "Sender's earlier transactions",
    "dest_prior_txn": "Recipient's earlier transactions", "amount_zscore": "Amount unusual for this type",
}
# Plain-English risk indicators, shown only when the actual value supports them.
RISK_TEXT = {
    "log_amount": ("Unusual transaction amount", lambda v: v > 11.0),
    "amount_zscore": ("Unusual transaction amount for this transaction type", lambda v: v > 1.0),
    "err_orig": ("Unexpected balance movement on the sender account", lambda v: abs(v) > 0.5),
    "err_dest": ("Unexpected balance movement on the recipient account", lambda v: abs(v) > 0.5),
    "err_orig_nonzero": ("Sender balance does not match the amount", lambda v: v >= 1),
    "err_dest_nonzero": ("Recipient balance does not match the amount", lambda v: v >= 1),
    "orig_emptied": ("Sender account fully emptied", lambda v: v >= 1),
    "amount_to_balance": ("Transaction moves most of the sender's balance", lambda v: v >= 0.9),
    "dest_old_zero": ("Recipient account was empty before the transaction", lambda v: v >= 1),
    "dest_new_zero": ("Recipient balance stays at zero after receiving funds", lambda v: v >= 1),
    "dest_prior_txn": ("Transaction pattern differs from the recipient's history", lambda v: v >= 0),
    "orig_prior_txn": ("Transaction pattern differs from the sender's history", lambda v: v >= 0),
    "is_night": ("Transaction at an unusual hour", lambda v: v >= 1),
    "hour": ("Transaction at an unusual hour", lambda v: v <= 5),
}


def pretty_feature(name):
    if name in FRIENDLY:
        return FRIENDLY[name]
    if name.startswith("type_"):
        return f"Transaction type: {name[5:]}"
    return name


def _to_2d(sv):
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    return sv


class ShapExplainer:
    """Wraps the fitted pipeline: prepared transactions in, SHAP values per feature out."""

    def __init__(self, calibrated_model, background):
        pipe = calibrated_model.pipeline
        self.features, self.deviation = pipe.named_steps["features"], pipe.named_steps["deviation"]
        self.prep, self.model = pipe.named_steps["prep"], pipe.named_steps["model"]
        self.names = list(self.prep.get_feature_names_out())
        self._linear, self._sign = False, 1.0
        if isinstance(self.model, LogisticRegression):
            self.explainer = shap.LinearExplainer(self.model, self._transform(background)[1])
            self._linear = True
        elif isinstance(self.model, IsolationScorer):
            self.explainer = shap.TreeExplainer(self.model.model_)
            self._sign = -1.0  # IsolationForest.score_samples is high for NORMAL points
        else:
            self.explainer = shap.TreeExplainer(self.model)

    def _transform(self, X):
        Xf = self.deviation.transform(self.features.transform(X))
        return Xf, np.asarray(self.prep.transform(Xf), dtype=float)

    def explain(self, X):
        Xf, Xt = self._transform(X)
        sv = self.explainer.shap_values(Xt) if self._linear else \
            self.explainer.shap_values(Xt, check_additivity=False)
        return pd.DataFrame(self._sign * _to_2d(sv), columns=self.names, index=X.index), Xf


def _fmt(v):
    v = float(v)
    return f"{v:,.2f}" if abs(v) < 1000 and v != int(v) else f"{v:,.0f}"


def local_factors(shap_row, feature_row, top=8):
    order = shap_row.abs().sort_values(ascending=False).index[:top]
    rows = []
    for name in order:
        contrib = float(shap_row[name])
        value = _fmt(feature_row[name]) if name in feature_row.index else "yes"
        text = None
        if contrib > 0 and name in RISK_TEXT and name in feature_row.index:
            label, check = RISK_TEXT[name]
            text = label if check(float(feature_row[name])) else None
        rows.append({"feature": name, "label": pretty_feature(name), "value": value,
                     "contribution": contrib, "text": text})
    return pd.DataFrame(rows)


def global_importance(explainer, sample):
    sv, _ = explainer.explain(sample)
    imp = sv.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": imp.index, "label": [pretty_feature(n) for n in imp.index],
                         "mean_abs_shap": imp.values})
