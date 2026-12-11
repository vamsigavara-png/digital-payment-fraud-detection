"""Load the saved model and score transactions."""
import joblib

from .config import ARTIFACT_PATH
from .data_processing import prepare_transactions
from .models import assign_tier


def load_bundle(path=ARTIFACT_PATH):
    """Returns {"model": CalibratedModel, "meta": {...}} saved by src/train.py."""
    return joblib.load(path)


def score_dataframe(df, bundle, keep_columns=()):
    """Score raw PaySim-style transactions. Returns the prepared columns plus fraud_probability,
    risk_tier and flagged (probability >= operating threshold)."""
    X = prepare_transactions(df)
    meta = bundle["meta"]
    p = bundle["model"].predict_proba_pos(X.drop(columns=["isFraud"], errors="ignore"))
    out = X.drop(columns=["isFraud"], errors="ignore").copy()
    for c in ke