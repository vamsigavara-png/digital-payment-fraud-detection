"""Loading, preparing and time-splitting the PaySim mobile-money dataset.

PaySim columns:
  step            1 step = 1 hour (743 steps ~ 30 days)
  type            CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER
  amount          transaction amount
  nameOrig        sender account            oldbalanceOrg / newbalanceOrig  sender balance before/after
  nameDest        recipient account         oldbalanceDest / newbalanceDest recipient balance before/after
  isFraud         1 = fraudulent transaction (target)
  isFlaggedFraud  the simulator's own crude rule (ignored: it is nearly useless and would leak)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_DIR, TARGET

REQUIRED = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest"]
NUMERIC = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
HISTORY = ["orig_prior_txn", "dest_prior_txn"]
BASE_COLUMNS = REQUIRED + ["dest_is_merchant"] + HISTORY
LOAD_COLUMNS = REQUIRED + ["nameOrig", "nameDest", TARGET]


def find_raw_file():
    files = sorted(RAW_DIR.glob("*.csv"))
    return files[0] if files else None


def load_raw(path, nrows=None):
    path = Path(path)
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in LOAD_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
    return pd.read_csv(path, usecols=LOAD_COLUMNS, nrows=nrows)


def _prior_counts(names, order):
    """For every row: how many EARLIER rows (by time) have the same account. Strictly causal."""
    codes, _ = pd.factorize(names)
    sorted_codes = codes[order]
    cc = pd.Series(sorted_codes).groupby(sorted_codes).cumcount().to_numpy()
    out = np.empty_like(cc)
    out[order] = cc
    return out


def prepare_transactions(df):
    """Turn raw transactions into the model's base columns (BASE_COLUMNS).

    - Account names are used only to build `dest_is_merchant` (PaySim merchants start with 'M')
      and the transaction-frequency features `orig_prior_txn` / `dest_prior_txn`, then dropped.
    - If the names are absent (e.g. a manually entered transaction in the app), the columns
      `dest_is_merchant`, `orig_prior_txn` and `dest_prior_txn` are taken from the input, or default to 0.
    """
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    out = df.copy()
    out[NUMERIC] = out[NUMERIC].apply(pd.to_numeric, errors="coerce")
    bad = int(out[NUMERIC].isna().any(axis=1).sum())
    if bad:
        raise ValueError(f"{bad} row(s) have missing or non-numeric values in {', '.join(NUMERIC)}.")
    out["type"] = out["type"].astype(str).str.upper().str.strip()

    if "nameDest" in out.columns:
        out["dest_is_merchant"] = out["nameDest"].astype(str).str.startswith("M").astype(int)
    elif "dest_is_merchant" not in out.columns:
        out["dest_is_merchant"] = 0
    if {"nameOrig", "nameDest"} <= set(out.columns):
        order = np.argsort(out["step"].to_numpy(), kind="stable")
        out["orig_prior_txn"] = _prior_counts(out["nameOrig"].to_numpy(), order)
        out["dest_prior_txn"] = _prior_counts(out["nameDest"].to_numpy(), order)
    for c in HISTORY:
        if c not in out.columns:
            out[c] = 0
    result = out[BASE_COLUMNS].copy()
    result[NUMERIC[1:] + HISTORY] = result[NUMERIC[1:] + HISTORY].astype("float32")
    if TARGET in out.columns:
        result[TARGET] = out[TARGET].astype(int).values
    return result


def split_by_time(df, train_frac=0.70, val_frac=0.15):
    """Chronological split on `step`: train on the past, validate and test on the future.
    A random split would let the model learn from transactions that happen AFTER the ones it is tested on."""
    s_train = df["step"].quantile(train_frac)
    s_val = df["step"].quantile(train_frac + val_frac)
    parts = {"train": df[df["step"] <= s_train],
             "val": df[(df["step"] > s_train) & (df["step"] <= s_val)],
             "test": df[df["step"] > s_val]}
    cutoffs = {"train_max_step": float(s_train), "val_max_step": float(s_val)}
    return parts, cutoffs
