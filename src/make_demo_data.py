"""Synthetic stand-in for PaySim (same columns) so the pipeline and app can be tested without
downloading the 470 MB file. Numbers produced from this data are NOT real results."""
import numpy as np
import pandas as pd


def make_demo_data(n=300_000, seed=42, fraud_rate=0.006):
    rng = np.random.default_rng(seed)
    types = rng.choice(["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"], n,
                       p=[0.34, 0.22, 0.35, 0.08, 0.01])
    step = np.sort(rng.integers(1, 744, n))
    amount = np.where(np.isin(types, ["TRANSFER", "CASH_OUT"]), rng.lognormal(11.0, 1.3, n),
                      rng.lognormal(8.5, 1.1, n))

    old_o = np.where(rng.random(n) < 0.3, 0.0, rng.lognormal(11.5, 1.8, n))
    outgoing = np.isin(types, ["PAYMENT", "CASH_OUT", "TRANSFER", "DEBIT"])
    new_o = np.where(outgoing, np.maximum(old_o - amount, 0), old_o + amount)
    new_o = np.where(~outgoing & (types == "CASH_IN"), old_o + amount, new_o)

    cust = np.isin(types, ["CASH_OUT", "TRANSFER", "CASH_IN", "DEBIT"])
    old_d = np.where(cust & (rng.random(n) > 0.4), rng.lognormal(12.0, 1.7, n), 0.0)
    new_d = np.where(cust, old_d + amount, 0.0)
    old_d = np.where(types == "PAYMENT", 0.0, old_d)

    # Fraud: transfers/cash-outs that drain the sender's account to an (often empty) recipient
    eligible = np.where(np.isin(types, ["TRANSFER", "CASH_OUT"]))[0]
    fraud = np.zeros(n, dtype=int)
    fraud[rng.choice(eligible, int(fraud_rate * n), replace=False)] = 1
    f = fraud == 1
    amount[f] = rng.lognormal(12.3, 1.2, f.sum())
    old_o[f] = amount[f] * rng.uniform(1.0, 1.0 + 0.3 * (rng.random(f.sum()) < 0.3), f.sum())
    new_o[f] = np.maximum(old_o[f] - amount[f], 0)
    old_d[f] = np.where(rng.random(f.sum()) < 0.7, 0.0, old_d[f])
    new_d[f] = np.where((types[f] == "CASH_OUT") & (rng.random(f.sum()) < 0.5), 0.0,
                        old_d[f] + amount[f])
    # Legitimate look-alikes so the task is not trivial: large drained-account transfers
    look = (~f) & np.isin(types, ["TRANSFER", "CASH_OUT"]) & (rng.random(n) < 0.12)
    amount[look] = rng.lognormal(12.0, 1.2, look.sum())
    old_o[look] = amount[look]
    new_o[look] = 0.0
    new_d[look] = old_d[look] + amount[look]

    dest_pool = rng.integers(10_000, 60_000, n)
    name_dest = np.where(types == "PAYMENT", "M" + rng.integers(1_000_000, 9_999_999, n).astype(str),
                         "C" + dest_pool.astype(str))
    name_dest = np.where(f & (rng.random(n) < 0.6), "C" + rng.integers(900_000, 900_300, n).astype(str),
                         name_dest)
    return pd.DataFrame({
        "step": step, "type": types, "amount": amount.round(2),
        "nameOrig": "C" + rng.integers(100_000_000, 999_999_999, n).astype(str),
        "oldbalanceOrg": old_o.round(2), "newbalanceOrig": new_o.round(2),
        "nameDest": name_dest, "oldbalanceDest": old_d.round(2), "newbalanceDest": new_d.round(2),
        "isFraud": fraud, "isFlaggedFraud": 0,
    })
