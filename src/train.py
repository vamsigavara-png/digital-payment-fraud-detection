"""Train, compare, calibrate and save the fraud-detection model.

    python -m src.train                          # uses the CSV in data/raw/
    python -m src.train --data path/to/PaySim.csv
    python -m src.train --demo                   # synthetic demo data (testing only)

PaySim has 6.3M rows. To keep training fast, legitimate transactions in the TRAINING period are
down-sampled (--max-train-legit); validation and test periods are always used in full, and the
final model is calibrated on the full-distribution validation period.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .config import ARTIFACT_PATH, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TARGET
from .data_processing import (BASE_COLUMNS, find_raw_file, load_raw, prepare_transactions,
                              split_by_time)
from .evaluate import (best_f1_threshold, calibration_points, classification_metrics,
                       curve_points, save_report_plots)
from .feature_engineering import ENGINEERED
from .models import ISO_NAME, CalibratedModel, assign_tier, build_candidates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", help="path to the PaySim CSV")
    ap.add_argument("--demo", action="store_true", help="use synthetic demo data")
    ap.add_argument("--max-train-legit", type=int, default=400_000,
                    help="max legitimate transactions kept in the training period")
    ap.add_argument("--nrows", type=int, help="read only the first N rows (quick experiments)")
    args = ap.parse_args()
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    # 1. Data --------------------------------------------------------------------- #
    if args.demo:
        from .make_demo_data import make_demo_data
        raw, source = make_demo_data(), "demo (synthetic)"
        print("Using SYNTHETIC demo data. Do not report these numbers.")
    else:
        path = Path(args.data) if args.data else find_raw_file()
        if path is None or not Path(path).exists():
            raise SystemExit("No dataset found. Download PaySim from "
                             "https://www.kaggle.com/datasets/ealaxi/paysim1 and put the CSV in "
                             "data/raw/ (or run with --demo for a test run).")
        raw, source = load_raw(path, nrows=args.nrows), Path(path).name
    df = prepare_transactions(raw)
    del raw
    print(f"Loaded {len(df):,} transactions | fraud {int(df[TARGET].sum()):,} "
          f"({df[TARGET].mean():.3%})")

    # 2. Time-based split ---------------------------------------------------------- #
    parts, step_cutoffs = split_by_time(df)
    tr, val, te = parts["train"], parts["val"], parts["test"]
    for n, d in parts.items():
        print(f"  {n:<5s} steps {int(d['step'].min()):>3d}-{int(d['step'].max()):>3d} | "
              f"{len(d):>9,} rows | {int(d[TARGET].sum()):>6,} fraud")
    if min(int(d[TARGET].sum()) for d in parts.values()) < 20:
        raise SystemExit("Too few fraud cases in one of the periods to train/evaluate reliably.")

    pos = tr[tr[TARGET] == 1]
    neg = tr[tr[TARGET] == 0]
    n_keep = min(len(neg), args.max_train_legit)
    neg = neg.sample(n=n_keep, random_state=RANDOM_STATE)
    train = pd.concat([pos, neg])
    train = train.sample(frac=1.0, random_state=RANDOM_STATE)
    X_tr, y_tr = train.drop(columns=TARGET), train[TARGET]
    X_val, y_val = val.drop(columns=TARGET), val[TARGET].values
    X_te, y_te = te.drop(columns=TARGET), te[TARGET].values
    print(f"Training set after down-sampling legit: {len(train):,} rows "
          f"({len(pos):,} fraud, {n_keep:,} legit)")

    # 3. Train and compare --------------------------------------------------------- #
    pos_weight = float(n_keep / max(len(pos), 1))
    results, curves, fitted, val_scores, test_scores = {}, {}, {}, {}, {}
    for name, pipe in build_candidates(pos_weight).items():
        t = time.time()
        pipe.fit(X_tr, y_tr)
        p_val, p_te = pipe.predict_proba(X_val)[:, 1], pipe.predict_proba(X_te)[:, 1]
        thr = best_f1_threshold(y_val, p_val)  # operating point chosen on validation only
        results[name] = {"val": classification_metrics(y_val, p_val, thr),
                         "test": classification_metrics(y_te, p_te, thr)}
        curves[name] = curve_points(y_te, p_te)
        fitted[name], val_scores[name], test_scores[name] = pipe, p_val, p_te
        m = results[name]["test"]
        print(f"  {name:<28s} PR-AUC {m['pr_auc']:.4f} | ROC-AUC {m['roc_auc']:.4f} | "
              f"P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} | {time.time() - t:5.1f}s")

    # 4. Select (validation PR-AUC), calibrate, evaluate ---------------------------- #
    best = max((n for n in results if n != ISO_NAME), key=lambda n: results[n]["val"]["pr_auc"])
    print(f"\nBest supervised model on validation PR-AUC: {best}")
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(val_scores[best], y_val)
    final = CalibratedModel(fitted[best], calibrator, best)
    p_val_cal = np.clip(calibrator.predict(val_scores[best]), 0, 1)
    p_te_cal = np.clip(calibrator.predict(test_scores[best]), 0, 1)
    thr = best_f1_threshold(y_val, p_val_cal)
    final_metrics = classification_metrics(y_te, p_te_cal, thr)
    cutoffs = {"high_min": float(thr), "medium_min": float(min(max(0.02, 0.25 * thr), 0.99 * thr))}
    print(f"Final (calibrated) test metrics: PR-AUC {final_metrics['pr_auc']:.4f} | "
          f"precision {final_metrics['precision']:.3f} | recall {final_metrics['recall']:.3f} | "
          f"F1 {final_metrics['f1']:.3f} | false alerts {final_metrics['fp']:,}")

    # 5. Save: model, metrics, curves, monitoring datasets ----------------------------- #
    meta = {
        "model_name": best, "data_source": source, "is_demo": bool(args.demo),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": int(len(df)), "fraud_rate": float(df[TARGET].mean()),
        "split": {**step_cutoffs, **{k: {"rows": len(v), "fraud": int(v[TARGET].sum())}
                                     for k, v in parts.items()}},
        "train_legit_kept": int(n_keep), "threshold": float(thr), "risk_cutoffs": cutoffs,
        "engineered_features": ENGINEERED, "types": sorted(df["type"].unique().tolist()),
    }
    joblib.dump({"model": final, "meta": meta}, ARTIFACT_PATH, compress=3)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(
        {"meta": meta, "models": results, "final_test": final_metrics}, indent=2))
    (REPORTS_DIR / "curves.json").write_text(json.dumps({
        "curves": curves,
        "calibration": {"calibrated": calibration_points(y_te, p_te_cal),
                        "raw": calibration_points(y_te, test_scores[best])}}))

    flagged = p_te_cal >= thr
    t = te.copy()
    t["fraud_probability"] = p_te_cal.round(4)
    t["risk_tier"] = assign_tier(p_te_cal, cutoffs)
    t["flagged"] = flagged.astype(int)
    isfraud = t[TARGET] == 1
    amt = t["amount"].astype(float)
    by_type = t.groupby("type").agg(transactions=("amount", "size"), fraud=(TARGET, "sum"),
                                    flagged=("flagged", "sum"), volume=("amount", "sum"))
    hours = (t["step"] % 24).astype(int)
    overview = {
        "n_transactions": int(len(t)), "n_fraud": int(isfraud.sum()),
        "fraud_rate": float(isfraud.mean()), "n_flagged": int(flagged.sum()),
        "caught": int((flagged & isfraud).sum()), "false_alerts": int((flagged & ~isfraud).sum()),
        "total_volume": float(amt.sum()), "fraud_exposure": float(amt[isfraud].sum()),
        "exposure_caught": float(amt[flagged & isfraud].sum()),
        "by_type": by_type.reset_index().to_dict("records"),
        "fraud_by_hour": np.bincount(hours[isfraud], minlength=24).tolist(),
        "flagged_by_hour": np.bincount(hours[flagged], minlength=24).tolist(),
        "period": f"steps {int(te['step'].min())}-{int(te['step'].max())}",
    }
    (REPORTS_DIR / "overview.json").write_text(json.dumps(overview, indent=2))

    cols = BASE_COLUMNS + [TARGET, "fraud_probability", "risk_tier", "flagged"]
    interesting = t[flagged | isfraud]
    if len(interesting) > 50_000:
        interesting = interesting.sample(50_000, random_state=RANDOM_STATE)
    interesting[cols].to_csv(REPORTS_DIR / "flagged_test.csv", index=False)

    fr, lg = t[isfraud], t[~isfraud]
    fr_s, lg_s = fr.sample(min(len(fr), 3000), random_state=1), lg.sample(min(len(lg), 15000), random_state=1)
    sample = pd.concat([fr_s, lg_s])
    sample["weight"] = np.where(sample[TARGET] == 1, len(fr) / max(len(fr_s), 1),
                                len(lg) / max(len(lg_s), 1))
    sample["anomaly_score"] = fitted[ISO_NAME].predict_proba(sample[BASE_COLUMNS])[:, 1].round(4)
    sample[cols + ["anomaly_score", "weight"]].to_csv(REPORTS_DIR / "sample_test.csv", index=False)

    lines = ["| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | False alerts |",
             "|---|---|---|---|---|---|---|"]
    for n, r in sorted(results.items(), key=lambda kv: -kv[1]["test"]["pr_auc"]):
        m = r["test"]
        lines.append(f"| {n} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['precision']:.4f} | "
                     f"{m['recall']:.4f} | {m['f1']:.4f} | {m['fp']:,} |")
    (REPORTS_DIR / "metrics.md").write_text("\n".join(lines) + "\n")
    save_report_plots(curves, y_te, p_te_cal, thr, best, REPORTS_DIR)
    print(f"\nSaved model to models/best_model.joblib and reports to reports/")


if __name__ == "__main__":
    main()
