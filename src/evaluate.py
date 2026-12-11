"""Metrics, curves and report plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def classification_metrics(y, p, thr):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "precision": float(prec), "recall": float(rec),
        "f1": float(2 * prec * rec / max(prec + rec, 1e-12)),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))), "threshold": float(thr),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _thin(a, n=300):
    a = np.asarray(a)
    idx = np.unique(np.linspace(0, len(a) - 1, min(n, len(a))).astype(int))
    return a[idx].round(5).tolist()


def curve_points(y, p):
    prec, rec, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    return {"pr": {"recall": _thin(rec), "precision": _thin(prec)},
            "roc": {"fpr": _thin(fpr), "tpr": _thin(tpr)}}


def calibration_points(y, p, bins=10):
    try:
        frac, mean = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    except ValueError:
        return {"predicted": [], "observed": []}
    return {"predicted": mean.round(5).tolist(), "observed": frac.round(5).tolist()}


def save_report_plots(curves, y_test, p_final, thr, final_name, out_dir):
    """PNG plots for the README / GitHub (the Streamlit app draws its own interactive ones)."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for name, c in curves.items():
        ax[0].plot(c["roc"]["fpr"], c["roc"]["tpr"], label=name, lw=1.5)
        ax[1].plot(c["pr"]["recall"], c["pr"]["precision"], label=name, lw=1.5)
    ax[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax[0].set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(float(np.mean(y_test)), ls="--", color="grey", lw=1)
    ax[1].set(title="Precision-recall curves (test set)", xlabel="Recall", ylabel="Precision")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    pred = (np.asarray(p_final) >= thr).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[0].text(j, i, f"{v:,}", ha="center", va="center",
                   color="white" if v > cm.max() / 2 else "black")
    ax[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Pred: no", "Pred: yes"],
              yticklabels=["Actual: no", "Actual: yes"],
              title=f"Confusion matrix - {final_name}\n(threshold {thr:.3f}, test set)")
    cal = calibration_points(y_test, p_final)
    ax[1].plot(cal["predicted"], cal["observed"], marker="o", label="Calibrated model")
    top = max(cal["predicted"] + cal["observed"] + [0.1])
    ax[1].plot([0, top], [0, top], "--", color="grey", label="Perfect calibration")
    ax[1].set(title="Calibration (test set)", xlabel="Predicted probability",
              ylabel="Observed frequency")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_calibration.png", dpi=150)
    plt.close(fig)
