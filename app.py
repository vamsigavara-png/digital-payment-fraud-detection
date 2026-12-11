"""Transaction Risk Monitor - Streamlit app.   Run with:  streamlit run app.py"""
import hashlib
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import ARTIFACT_PATH, REPORTS_DIR, TARGET
from src.data_processing import BASE_COLUMNS, REQUIRED, prepare_transactions
from src.explain import ShapExplainer, global_importance, local_factors
from src.predict import load_bundle, score_dataframe

st.set_page_config(page_title="Transaction Risk Monitor", page_icon="🛡️", layout="wide")

TIER_COLORS = {"Low": "#2e9e5b", "Medium": "#e0a100", "High": "#d64545"}
PAGES = ["Overview", "Transaction Screening", "Fraud Monitoring", "Anomaly Analysis",
         "Model Performance", "Batch Detection"]

if not ARTIFACT_PATH.exists():
    st.error("No trained model found. Train one first:\n\n"
             "`python -m src.train` (PaySim CSV in `data/raw/`) or `python -m src.train --demo`.")
    st.stop()

_MTIME = ARTIFACT_PATH.stat().st_mtime  # cache keys: retraining refreshes the app automatically


@st.cache_resource
def get_bundle(mtime):
    return load_bundle()


@st.cache_data
def get_reports(mtime):
    read = lambda f: json.loads((REPORTS_DIR / f).read_text())
    return (read("metrics.json"), read("curves.json"), read("overview.json"),
            pd.read_csv(REPORTS_DIR / "flagged_test.csv"), pd.read_csv(REPORTS_DIR / "sample_test.csv"))


@st.cache_resource
def get_explainer(mtime):
    _, _, _, _, sample = get_reports(mtime)
    return ShapExplainer(get_bundle(mtime)["model"], sample[BASE_COLUMNS].sample(100, random_state=0))


@st.cache_data
def get_global_importance(mtime):
    _, _, _, _, sample = get_reports(mtime)
    return global_importance(get_explainer(mtime), sample[BASE_COLUMNS].sample(400, random_state=1))


bundle = get_bundle(_MTIME)
metrics, curves, overview, flagged_df, sample_df = get_reports(_MTIME)
meta, model = bundle["meta"], bundle["model"]
threshold, cutoffs = meta["threshold"], meta["risk_cutoffs"]

st.sidebar.title("🛡️ Transaction Risk Monitor")
page = st.sidebar.radio("Navigate", PAGES, key="page")
st.sidebar.caption(f"Model: **{meta['model_name']}** (calibrated)  \nData: {meta['data_source']}  \n"
                   f"Trained: {meta['trained_at'][:10]}  \nFlag threshold: {threshold:.0%} probability")
if meta["is_demo"]:
    st.warning("⚠️ This model was trained on **synthetic demo data**. Figures are for testing the app "
               "only. Train on the real PaySim dataset (`python -m src.train`) before reporting results.")


def tier_badge(tier):
    return f"<span style='background:{TIER_COLORS[tier]};color:white;padding:4px 14px;" \
           f"border-radius:14px;font-weight:600'>{tier}-risk transaction</span>"


def money(v):
    return f"{v / 1e9:,.2f}B" if v >= 1e9 else f"{v / 1e6:,.1f}M" if v >= 1e6 else f"{v:,.0f}"


# ------------------------------------------------------------------------------- #
def page_overview():
    st.title("Overview")
    o = overview
    st.caption(f"Held-out test period ({o['period']}): the most recent 15% of transactions, "
               "never seen during training.")
    c = st.columns(4)
    c[0].metric("Transactions screened", f"{o['n_transactions']:,}")
    c[1].metric("Confirmed fraud", f"{o['n_fraud']:,}", f"{o['fraud_rate']:.3%} fraud rate",
                delta_color="off", delta_arrow="off")
    c[2].metric("Detected fraud", f"{o['caught']:,}",
                f"{o['caught'] / max(o['n_fraud'], 1):.1%} of all fraud", delta_color="off", delta_arrow="off")
    c[3].metric("Flagged for review", f"{o['n_flagged']:,}", f"{o['false_alerts']:,} false alerts",
                delta_color="off", delta_arrow="off")
    c = st.columns(4)
    c[0].metric("Total volume", money(o["total_volume"]))
    c[1].metric("Financial exposure (fraud)", money(o["fraud_exposure"]))
    c[2].metric("Exposure intercepted", money(o["exposure_caught"]),
                f"{o['exposure_caught'] / max(o['fraud_exposure'], 1):.1%}", delta_color="off", delta_arrow="off")
    c[3].metric("Alert precision", f"{o['caught'] / max(o['n_flagged'], 1):.1%}",
                help="Share of flagged transactions that were real fraud")

    a, b = st.columns(2)
    t = pd.DataFrame(o["by_type"])
    fig = go.Figure()
    fig.add_bar(x=t["type"], y=t["fraud"], name="Actual fraud", marker_color="#d64545")
    fig.add_bar(x=t["type"], y=t["flagged"], name="Flagged by model", marker_color="#3b6fb6")
    fig.update_layout(barmode="group", title="Fraud by transaction type",
                      yaxis_title="Transactions", legend=dict(orientation="h", y=-0.2))
    a.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    fig.add_scatter(x=list(range(24)), y=o["fraud_by_hour"], name="Actual fraud", mode="lines+markers",
                    line_color="#d64545")
    fig.add_scatter(x=list(range(24)), y=o["flagged_by_hour"], name="Flagged by model",
                    mode="lines+markers", line_color="#3b6fb6")
    fig.update_layout(title="Fraud by hour of day", xaxis_title="Hour of day",
                      yaxis_title="Transactions", legend=dict(orientation="h", y=-0.2))
    b.plotly_chart(fig, width="stretch")
    st.info("Fraud is rare, so accuracy would be meaningless here. Performance is judged by recall "
            "(fraud caught), precision (alert quality) and PR-AUC. The system flags transactions for "
            "**investigation**; it never declares a customer fraudulent.")


# ------------------------------------------------------------------------------- #
EXAMPLES = {
    "Normal merchant payment": dict(type="PAYMENT", step=340, amount=1850.0, oldbalanceOrg=25000.0,
                                    newbalanceOrig=23150.0, oldbalanceDest=0.0, newbalanceDest=0.0,
                                    merchant=True, orig_prior=0, dest_prior=12),
    "Typical cash-out": dict(type="CASH_OUT", step=300, amount=45000.0, oldbalanceOrg=120000.0,
                             newbalanceOrig=75000.0, oldbalanceDest=30000.0, newbalanceDest=75000.0,
                             merchant=False, orig_prior=1, dest_prior=4),
    "Suspicious transfer (account drained)": dict(
        type="TRANSFER", step=483, amount=850000.0, oldbalanceOrg=850000.0, newbalanceOrig=0.0,
        oldbalanceDest=0.0, newbalanceDest=0.0, merchant=False, orig_prior=0, dest_prior=0),
}


def page_screening():
    st.title("Transaction Screening")
    st.write("Enter a transaction to get a fraud risk score. This is a decision-support tool: "
             "high-risk transactions are routed to manual review.")
    example = st.selectbox("Start from", list(EXAMPLES), key="example")
    ex = EXAMPLES[example]
    key = lambda n: f"{example}|{n}"
    types = meta["types"]
    with st.form("screen"):
        c = st.columns(4)
        ttype = c[0].selectbox("Transaction type", types, types.index(ex["type"]) if ex["type"] in types
                               else 0, key=key("type"))
        step = c[1].number_input("Time (simulation hour, 1-743)", 1, 743, ex["step"], key=key("step"),
                                 help="Hour of day = step mod 24")
        amount = c[2].number_input("Amount", 0.0, 1e10, ex["amount"], 100.0, key=key("amount"))
        merchant = c[3].checkbox("Recipient is a merchant", ex["merchant"], key=key("merchant"))
        c = st.columns(4)
        old_o = c[0].number_input("Sender balance before", 0.0, 1e11, ex["oldbalanceOrg"], 100.0,
                                  key=key("oo"))
        new_o = c[1].number_input("Sender balance after", 0.0, 1e11, ex["newbalanceOrig"], 100.0,
                                  key=key("no"))
        old_d = c[2].number_input("Recipient balance before", 0.0, 1e11, ex["oldbalanceDest"], 100.0,
                                  key=key("od"))
        new_d = c[3].number_input("Recipient balance after", 0.0, 1e11, ex["newbalanceDest"], 100.0,
                                  key=key("nd"))
        c = st.columns(2)
        o_prior = c[0].number_input("Earlier transactions by sender", 0, 10000, ex["orig_prior"],
                                    key=key("op"), help="Transaction frequency / history")
        d_prior = c[1].number_input("Earlier transactions to recipient", 0, 100000, ex["dest_prior"],
                                    key=key("dp"))
        go_btn = st.form_submit_button("Screen transaction", type="primary")
    if not go_btn:
        st.info("Fill in the form (or pick an example) and press **Screen transaction**.")
        return

    raw = pd.DataFrame([dict(step=step, type=ttype, amount=amount, oldbalanceOrg=old_o,
                             newbalanceOrig=new_o, oldbalanceDest=old_d, newbalanceDest=new_d,
                             dest_is_merchant=int(merchant), orig_prior_txn=o_prior,
                             dest_prior_txn=d_prior)])
    res = score_dataframe(raw, bundle).iloc[0]
    p, tier = float(res["fraud_probability"]), res["risk_tier"]
    ref = "TXN-" + hashlib.md5(raw.to_json().encode()).hexdigest()[:6].upper()

    st.divider()
    st.subheader(f"Transaction Risk Monitor · {ref}")
    left, right = st.columns([1, 1.4])
    with left:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Estimated fraud probability"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": TIER_COLORS[tier]},
                   "steps": [{"range": [0, cutoffs["medium_min"] * 100], "color": "#e3f4ea"},
                             {"range": [cutoffs["medium_min"] * 100, cutoffs["high_min"] * 100],
                              "color": "#fdf1d3"},
                             {"range": [cutoffs["high_min"] * 100, 100], "color": "#fadcdc"}]}))
        fig.update_layout(height=300, margin=dict(t=60, b=10, l=30, r=30))
        st.plotly_chart(fig, width="stretch")
        st.markdown(tier_badge(tier), unsafe_allow_html=True)
        action = {"High": "🚩 **Flag for manual review**",
                  "Medium": "🔎 **Monitor / request step-up verification**",
                  "Low": "✅ **Allow**"}[tier]
        st.markdown(f"Recommended action: {action}")
    with right:
        X = prepare_transactions(raw)
        sv, Xf = get_explainer(_MTIME).explain(X)
        factors = local_factors(sv.iloc[0], Xf.iloc[0], top=8)
        reasons = factors[(factors["contribution"] > 0) & factors["text"].notna()]["text"].drop_duplicates().head(4)
        st.markdown("**Potential risk indicators**")
        if len(reasons) and tier != "Low":
            for t in reasons:
                st.markdown(f"- 🔺 {t}")
        else:
            st.markdown("- No significant risk indicators.")
        fig = px.bar(factors.iloc[::-1], x="contribution", y="label", orientation="h",
                     color=factors.iloc[::-1]["contribution"] > 0,
                     color_discrete_map={True: TIER_COLORS["High"], False: TIER_COLORS["Low"]},
                     labels={"contribution": "SHAP contribution to fraud score", "label": ""})
        fig.update_layout(showlegend=False, height=330, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    st.caption("The system flags transactions for investigation; it does not decide that a customer "
               "is fraudulent. Illustrative decision support only.")


# ------------------------------------------------------------------------------- #
def page_monitoring():
    st.title("Fraud Monitoring")
    st.write("Explore the suspicious transactions found in the test period. The table holds every "
             "transaction the model flagged plus every confirmed fraud (missed frauds included).")
    df = flagged_df.copy()
    df["outcome"] = np.where((df["flagged"] == 1) & (df[TARGET] == 1), "Caught fraud",
                             np.where(df["flagged"] == 1, "False alert", "Missed fraud"))
    c = st.columns(4)
    types = c[0].multiselect("Type", sorted(df["type"].unique()), default=sorted(df["type"].unique()))
    outcomes = c[1].multiselect("Outcome", ["Caught fraud", "False alert", "Missed fraud"],
                                default=["Caught fraud", "False alert", "Missed fraud"])
    min_p = c[2].slider("Minimum fraud probability", 0.0, 1.0, 0.0, 0.05)
    lo, hi = int(df["step"].min()), int(df["step"].max())
    steps = c[3].slider("Time range (step)", lo, hi, (lo, hi))
    f = df[df["type"].isin(types) & df["outcome"].isin(outcomes) & (df["fraud_probability"] >= min_p)
           & df["step"].between(*steps)]
    k = st.columns(4)
    k[0].metric("Transactions shown", f"{len(f):,}")
    k[1].metric("Caught fraud", f"{int((f['outcome'] == 'Caught fraud').sum()):,}")
    k[2].metric("False alerts", f"{int((f['outcome'] == 'False alert').sum()):,}")
    k[3].metric("Missed fraud", f"{int((f['outcome'] == 'Missed fraud').sum()):,}")
    if f.empty:
        st.info("No transactions match these filters.")
        return

    a, b = st.columns(2)
    colors = {"Caught fraud": "#2e9e5b", "False alert": "#e0a100", "Missed fraud": "#d64545"}
    fig = px.scatter(f.sample(min(len(f), 5000), random_state=0), x="amount", y="fraud_probability",
                     color="outcome", color_discrete_map=colors, log_x=True, opacity=0.6,
                     labels={"amount": "Amount (log scale)", "fraud_probability": "Fraud probability"},
                     title="Amount vs fraud probability")
    a.plotly_chart(fig, width="stretch")
    hours = (f["step"] % 24).astype(int)
    fig = px.histogram(f.assign(hour=hours), x="hour", color="outcome", color_discrete_map=colors,
                       nbins=24, title="Suspicious transactions by hour of day")
    b.plotly_chart(fig, width="stretch")

    show = f.sort_values("fraud_probability", ascending=False).head(1000).reset_index(drop=True)
    st.dataframe(show[["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
                       "newbalanceDest", "fraud_probability", "risk_tier", "outcome"]],
                 hide_index=True, width="stretch")

    st.subheader("Why was this transaction flagged?")
    i = st.number_input(f"Row # in the table above (0-{len(show) - 1})", 0, len(show) - 1, 0)
    row = show.iloc[[int(i)]]
    sv, Xf = get_explainer(_MTIME).explain(row[BASE_COLUMNS])
    fac = local_factors(sv.iloc[0], Xf.iloc[0], top=8)
    fig = px.bar(fac.iloc[::-1], x="contribution", y="label", orientation="h",
                 color=fac.iloc[::-1]["contribution"] > 0,
                 color_discrete_map={True: TIER_COLORS["High"], False: TIER_COLORS["Low"]},
                 hover_data={"value": True}, labels={"contribution": "SHAP contribution", "label": ""})
    fig.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------------------- #
def page_anomaly():
    st.title("Anomaly Analysis")
    st.write("An **Isolation Forest** trained on normal transactions scores how unusual a transaction is, "
             "without using fraud labels. It can reveal patterns the supervised model has never seen.")
    df = sample_df.copy()
    df["class"] = df[TARGET].map({0: "Legitimate", 1: "Fraud"})
    feats = model.pipeline.named_steps["features"].transform(df[BASE_COLUMNS])
    df["balance_mismatch_sender"] = feats["err_orig"].values
    df["log_amount"] = feats["log_amount"].values
    st.caption("Sample of the test period: all (up to 3,000) frauds plus 15,000 legitimate transactions, "
               "so rare fraud stays visible.")
    colors = {"Legitimate": "#7a9cc6", "Fraud": "#d64545"}

    a, b = st.columns(2)
    fig = px.histogram(df, x="anomaly_score", color="class", color_discrete_map=colors, nbins=40,
                       histnorm="percent", barmode="overlay", opacity=0.65,
                       labels={"anomaly_score": "Anomaly score (0 normal, 1 very unusual)"},
                       title="Anomaly score by class")
    a.plotly_chart(fig, width="stretch")
    fig = px.scatter(df.sample(min(len(df), 6000), random_state=0), x="anomaly_score",
                     y="fraud_probability", color="class", color_discrete_map=colors, opacity=0.5,
                     labels={"anomaly_score": "Unsupervised anomaly score",
                             "fraud_probability": "Supervised fraud probability"},
                     title="Two detectors compared")
    b.plotly_chart(fig, width="stretch")
    fig = px.scatter(df.sample(min(len(df), 6000), random_state=1), x="log_amount",
                     y="balance_mismatch_sender", color="class", color_discrete_map=colors, opacity=0.5,
                     labels={"log_amount": "log(1 + amount)",
                             "balance_mismatch_sender": "Sender balance change vs amount (signed log)"},
                     title="Unusual transaction behaviour: amount vs balance mismatch")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Unusual transactions the supervised model did not flag")
    novel = df[(df["flagged"] == 0)].sort_values("anomaly_score", ascending=False).head(25)
    st.dataframe(novel[["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
                        "newbalanceDest", "anomaly_score", "fraud_probability", "class"]],
                 hide_index=True, width="stretch")
    st.caption("Candidates for analyst review or for new features; the `class` column shows whether "
               "they were actually fraud.")


# ------------------------------------------------------------------------------- #
def page_performance():
    st.title("Model Performance")
    rows = [{"Model": n, "PR-AUC": r["test"]["pr_auc"], "ROC-AUC": r["test"]["roc_auc"],
             "Precision": r["test"]["precision"], "Recall": r["test"]["recall"], "F1": r["test"]["f1"],
             "False alerts": r["test"]["fp"], "Frauds caught": r["test"]["tp"],
             "Frauds missed": r["test"]["fn"]} for n, r in metrics["models"].items()]
    table = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
    st.subheader("Model comparison (test period)")
    st.dataframe(table.style.format({c: "{:.3f}" for c in ["PR-AUC", "ROC-AUC", "Precision", "Recall",
                                                           "F1"]}).highlight_max(
        subset=["PR-AUC", "F1"], color="#cfe8d5"), hide_index=True, width="stretch")
    st.caption(f"Selected: **{meta['model_name']}** (best supervised PR-AUC on the validation period). "
               "Each model's threshold was tuned for F1 on validation data, not on the test set. "
               "Split is chronological: "
               f"train steps ≤ {meta['split']['train_max_step']:.0f}, validate ≤ "
               f"{meta['split']['val_max_step']:.0f}, test after.")

    a, b = st.columns(2)
    fig, fig2 = go.Figure(), go.Figure()
    for name, c in curves["curves"].items():
        fig.add_scatter(x=c["pr"]["recall"], y=c["pr"]["precision"], mode="lines", name=name)
        fig2.add_scatter(x=c["roc"]["fpr"], y=c["roc"]["tpr"], mode="lines", name=name)
    fig.update_layout(title="Precision-recall curves", xaxis_title="Recall", yaxis_title="Precision")
    fig2.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"),
                     showlegend=False)
    fig2.update_layout(title="ROC curves", xaxis_title="False positive rate",
                       yaxis_title="True positive rate")
    a.plotly_chart(fig, width="stretch")
    b.plotly_chart(fig2, width="stretch")

    f = metrics["final_test"]
    a, b = st.columns(2)
    cm = np.array([[f["tn"], f["fp"]], [f["fn"], f["tp"]]])
    fig = px.imshow(cm, text_auto=",", x=["Predicted legit", "Predicted fraud"],
                    y=["Actual legit", "Actual fraud"], color_continuous_scale="Blues",
                    title=f"Confusion matrix - {meta['model_name']} (calibrated)")
    fig.update_layout(coloraxis_showscale=False)
    a.plotly_chart(fig, width="stretch")
    imp = get_global_importance(_MTIME).head(12).iloc[::-1]
    fig = px.bar(imp, x="mean_abs_shap", y="label", orientation="h",
                 labels={"mean_abs_shap": "Mean |SHAP value|", "label": ""},
                 title="What drives fraud scores (SHAP)")
    b.plotly_chart(fig, width="stretch")
    st.info(f"At the chosen threshold the model catches **{f['recall']:.1%}** of fraud with "
            f"**{f['precision']:.1%}** alert precision: {f['fp']:,} false alerts vs {f['tp']:,} real "
            "frauds found. Lowering the threshold catches more fraud but adds review workload.")


# ------------------------------------------------------------------------------- #
def page_batch():
    st.title("Batch Detection")
    st.write("Upload a CSV of transactions. Required columns: "
             f"`{', '.join(REQUIRED)}`. If `nameOrig` and `nameDest` are present, merchant status and "
             "transaction-frequency features are computed from them; otherwise optional columns "
             "`dest_is_merchant`, `orig_prior_txn`, `dest_prior_txn` are used (default 0).")
    st.download_button("Download a sample input file",
                       sample_df[BASE_COLUMNS].sample(200, random_state=3).to_csv(index=False),
                       "sample_transactions.csv", "text/csv")
    up = st.file_uploader("Transactions CSV", type=["csv"])
    if up is None:
        return
    try:
        raw = pd.read_csv(up)
        if len(raw) > 500_000:
            st.error("Please upload at most 500,000 rows.")
            return
        keep = [c for c in ["nameOrig", "nameDest"] if c in raw.columns]
        out = score_dataframe(raw, bundle, keep_columns=keep)
    except Exception as e:
        st.error(f"Could not score this file: {e}")
        return
    flagged = out[out["flagged"] == 1].sort_values("fraud_probability", ascending=False)
    st.success(f"Screened {len(out):,} transactions.")
    c = st.columns(4)
    c[0].metric("Flagged for review", f"{len(flagged):,}", f"{len(flagged) / len(out):.2%} of file",
                delta_color="off", delta_arrow="off")
    for col, t in zip(c[1:], ["High", "Medium", "Low"]):
        col.metric(f"{t} risk", f"{int((out['risk_tier'] == t).sum()):,}")
    if TARGET in raw.columns:
        y = raw[TARGET].astype(int).values
        tp = int(((out["flagged"].values == 1) & (y == 1)).sum())
        st.caption(f"The file contains labels: {tp} of {int(y.sum())} actual frauds were flagged.")
    st.dataframe(flagged.head(1000), hide_index=True, width="stretch")
    d = st.columns(2)
    d[0].download_button("Download flagged records (CSV)", flagged.to_csv(index=False),
                         "flagged_transactions.csv", "text/csv", type="primary")
    d[1].download_button("Download all scored transactions (CSV)", out.to_csv(index=False),
                         "scored_transactions.csv", "text/csv")


{"Overview": page_overview, "Transaction Screening": page_screening,
 "Fraud Monitoring": page_monitoring, "Anomaly Analysis": page_anomaly,
 "Model Performance": page_performance, "Batch Detection": page_batch}[page]()
