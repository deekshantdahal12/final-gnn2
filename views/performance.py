import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

import core

core.require_bundle()
eng = core.get_engine()
meta = eng.meta
M = meta["metrics"]
P = core.get_performance()
yt, pt = P["test_y"].astype(int), P["test_probs"]

st.title("Model performance")
st.caption(f"Final-GNN2 ensemble of {len(meta['seeds'])} Hetero-GATv2 models, evaluated on the test month "
           f"({meta['counts']['test']:,} real applications, fraud rate {yt.mean():.2%}). "
           "None of these applications were used for training or threshold selection.")

prev = M.get("prev_final_gnn", {})
rows = []
for key, lab in [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("recall_at_5fpr", "Recall @ 5% FPR"),
                 ("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")]:
    rows.append({"metric": lab, "Final-GNN (old)": prev.get(key),
                 "Final-GNN2 @ reject threshold": M["fbeta"][key],
                 "Final-GNN2 @ review threshold": M["fpr5"][key]})
k = st.columns(4)
for col, (key, lab) in zip(k, [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"),
                               ("recall_at_5fpr", "Recall @ 5% FPR"), ("f1", "F1")]):
    col.metric(lab, f"{M['fbeta'][key]:.3f}",
               f"{M['fbeta'][key] - prev[key]:+.3f} vs Final-GNN" if key in prev else None)
st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")

c1, c2 = st.columns(2)
fpr, tpr, _ = roc_curve(yt, pt)
fig = go.Figure(go.Scatter(x=fpr, y=tpr, name=f"Final-GNN2 (AUC {roc_auc_score(yt, pt):.3f})"))
fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#94a3b8"), name="random"))
fig.add_vline(x=0.05, line_dash="dot", annotation_text="5% FPR")
fig.update_layout(title="ROC curve", xaxis_title="False-positive rate", yaxis_title="True-positive rate",
                  height=380, margin=dict(l=0, r=0, t=40, b=0), legend=dict(x=0.45, y=0.1))
c1.plotly_chart(fig, width="stretch")
pr, rc, _ = precision_recall_curve(yt, pt)
fig = go.Figure()
for s in meta["seeds"]:
    key = f"test_probs_seed{s}"
    if key in P:
        p_, r_, _ = precision_recall_curve(yt, P[key])
        fig.add_trace(go.Scatter(x=r_, y=p_, name=f"seed {s} ({average_precision_score(yt, P[key]):.3f})",
                                 line=dict(width=1), opacity=0.5))
fig.add_trace(go.Scatter(x=rc, y=pr, name=f"ensemble ({average_precision_score(yt, pt):.3f})",
                         line=dict(width=3, color="#d64545")))
fig.add_hline(y=yt.mean(), line_dash="dash", annotation_text="random")
fig.update_layout(title="Precision-recall curve", xaxis_title="Recall", yaxis_title="Precision",
                  height=380, margin=dict(l=0, r=0, t=40, b=0))
c2.plotly_chart(fig, width="stretch")

st.subheader("Threshold explorer")
st.caption("Move the threshold to see the trade-off between catching fraud and annoying legitimate customers.")
thr = st.slider("Decision threshold", 0.0, 1.0, float(eng.th["reject"]), 0.005)
pred = pt >= thr
tp, fp = int((pred & (yt == 1)).sum()), int((pred & (yt == 0)).sum())
fn, tn = int((~pred & (yt == 1)).sum()), int((~pred & (yt == 0)).sum())
k = st.columns(5)
k[0].metric("Fraud caught (recall)", f"{tp / (tp + fn):.1%}", f"{tp:,} of {tp + fn:,}", delta_color="off")
k[1].metric("Precision", f"{tp / max(tp + fp, 1):.1%}")
k[2].metric("False-positive rate", f"{fp / (fp + tn):.2%}", f"{fp:,} legit customers flagged", delta_color="off")
k[3].metric("Accounts flagged", f"{(tp + fp):,}", f"{(tp + fp) / len(yt):.1%} of all", delta_color="off")
k[4].metric("F1", f"{2 * tp / max(2 * tp + fp + fn, 1):.3f}")
c1, c2 = st.columns([1, 1.4])
cm = np.array([[tn, fp], [fn, tp]])
fig = go.Figure(go.Heatmap(z=cm, x=["predicted legit", "predicted fraud"], y=["actual legit", "actual fraud"],
                           text=[[f"{v:,}" for v in row] for row in cm], texttemplate="%{text}",
                           colorscale="Blues", showscale=False))
fig.update_layout(title="Confusion matrix", height=320, margin=dict(l=0, r=0, t=40, b=0),
                  yaxis=dict(autorange="reversed"))
c1.plotly_chart(fig, width="stretch")
fig = go.Figure()
fig.add_trace(go.Histogram(x=pt[yt == 0], name="legitimate", histnorm="probability", nbinsx=60,
                           marker_color="#2e9d5b", opacity=0.6))
fig.add_trace(go.Histogram(x=pt[yt == 1], name="fraud", histnorm="probability", nbinsx=60,
                           marker_color="#d64545", opacity=0.6))
fig.add_vline(x=thr, line_dash="dash")
fig.update_layout(barmode="overlay", title="Score distribution by true class", height=320,
                  margin=dict(l=0, r=0, t=40, b=0), xaxis_title="GNN fraud score")
c2.plotly_chart(fig, width="stretch")

st.subheader("Precision @ Top-K")
st.caption("If analysts can only review the K highest-scored applications, how many are really fraud?")
ks = [100, 500, 1000, 2000]
order = np.argsort(-pt)
new = [yt[order[:kk]].mean() for kk in ks]
old = [M.get("prev_topk", {}).get(str(kk)) for kk in ks]
fig = go.Figure()
if any(v is not None for v in old):
    fig.add_trace(go.Bar(x=[f"Top-{kk}" for kk in ks], y=old, name="Final-GNN (old)", marker_color="#94a3b8"))
fig.add_trace(go.Bar(x=[f"Top-{kk}" for kk in ks], y=new, name="Final-GNN2", marker_color="#6366f1"))
fig.update_layout(barmode="group", height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_tickformat=".0%")
st.plotly_chart(fig, width="stretch")
