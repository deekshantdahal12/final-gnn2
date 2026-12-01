import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

core.require_bundle()
eng = core.get_engine()
th = eng.th
m = eng.meta["metrics"]

st.title("Fraud monitoring dashboard")
st.caption("Final-GNN2: Bank Account Fraud using Heterogeneous Graph Neural Network. Live view of every "
           "account opened through the system and the GNN's decision.")

acc = core.read_accounts()

with st.sidebar:
    st.markdown("**Demo traffic**")
    n_rep = st.slider("Real held-out applications to replay", 10, 200, 50, 10)
    fraud_share = st.slider("Share of fraud in the replay", 0.0, 0.5, 0.1, 0.05)
    if st.button("Replay through the sign-up pipeline", width="stretch"):
        s = core.get_raw_samples()
        nf = int(round(n_rep * fraud_share))
        batch = pd.concat([s[s.fraud_bool == 1].sample(nf), s[s.fraud_bool == 0].sample(n_rep - nf)]).sample(frac=1)
        bar = st.progress(0.0, "Scoring...")
        for i, (_, r) in enumerate(batch.iterrows()):
            raw = r.drop(labels=["fraud_bool", "month"], errors="ignore").to_dict()
            uid = f"replay{np.random.randint(10**8)}"
            core.score_and_store(eng, raw, f"Replayed applicant {uid[-5:]}", f"{uid}@replay.local", None,
                                 device_fp=uid, dob="", zip_code="", origin="replayed real application",
                                 true_label=int(r["fraud_bool"]))
            bar.progress((i + 1) / len(batch), f"Scoring {i + 1}/{len(batch)}")
        st.rerun()
    with st.popover("Reset demo data", width="stretch"):
        st.write("Deletes every account created in this app. The trained model and graph are not affected.")
        if st.button("Delete all accounts", type="primary"):
            core.clear_accounts()
            st.cache_resource.clear()
            st.rerun()

# ------------------------------------------------------------------ KPI row
k = st.columns(5)
n = len(acc)
dec = acc["decision"].value_counts() if n else pd.Series(dtype=int)
k[0].metric("Accounts checked", f"{n:,}")
k[1].metric("Approved", f"{dec.get('APPROVE', 0):,}", f"{dec.get('APPROVE', 0) / n:.0%}" if n else None,
            delta_color="off")
k[2].metric("Held for review", f"{dec.get('REVIEW', 0):,}", f"{dec.get('REVIEW', 0) / n:.0%}" if n else None,
            delta_color="off")
k[3].metric("Blocked", f"{dec.get('REJECT', 0):,}", f"{dec.get('REJECT', 0) / n:.0%}" if n else None,
            delta_color="off")
k[4].metric("Average fraud score", f"{acc['score'].mean():.3f}" if n else "-")

if n == 0:
    st.info("No accounts yet. Open **Create account** to sign up a customer, or use **Replay** in the "
            "sidebar to push real held-out BAF applications through the same pipeline.")
else:
    c1, c2 = st.columns([1, 1.6])
    with c1:
        st.markdown("**Decisions**")
        fig = px.pie(acc, names="decision", hole=0.55, color="decision",
                     color_discrete_map=core.DECISION_COLOR)
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Fraud-score distribution**")
        fig = px.histogram(acc, x="score", color="decision", nbins=40, color_discrete_map=core.DECISION_COLOR)
        for v, lab in [(th["review"], "review"), (th["reject"], "reject")]:
            fig.add_vline(x=v, line_dash="dash", line_color="#475569", annotation_text=lab)
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), bargap=0.05)
        st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([1.6, 1])
    with c1:
        st.markdown("**Sign-ups over time**")
        t = acc.set_index("created_at").groupby([pd.Grouper(freq="h"), "decision"]).size().reset_index(name="n")
        fig = px.bar(t, x="created_at", y="n", color="decision", color_discrete_map=core.DECISION_COLOR)
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None, yaxis_title="accounts")
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Most common risk drivers (flagged accounts)**")
        flagged = acc[acc.decision != "APPROVE"]
        cnt = {}
        for cj in flagged["contrib_json"]:
            for name, v in json.loads(cj)[:3]:
                if v > 0:
                    cnt[core.FEATURE_LABEL.get(name, name)] = cnt.get(core.FEATURE_LABEL.get(name, name), 0) + 1
        if cnt:
            d = pd.Series(cnt).sort_values().tail(8)
            fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation="h", marker_color="#d64545"))
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("No flagged accounts yet.")

    lab = acc.dropna(subset=["true_label"])
    if len(lab):
        st.markdown("**Accuracy on real applications with known outcome** (replayed or pre-filled test applications)")
        yt = lab["true_label"].astype(int)
        flag = lab["decision"] != "APPROVE"
        tp = int((flag & (yt == 1)).sum()); fp = int((flag & (yt == 0)).sum())
        fn = int((~flag & (yt == 1)).sum()); tn = int((~flag & (yt == 0)).sum())
        q = st.columns(5)
        q[0].metric("Applications with known label", len(lab))
        q[1].metric("Fraud caught", f"{tp}/{tp + fn}")
        q[2].metric("Legit flagged (false alarms)", f"{fp}/{fp + tn}")
        q[3].metric("Recall", f"{tp / (tp + fn):.0%}" if tp + fn else "-")
        q[4].metric("False-positive rate", f"{fp / (fp + tn):.1%}" if fp + tn else "-")

    st.markdown("**Recent accounts**")
    show = acc[["id", "created_at", "full_name", "email", "origin", "score", "decision", "status"]].head(200)
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"score": st.column_config.ProgressColumn("fraud score", min_value=0.0,
                                                                         max_value=1.0, format="%.3f")})

st.divider()
st.markdown("**The model behind the decisions** (test month, never seen in training)")
k = st.columns(5)
prev = m.get("prev_final_gnn", {})
for col, key, lab in zip(k, ["pr_auc", "roc_auc", "recall_at_5fpr", "f1", "precision"],
                         ["PR-AUC", "ROC-AUC", "Recall @ 5% FPR", "F1", "Precision"]):
    v = m["fbeta"][key]
    col.metric(lab, f"{v:.3f}", f"{v - prev[key]:+.3f} vs Final-GNN" if key in prev else None)
