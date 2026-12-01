import json

import pandas as pd
import streamlit as st

import core

core.require_bundle()
eng = core.get_engine()

st.title("Review queue")
st.caption("Accounts the GNN held for review or blocked. An analyst confirms or clears each one; "
           "the decision is stored with the account.")

acc = core.read_accounts()
if not len(acc):
    st.info("No accounts yet.")
    st.stop()

f1, f2 = st.columns([1, 2])
which = f1.radio("Show", ["Waiting for a decision", "All flagged", "Reviewed"], horizontal=False)
flagged = acc[acc.decision != "APPROVE"]
if which == "Waiting for a decision":
    q = flagged[flagged.review_label.isna()]
elif which == "Reviewed":
    q = acc[acc.review_label.notna()]
else:
    q = flagged
q = q.sort_values("score", ascending=False)
f2.metric("Accounts in this view", len(q))
if not len(q):
    st.success("Nothing to review.")
    st.stop()

table = q[["id", "created_at", "full_name", "email", "score", "decision", "status"]]
st.dataframe(table, hide_index=True, width="stretch", height=260,
             column_config={"score": st.column_config.ProgressColumn("fraud score", min_value=0.0,
                                                                     max_value=1.0, format="%.3f")})

rid = st.selectbox("Open account", q["id"].tolist(),
                   format_func=lambda i: f"#{i}  {q.set_index('id').loc[i, 'full_name']}  "
                                         f"(score {q.set_index('id').loc[i, 'score']:.3f})")
r = acc.set_index("id").loc[rid]
st.divider()
h1, h2, h3 = st.columns([1.2, 1, 1])
h1.markdown(f"### #{rid}: {r.full_name}\n{r.email}  \nCreated {r.created_at:%Y-%m-%d %H:%M}  \n"
            f"Origin: {r.origin}")
h2.metric("GNN decision", r.decision)
h2.metric("Status", r.status)
h3.plotly_chart(core.gauge(float(r.score), eng.th), width="stretch")
if pd.notna(r.true_label):
    st.caption(f"Known ground truth (real held-out application): {'FRAUD' if r.true_label == 1 else 'legitimate'}")

c1, c2 = st.columns([1, 1.3])
with c1:
    st.markdown("**Why it was flagged**")
    st.plotly_chart(core.contrib_chart(json.loads(r.contrib_json)), width="stretch")
with c2:
    st.markdown("**Graph neighbourhood at sign-up**")
    neigh = json.loads(r.neigh_json)
    st.plotly_chart(core.neighbourhood_figure(eng, neigh, center_label=f"Account #{rid}",
                                              center_color=core.DECISION_COLOR[r.decision]),
                    width="stretch")

with st.expander("Application data"):
    st.json(json.loads(r.raw_json))

st.markdown("**Analyst decision**")
note = st.text_input("Note", value=r.review_note if isinstance(r.review_note, str) else "")
b1, b2 = st.columns(2)
if b1.button("Confirm fraud and keep blocked", type="primary", width="stretch"):
    core.review_account(int(rid), "fraud", note)
    st.rerun()
if b2.button("Clear: legitimate customer, activate", width="stretch"):
    core.review_account(int(rid), "legit", note)
    st.rerun()
if isinstance(r.review_label, str):
    st.caption(f"Reviewed {r.reviewed_at}: {r.review_label}")
