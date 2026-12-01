import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import core

core.require_bundle()
eng = core.get_engine()

st.title("Graph explorer")
st.caption("The heterogeneous graph the GNN reasons over: every application is linked to one Device, "
           "Email, Zip and Behaviour hub. Hub labels below use historical (known) outcomes only for display.")


@st.cache_data
def hub_stats():
    rows, per_hub = [], {}
    for hub, H in eng.hubs.items():
        size = np.diff(H["indptr"])
        fr = np.add.reduceat(eng.y[H["members"]].astype(np.int64), H["indptr"][:-1]) / np.maximum(size, 1)
        per_hub[hub] = pd.DataFrame({"hub_id": np.arange(len(size)), "members": size, "fraud_rate": fr,
                                     "fraud": (fr * size).round().astype(int)})
        rows.append({"hub type": core.HUB_LABEL[hub], "hubs": len(size), "mean size": size.mean(),
                     "max size": size.max(), "hubs with any fraud": (fr > 0).mean(),
                     "fraud rate in top 1% hubs": np.sort(fr)[-max(len(fr) // 100, 1):].mean()})
    return pd.DataFrame(rows), per_hub


summary, per_hub = hub_stats()
c = st.columns(4)
c[0].metric("Application nodes", f"{len(eng.y):,}")
c[1].metric("Hub nodes", f"{int(summary['hubs'].sum()):,}")
c[2].metric("Edges (both directions)", f"{2 * 4 * len(eng.y):,}")
c[3].metric("Relation types", len(eng.edge_types))
st.dataframe(summary.round(3), hide_index=True, width="stretch",
             column_config={"hubs with any fraud": st.column_config.NumberColumn(format="percent"),
                            "fraud rate in top 1% hubs": st.column_config.NumberColumn(format="percent")})

hub = st.radio("Hub type", list(eng.hubs), horizontal=True, format_func=lambda h: core.HUB_LABEL[h])
df = per_hub[hub]
c1, c2 = st.columns(2)
fig = px.histogram(df[df.members >= 5], x="fraud_rate", nbins=40, log_y=True,
                   title="Fraud rate inside hubs (hubs with >= 5 members)")
fig.update_layout(height=320, margin=dict(l=0, r=0, t=40, b=0), xaxis_tickformat=".0%")
c1.plotly_chart(fig, width="stretch")
fig = px.histogram(df, x="members", nbins=21, title="Hub size")
fig.update_layout(height=320, margin=dict(l=0, r=0, t=40, b=0))
c2.plotly_chart(fig, width="stretch")
st.markdown("**Riskiest hubs** (at least 5 members)")
st.dataframe(df[df.members >= 5].sort_values(["fraud_rate", "members"], ascending=False).head(20),
             hide_index=True, width="stretch",
             column_config={"fraud_rate": st.column_config.NumberColumn(format="percent")})

st.divider()
st.subheader("Inspect a held-out test application")
test_ids = np.where(eng.split == 2)[0]
a, b, c = st.columns([1, 1, 2])
if a.button("Random fraud case", width="stretch"):
    st.session_state.gx = int(np.random.choice(test_ids[eng.y[test_ids] == 1]))
if b.button("Random legitimate case", width="stretch"):
    st.session_state.gx = int(np.random.choice(test_ids[eng.y[test_ids] == 0]))
idx = c.number_input("Application node id", int(test_ids.min()), int(test_ids.max()),
                     st.session_state.get("gx", int(test_ids[0])))
res = eng.score_index(int(idx))
d = res["decision"]
k = st.columns(3)
k[0].metric("GNN score", f"{res['score']:.3f}")
k[1].metric("Decision", d)
k[2].metric("Ground truth", "FRAUD" if res["label"] else "legitimate")
st.plotly_chart(core.neighbourhood_figure(eng, res["neighbourhood"], center_label=f"Application #{idx}",
                                          center_color=core.DECISION_COLOR[d]), width="stretch")
