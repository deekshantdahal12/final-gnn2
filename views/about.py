import streamlit as st

import core

st.title("About the project")
st.markdown("""
### Bank Account Fraud using Heterogeneous Graph Neural Network (Final-GNN2)

Fraudsters opening bank accounts rarely act alone: they reuse devices, e-mail patterns, addresses
and behaviour. This project turns every account application into a node of a **heterogeneous graph**
and lets a **graph attention network** judge each new application together with the applications
it resembles.

**Data:** the NeurIPS 2022 *Bank Account Fraud* (BAF) dataset, about 1 million applications with a
1.1% fraud rate. Months 0-5 are used for training, month 6 for validation and thresholds, and
month 7 for the final test.
""")

st.graphviz_chart("""
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
  A [label="Application\\n(61 features)", fillcolor="#e0e7ff"];
  D [label="Device hub\\nOS, payment, channel,\\ndevice fraud, velocity 6h, emails/device", fillcolor="#f1f5f9"];
  E [label="Email hub\\nfree e-mail, name similarity,\\ncredit risk, emails per DOB", fillcolor="#f1f5f9"];
  Z [label="Zip / address hub\\nzip volume, months at address,\\nhousing status", fillcolor="#f1f5f9"];
  B [label="Behaviour hub\\nvelocity 24h / 4wk,\\nsession length", fillcolor="#f1f5f9"];
  A -> D [label="uses_device", dir=both]; A -> E [label="has_email", dir=both];
  A -> Z [label="in_zip", dir=both]; A -> B [label="has_behavior", dir=both];
}
""")

st.markdown("""
### How a new account is checked
1. The sign-up form and the platform's own signals (device, session length, velocity) produce the
   raw BAF fields, which are encoded exactly like the training data.
2. The application joins one hub of each type, the one whose members share its device profile,
   e-mail pattern, address pattern and behaviour (at most 20 members per hub).
3. Three Hetero-GATv2 models (different seeds) run 2 layers of attention over the application, its
   4 hubs and up to 15 past applications per hub. Their scores are averaged.
4. The score is compared with two thresholds chosen on the validation month:
   **Approve**, **Review** (score above the 5%-false-positive point) or **Reject**
   (score above the best F1.5 point).
5. Gradient x input over the application's own features explains which fields drove the score.

### Model
* Per-node-type input projection, 2 x HeteroConv(GATv2, 4 heads) with residual + LayerNorm,
  jumping-knowledge readout and an ego-feature branch (fraud camouflage).
* Class imbalance handled inside the GNN: label-balanced neighbour sampling (all fraud + 10x legit
  per epoch) and focal loss, with no synthetic rows.
* Two data problems fixed from the first version: SMOTE copies made fraud trivially recognisable
  ("synthetic = fraud"), and four hub-rate columns leaked the training labels.
""")

if core.ensure_bundle():
    eng = core.get_engine()
    m = eng.meta["metrics"]
    st.markdown("### Results on the test month")
    st.table({"metric": ["PR-AUC", "ROC-AUC", "Recall @ 5% FPR", "F1"],
              "Final-GNN (first version)": [m["prev_final_gnn"].get(k) for k in
                                            ["pr_auc", "roc_auc", "recall_at_5fpr", "f1"]],
              "Final-GNN2": [round(m["fbeta"][k], 4) for k in ["pr_auc", "roc_auc", "recall_at_5fpr", "f1"]]})
