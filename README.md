# Final-GNN2 · Bank Account Fraud using Heterogeneous Graph Neural Network

Streamlit system for the final-year project: every new bank account is placed into the
heterogeneous graph (Application ↔ Device / Email / Zip / Behaviour hubs) and scored by the
trained Final-GNN2 Hetero-GATv2 ensemble **before it is activated**.

| Page | What it does |
|---|---|
| Create account | Customer sign-up form. Derives the BAF fields (name-email similarity, free e-mail, phone validity, device OS from the browser, session length, velocity signals), runs the GNN and approves, holds for review or blocks the account, with an explanation and the account's graph neighbourhood. Buttons pre-fill the form with real held-out (test-month) applications. |
| Dashboard | KPIs, decision mix, score distribution, sign-ups over time, top risk drivers, accuracy on applications with known outcome, recent accounts. Sidebar can replay real held-out applications through the pipeline. |
| Review queue | Analyst view of held / blocked accounts: confirm fraud or clear. |
| Graph explorer | Hub statistics, riskiest hubs, neighbourhood of any test application. |
| Model performance | Test-month metrics vs Final-GNN, ROC / PR curves, threshold explorer, confusion matrix, Precision@K. |
| About | Project summary and graph schema. |

## 1. Produce the model bundle (Kaggle)
1. Open the **Final-GNN2** notebook (or import `Final-GNN2.ipynb` from this folder).
2. Inputs: *Resampled-dataset* **and** the original *Bank Account Fraud Dataset Suite (NeurIPS 2022)*
   (needed to calibrate the sign-up form against the raw BAF fields).
3. Accelerator: GPU. Run all. The last cell writes `final_gnn2_bundle.zip` and prints a self-check
   (raw test applications scored through the app engine).
4. Download `final_gnn2_bundle.zip` from the Output panel.

## 2. Run on your laptop
```bash
pip install -r requirements.txt
# unzip final_gnn2_bundle.zip into ./bundle  (meta.json must be directly inside bundle/)
streamlit run streamlit_app.py
```

## 3. Deploy on Streamlit Community Cloud
The bundle (~200 MB) is too big for a normal GitHub file, so the app downloads it on first start:
1. Push this folder to a GitHub repository (the `bundle/` contents are git-ignored).
2. Upload `final_gnn2_bundle.zip` somewhere with a direct download link, e.g. as an asset of a
   GitHub Release of the same repository (public repo).
3. share.streamlit.io → Create app → pick the repo, main file `streamlit_app.py`.
4. Advanced settings → Secrets:
   ```toml
   BUNDLE_URL = "https://github.com/<user>/<repo>/releases/download/v1/final_gnn2_bundle.zip"
   ```

Accounts are stored in `accounts.db` (SQLite). On Streamlit Cloud this file resets when the app restarts.
