"""Shared helpers for the Final-GNN2 Streamlit app: bundle + engine loading, the accounts
database, sign-up signal derivation and the charts used on several pages."""
import difflib
import hashlib
import json
import os
import re
import sqlite3
import urllib.request
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).parent
BUNDLE_DIR = Path(os.environ.get("FINAL_GNN2_BUNDLE", APP_DIR / "bundle"))
DB_PATH = Path(os.environ.get("FINAL_GNN2_DB", APP_DIR / "accounts.db"))

DECISION_COLOR = {"APPROVE": "#2e9d5b", "REVIEW": "#e0a325", "REJECT": "#d64545"}
STATUS_OF = {"APPROVE": "Active", "REVIEW": "Pending review", "REJECT": "Blocked"}
HUB_LABEL = {"device": "Device hub", "email": "Email hub", "zip": "Zip / address hub",
             "behavior": "Behaviour hub"}
FREE_EMAIL = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "live.com", "aol.com",
              "icloud.com", "mail.com", "gmx.com", "proton.me", "protonmail.com", "yandex.com",
              "zoho.com", "msn.com"}
FEATURE_LABEL = {
    "income": "Income bracket", "name_email_similarity": "Name / email similarity",
    "prev_address_months_count": "Months at previous address",
    "current_address_months_count": "Months at current address", "customer_age": "Age",
    "days_since_request": "Days since request", "intended_balcon_amount": "Initial transfer amount",
    "payment_type": "Payment plan", "zip_count_4w": "Applications from same zip (4 wk)",
    "velocity_6h": "Application velocity (6 h)", "velocity_24h": "Application velocity (24 h)",
    "velocity_4w": "Application velocity (4 wk)", "bank_branch_count_8w": "Branch applications (8 wk)",
    "date_of_birth_distinct_emails_4w": "Emails with same date of birth (4 wk)",
    "employment_status": "Employment status", "credit_risk_score": "Credit risk score",
    "email_is_free": "Free email provider", "housing_status": "Housing status",
    "phone_home_valid": "Home phone valid", "phone_mobile_valid": "Mobile phone valid",
    "bank_months_count": "Months with previous bank", "has_other_cards": "Has other cards",
    "proposed_credit_limit": "Requested credit limit", "foreign_request": "Foreign request",
    "source": "Channel", "session_length_in_minutes": "Session length (min)",
    "device_os": "Device OS", "keep_alive_session": "Keep me signed in",
    "device_distinct_emails_8w": "Emails used on this device (8 wk)",
    "device_fraud_count": "Past fraud on this device"}


# ------------------------------------------------------------------ bundle & engine
def ensure_bundle():
    if (BUNDLE_DIR / "meta.json").exists():
        return True
    url = None
    try:
        url = st.secrets.get("BUNDLE_URL")
    except Exception:
        url = os.environ.get("BUNDLE_URL")
    if url:
        BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
        zpath = BUNDLE_DIR / "bundle.zip"
        try:
            with st.spinner("Downloading the trained Final-GNN2 model bundle (first start only)..."):
                urllib.request.urlretrieve(url, zpath)
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(BUNDLE_DIR)
                zpath.unlink()
        except Exception as e:
            st.warning(f"Could not download the model bundle from BUNDLE_URL ({e}).")
            return False
        return (BUNDLE_DIR / "meta.json").exists()
    return False


def require_bundle():
    if not ensure_bundle():
        st.error("The trained model bundle is missing.")
        st.markdown(
            "1. Run the **Final-GNN2** notebook on Kaggle (with the original *Bank Account Fraud "
            "Dataset Suite (NeurIPS 2022)* added as an Input).\n"
            "2. Download `final_gnn2_bundle.zip` from the notebook's Output panel.\n"
            f"3. Unzip it into `{BUNDLE_DIR}` (so that `meta.json` is directly inside), "
            "or set `BUNDLE_URL` in the app secrets to a direct download link of the zip.")
        st.stop()


@st.cache_resource(show_spinner="Loading the Final-GNN2 graph and model ensemble...")
def get_engine():
    from fraud_engine import FraudEngine
    eng = FraudEngine(str(BUNDLE_DIR))
    # replay accounts created earlier so the graph remembers them
    for _, r in read_accounts().iterrows():
        try:
            x = np.frombuffer(r["x_blob"], dtype=np.float32)
            pl = {k: int(v) for k, v in json.loads(r["placement"]).items()}
            eng.add_to_graph(x, pl)
        except Exception:
            pass
    return eng


@st.cache_data
def get_performance():
    p = np.load(BUNDLE_DIR / "performance.npz")
    return {k: p[k] for k in p.files}


@st.cache_data
def get_raw_samples():
    return pd.read_csv(BUNDLE_DIR / "raw_samples.csv")


# ------------------------------------------------------------------ database
def _con():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("""CREATE TABLE IF NOT EXISTS accounts (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, full_name TEXT, email TEXT,
        password_hash TEXT, device_fp TEXT, dob TEXT, zip TEXT, source TEXT, origin TEXT,
        score REAL, decision TEXT, status TEXT, true_label INTEGER,
        raw_json TEXT, contrib_json TEXT, neigh_json TEXT, placement TEXT, x_blob BLOB,
        reviewed_at TEXT, review_label TEXT, review_note TEXT)""")
    return con


def save_account(**kw):
    con = _con()
    cols = ",".join(kw)
    con.execute(f"INSERT INTO accounts ({cols}) VALUES ({','.join('?' * len(kw))})", list(kw.values()))
    con.commit()
    rid = con.execute("SELECT last_insert_rowid()").fetchone()[0]
    con.close()
    return rid


def read_accounts():
    con = _con()
    df = pd.read_sql_query("SELECT * FROM accounts ORDER BY id DESC", con)
    con.close()
    if len(df):
        df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def review_account(rid, label, note):
    con = _con()
    status = "Blocked (confirmed fraud)" if label == "fraud" else "Active (cleared)"
    con.execute("UPDATE accounts SET review_label=?, review_note=?, reviewed_at=?, status=? WHERE id=?",
                (label, note, datetime.now().isoformat(timespec="seconds"), status, rid))
    con.commit()
    con.close()


def clear_accounts():
    con = _con()
    con.execute("DELETE FROM accounts")
    con.commit()
    con.close()


def hash_password(pw):
    salt = os.urandom(16)
    return salt.hex() + ":" + hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 100_000).hex()


# ------------------------------------------------------------------ sign-up signal derivation
def name_email_similarity(name, email):
    local = email.split("@")[0].lower()
    nm = re.sub(r"[^a-z]", "", name.lower())
    loc = re.sub(r"[^a-z]", "", local)
    if not nm or not loc:
        return 0.0
    return round(difflib.SequenceMatcher(None, nm, loc).ratio(), 4)


def email_is_free(email):
    return int(email.split("@")[-1].lower().strip() in FREE_EMAIL)


def phone_valid(p):
    return int(bool(re.fullmatch(r"\+?[0-9][0-9 \-]{6,16}", (p or "").strip())))


def device_os_from_headers():
    ua = ""
    try:
        ua = st.context.headers.get("User-Agent", "") or ""
    except Exception:
        pass
    u = ua.lower()
    if "windows" in u:
        os_ = "windows"
    elif "android" in u:
        os_ = "linux"
    elif "iphone" in u or "ipad" in u:
        os_ = "other"
    elif "mac os x" in u or "macintosh" in u:
        os_ = "macintosh"
    elif "x11" in u:
        os_ = "x11"
    elif "linux" in u:
        os_ = "linux"
    else:
        os_ = "other"
    return os_, hashlib.sha1(ua.encode()).hexdigest()[:12]


def platform_signals(defaults, email, dob, zip_code, device_fp):
    """Velocity-style signals a real platform computes from its own traffic. They start from
    the BAF population median and grow with matching sign-ups recorded in this app."""
    acc = read_accounts()
    now = datetime.now()
    med = lambda c: defaults[c]["median"]
    sig = {c: med(c) for c in ["days_since_request", "zip_count_4w", "velocity_6h", "velocity_24h",
                                "velocity_4w", "bank_branch_count_8w",
                                "date_of_birth_distinct_emails_4w", "credit_risk_score"]}
    dev_emails, dev_fraud = 0, 0
    if len(acc):
        last = lambda d: acc[acc.created_at >= now - timedelta(days=d)]
        sig["velocity_6h"] += len(acc[acc.created_at >= now - timedelta(hours=6)])
        sig["velocity_24h"] += len(last(1))
        sig["velocity_4w"] += len(last(28))
        sig["zip_count_4w"] += int((last(28)["zip"] == zip_code).sum())
        sig["date_of_birth_distinct_emails_4w"] += int(last(28).loc[last(28)["dob"] == dob, "email"].nunique())
        d8 = last(56)
        dev_emails = int(d8.loc[d8["device_fp"] == device_fp, "email"].nunique())
        dev_fraud = int(((acc["device_fp"] == device_fp) & (acc["status"].str.startswith("Blocked"))).sum())
    sig["device_distinct_emails_8w"] = min(dev_emails + (0 if email in set(acc.get("email", [])) else 1), 2)
    sig["device_fraud_count"] = min(dev_fraud, int(defaults["device_fraud_count"]["max"]))
    return sig


def score_and_store(eng, raw, full_name, email, password, device_fp, dob, zip_code,
                    origin="sign-up form", true_label=None):
    res = eng.score(raw, explain=True, add_to_graph=True,
                    seed=int(hashlib.sha1(email.encode()).hexdigest()[:6], 16))
    neigh = {k: {kk: vv for kk, vv in v.items()} for k, v in res["neighbourhood"].items()}
    rid = save_account(
        created_at=datetime.now().isoformat(timespec="seconds"), full_name=full_name, email=email,
        password_hash=hash_password(password) if password else None, device_fp=device_fp,
        dob=str(dob), zip=str(zip_code), source=raw.get("source"), origin=origin,
        score=res["score"], decision=res["decision"], status=STATUS_OF[res["decision"]],
        true_label=true_label, raw_json=json.dumps({k: (v.item() if hasattr(v, "item") else v)
                                                    for k, v in raw.items()}),
        contrib_json=json.dumps(res["contributions"]), neigh_json=json.dumps(neigh),
        placement=json.dumps({k: int(v) for k, v in res["placement"].items()}),
        x_blob=res["x"].astype(np.float32).tobytes())
    res["id"] = rid
    return res


# ------------------------------------------------------------------ charts
def gauge(score, th):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"valueformat": ".3f"},
        gauge={"axis": {"range": [0, 1]}, "bar": {"color": "#1f2937", "thickness": 0.25},
               "steps": [{"range": [0, th["review"]], "color": "#d5f0df"},
                         {"range": [th["review"], th["reject"]], "color": "#fbe8c0"},
                         {"range": [th["reject"], 1], "color": "#f6caca"}],
               "threshold": {"line": {"color": "#d64545", "width": 3}, "value": th["reject"]}}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=10, b=0))
    return fig


def contrib_chart(contribs, k=10):
    top = contribs[:k][::-1]
    names = [FEATURE_LABEL.get(n, n) for n, _ in top]
    vals = [v for _, v in top]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                           marker_color=["#d64545" if v > 0 else "#2e9d5b" for v in vals]))
    fig.update_layout(height=40 + 28 * len(top), margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="← lowers risk    contribution to the GNN score    raises risk →")
    return fig


def neighbourhood_figure(eng, neigh, center_label="New application", center_color="#1f2937",
                         extra_counts=None):
    """Star layout: the application in the middle, its 4 hubs around it, sampled past
    applications of each hub on the outside (red = confirmed fraud, green = legitimate)."""
    xs, ys, colors, texts, sizes = [0.0], [0.0], [center_color], [center_label], [26]
    ex, ey = [], []
    for i, (hub, info) in enumerate(neigh.items()):
        ang = np.pi / 4 + i * np.pi / 2
        hx, hy = 1.0 * np.cos(ang), 1.0 * np.sin(ang)
        rate = info["past_fraud"] / info["past_total"] if info["past_total"] else 0.0
        xs.append(hx); ys.append(hy); colors.append("#6366f1"); sizes.append(20)
        texts.append(f"{HUB_LABEL[hub]}<br>{info['size']} members<br>past fraud {info['past_fraud']} "
                     f"({rate:.1%})")
        ex += [0, hx, None]; ey += [0, hy, None]
        mem = info["sampled"][:14]
        for j, a in enumerate(mem):
            t = ang + (j - (len(mem) - 1) / 2) * 0.11
            mx, my = hx + 0.75 * np.cos(t), hy + 0.75 * np.sin(t)
            lab = int(eng.y[a])
            xs.append(mx); ys.append(my); sizes.append(9)
            colors.append("#d64545" if lab else "#2e9d5b")
            texts.append(f"Past application #{a}<br>{'confirmed fraud' if lab else 'legitimate'}")
            ex += [hx, mx, None]; ey += [hy, my, None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#cbd5e1", width=1),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(color=colors, size=sizes,
                             line=dict(color="white", width=1)), text=texts,
                             hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(height=460, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
    return fig
