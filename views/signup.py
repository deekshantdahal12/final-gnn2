import time
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

import core

core.require_bundle()
eng = core.get_engine()
F = eng.meta["form"]
th = eng.th

st.title("Open a bank account")
st.caption("Every new account is placed into the heterogeneous transaction graph and scored by the "
           "Final-GNN2 Hetero-GATv2 ensemble before it is activated.")

if "form_start" not in st.session_state:
    st.session_state.form_start = time.time()


def opts(col):
    return F[col]["options"]


def vals(col):
    return F[col]["values"] or []


def prefill(kind):
    s = core.get_raw_samples()
    pool = s[s.fraud_bool == (1 if kind == "fraud" else 0)]
    r = pool.sample(1).iloc[0].to_dict()
    n = np.random.randint(1000, 9999)
    ss = st.session_state
    ss.prefill_raw = r
    ss.prefill_label = int(r["fraud_bool"])
    ss.f_name = f"Test applicant {n}"
    ss.f_email = f"applicant{n}@{'gmail.com' if r['email_is_free'] == 1 else 'acme-corp.com'}"
    ss.f_pw = "demo-password"
    ss.f_dob = date(date.today().year - int(r["customer_age"]) - 2, 6, 15)
    ss.f_mobile = "+977 9800012345" if r["phone_mobile_valid"] == 1 else ""
    ss.f_home = "+977 01 4412345" if r["phone_home_valid"] == 1 else ""
    ss.f_zip = f"{np.random.randint(10000, 99999)}"
    for c in ["housing_status", "employment_status", "payment_type", "source", "device_os"]:
        ss[f"f_{c}"] = str(r[c])
    for c in ["income", "proposed_credit_limit"]:
        ss[f"f_{c}"] = float(r[c])
    for c in ["current_address_months_count", "prev_address_months_count", "bank_months_count"]:
        ss[f"f_{c}"] = int(r[c])
    ss.f_intended_balcon_amount = float(round(r["intended_balcon_amount"], 2))
    ss.f_has_other_cards = bool(r["has_other_cards"])
    ss.f_foreign_request = bool(r["foreign_request"])
    ss.f_keep_alive_session = bool(r["keep_alive_session"])
    ss.f_override = True
    for c in ["name_email_similarity", "session_length_in_minutes", "days_since_request",
              "zip_count_4w", "velocity_6h", "velocity_24h", "velocity_4w", "bank_branch_count_8w",
              "date_of_birth_distinct_emails_4w", "credit_risk_score"]:
        ss[f"s_{c}"] = float(r[c])
    ss.s_device_distinct_emails_8w = int(r["device_distinct_emails_8w"])
    ss.s_device_fraud_count = int(r["device_fraud_count"])


def reset():
    for k in list(st.session_state.keys()):
        if k.startswith(("f_", "s_")) or k in ("prefill_raw", "prefill_label", "last_result"):
            del st.session_state[k]
    st.session_state.form_start = time.time()


c1, c2, c3 = st.columns(3)
c1.button("Fill with a real legitimate applicant", on_click=prefill, args=("legit",),
          help="A real held-out application (BAF month 7, never used for training) labelled legitimate",
          width="stretch")
c2.button("Fill with a real fraudulent applicant", on_click=prefill, args=("fraud",),
          help="A real held-out application (BAF month 7) labelled fraud", width="stretch")
c3.button("Clear form", on_click=reset, width="stretch")
if "prefill_raw" in st.session_state:
    st.info("The form holds a **real held-out application** from the test month "
            f"(ground truth: **{'FRAUD' if st.session_state.prefill_label else 'legitimate'}**). "
            "Name, e-mail and phone numbers are placeholders: BAF does not contain them.")

os_guess, device_fp = core.device_os_from_headers()
num = lambda c: float(F[c]["median"])
SIGNALS = [("name_email_similarity", "Name / e-mail similarity"),
           ("session_length_in_minutes", "Session length (min)"),
           ("days_since_request", "Days since request"), ("zip_count_4w", "Zip applications (4 wk)"),
           ("velocity_6h", "Velocity 6 h"), ("velocity_24h", "Velocity 24 h"),
           ("velocity_4w", "Velocity 4 wk"), ("bank_branch_count_8w", "Branch applications (8 wk)"),
           ("date_of_birth_distinct_emails_4w", "E-mails with same DOB (4 wk)"),
           ("credit_risk_score", "Credit risk score")]


def init_defaults():
    """Widget defaults live in session_state so 'Fill with a real applicant' can overwrite them."""
    lv, iv = vals("proposed_credit_limit"), vals("income")
    d = {"f_name": "", "f_email": "", "f_pw": "", "f_dob": date(1990, 1, 1), "f_mobile": "",
         "f_home": "", "f_zip": "", "f_housing_status": F["housing_status"]["default"],
         "f_employment_status": F["employment_status"]["default"],
         "f_payment_type": F["payment_type"]["default"], "f_source": F["source"]["default"],
         "f_current_address_months_count": int(num("current_address_months_count")),
         "f_prev_address_months_count": -1, "f_income": iv[len(iv) // 2],
         "f_bank_months_count": int(num("bank_months_count")),
         "f_proposed_credit_limit": lv[min(1, len(lv) - 1)],
         "f_intended_balcon_amount": float(round(num("intended_balcon_amount"), 2)),
         "f_has_other_cards": False, "f_foreign_request": False, "f_keep_alive_session": False,
         "f_override": False,
         "f_device_os": os_guess if os_guess in opts("device_os") else opts("device_os")[0],
         "s_device_distinct_emails_8w": 1, "s_device_fraud_count": 0}
    for k, _ in SIGNALS:
        d[f"s_{k}"] = num(k)
    for k, v in d.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_defaults()

with st.form("signup"):
    st.subheader("Personal details")
    a, b = st.columns(2)
    full_name = a.text_input("Full name", key="f_name")
    email = b.text_input("E-mail", key="f_email")
    password = a.text_input("Password", type="password", key="f_pw")
    dob = b.date_input("Date of birth", key="f_dob", min_value=date(1920, 1, 1), max_value=date.today())
    mobile = a.text_input("Mobile phone", key="f_mobile")
    home = b.text_input("Home phone (optional)", key="f_home")

    st.subheader("Address & employment")
    a, b, c = st.columns(3)
    zip_code = a.text_input("Zip / postal code", key="f_zip")
    housing = b.selectbox("Housing status", opts("housing_status"), key="f_housing_status",
                          help="BAF anonymises these categories as codes BA-BG")
    employment = c.selectbox("Employment status", opts("employment_status"), key="f_employment_status",
                             help="BAF anonymises these categories as codes CA-CG")
    cur_addr = a.number_input("Months at current address", -1, 500, key="f_current_address_months_count")
    prev_addr = b.number_input("Months at previous address (-1 = none)", -1, 500,
                               key="f_prev_address_months_count")
    income = c.selectbox("Income bracket (decile)", vals("income"), key="f_income",
                         format_func=lambda v: f"{v:.1f}")

    st.subheader("Banking")
    a, b, c = st.columns(3)
    bank_months = a.number_input("Months with previous bank (-1 = none)", -1, 100, key="f_bank_months_count")
    payment = b.selectbox("Payment plan", opts("payment_type"), key="f_payment_type")
    credit_limit = c.selectbox("Requested credit limit", vals("proposed_credit_limit"),
                               key="f_proposed_credit_limit", format_func=lambda v: f"{v:,.0f}")
    balcon = a.number_input("Initial transfer amount (negative = none)", -20.0, 120.0,
                            key="f_intended_balcon_amount")
    source = b.selectbox("Channel", opts("source"), key="f_source")
    other_cards = c.checkbox("I already hold other credit cards", key="f_has_other_cards")
    foreign = a.checkbox("Applying from abroad", key="f_foreign_request")
    keep_alive = b.checkbox("Keep me signed in", key="f_keep_alive_session")

    with st.expander("Platform signals: computed automatically by the system (open to override for demos)"):
        override = st.checkbox("Use the values below instead of computing them", key="f_override")
        a, b, c = st.columns(3)
        dev_os = a.selectbox("Device OS (from browser)", opts("device_os"), key="f_device_os")
        sig_in = {}
        for i, (k, lab) in enumerate(SIGNALS):
            sig_in[k] = [a, b, c][(i + 1) % 3].number_input(lab, key=f"s_{k}", format="%.4f")
        sig_in["device_distinct_emails_8w"] = a.number_input("E-mails on this device (8 wk)", -1, 2,
                                                             key="s_device_distinct_emails_8w")
        sig_in["device_fraud_count"] = b.number_input("Past fraud on this device", 0, 5,
                                                      key="s_device_fraud_count")

    submitted = st.form_submit_button("Create account", type="primary", width="stretch")

if submitted:
    errs = []
    if len(full_name.strip()) < 2:
        errs.append("Enter your full name.")
    if not core.re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email or ""):
        errs.append("Enter a valid e-mail address.")
    if len(password or "") < 6:
        errs.append("Password must have at least 6 characters.")
    acc = core.read_accounts()
    if len(acc) and email in set(acc["email"]):
        errs.append("An account with this e-mail already exists.")
    if errs:
        for e in errs:
            st.error(e)
        st.stop()

    age = date.today().year - dob.year - ((date.today().month, date.today().day) < (dob.month, dob.day))
    raw = {"income": income, "prev_address_months_count": prev_addr,
           "current_address_months_count": cur_addr,
           "customer_age": int(np.clip(age // 10 * 10, 10, 90)),
           "intended_balcon_amount": balcon, "payment_type": payment, "employment_status": employment,
           "housing_status": housing, "phone_home_valid": core.phone_valid(home),
           "phone_mobile_valid": core.phone_valid(mobile), "bank_months_count": bank_months,
           "has_other_cards": int(other_cards), "proposed_credit_limit": credit_limit,
           "foreign_request": int(foreign), "source": source, "device_os": dev_os,
           "keep_alive_session": int(keep_alive), "email_is_free": core.email_is_free(email)}
    if override:
        raw.update({k: v for k, v in sig_in.items()})
    else:
        raw["name_email_similarity"] = core.name_email_similarity(full_name, email)
        raw["session_length_in_minutes"] = round((time.time() - st.session_state.form_start) / 60, 2)
        raw.update(core.platform_signals(F, email, dob, zip_code, device_fp))
    if "prefill_raw" in st.session_state:          # keep the real application's own flags
        for k in ("email_is_free", "phone_home_valid", "phone_mobile_valid"):
            raw[k] = int(st.session_state.prefill_raw[k])
    origin = "real test application" if "prefill_raw" in st.session_state else "sign-up form"
    with st.spinner("Placing the application into the graph and scoring it with the GNN ensemble..."):
        res = core.score_and_store(eng, raw, full_name, email, password, device_fp, dob, zip_code,
                                   origin=origin, true_label=st.session_state.get("prefill_label"))
    res["raw"] = raw
    res["name"] = full_name
    res["truth"] = st.session_state.get("prefill_label")
    st.session_state.last_result = res
    st.session_state.form_start = time.time()

res = st.session_state.get("last_result")
if res:
    st.divider()
    d = res["decision"]
    msg = {"APPROVE": f"Account #{res['id']} for {res['name']} is **active**. No fraud pattern found.",
           "REVIEW": f"Account #{res['id']} for {res['name']} is **on hold for manual review**.",
           "REJECT": f"Account #{res['id']} for {res['name']} was **blocked as likely fraud**."}[d]
    {"APPROVE": st.success, "REVIEW": st.warning, "REJECT": st.error}[d](msg)
    if res.get("truth") is not None:
        ok = (res["truth"] == 1) == (d != "APPROVE")
        st.caption(f"Ground truth of this real application: {'FRAUD' if res['truth'] else 'legitimate'} -> "
                   f"the system was {'right' if ok else 'wrong'}.")
    g1, g2 = st.columns([1, 1.3])
    with g1:
        st.markdown("**GNN fraud score**")
        st.plotly_chart(core.gauge(res["score"], th), width="stretch")
        st.caption(f"Approve < {th['review']:.3f} <= Review < {th['reject']:.3f} <= Reject. "
                   "Thresholds were set on the validation month (5% false-positive rate / best F1.5).")
        st.dataframe(pd.DataFrame({"model": [f"seed {s}" for s in eng.meta["seeds"]],
                                   "score": res["per_seed"]}).round(4), hide_index=True)
    with g2:
        st.markdown("**Why: features that moved the score**")
        st.plotly_chart(core.contrib_chart(res["contributions"]), width="stretch")
    st.markdown("**Where the account sits in the graph**")
    n1, n2 = st.columns([1.4, 1])
    with n1:
        st.plotly_chart(core.neighbourhood_figure(eng, res["neighbourhood"], center_label="This account",
                                                  center_color=core.DECISION_COLOR[d]),
                        width="stretch")
    with n2:
        rows = []
        for hub, info in res["neighbourhood"].items():
            rate = info["past_fraud"] / info["past_total"] if info["past_total"] else None
            rows.append({"hub": core.HUB_LABEL[hub], "members": info["size"],
                         "past fraud": info["past_fraud"],
                         "fraud rate": f"{rate:.1%}" if rate is not None else "new hub"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Each hub groups applications that share a device profile, e-mail pattern, "
                   "address area or behaviour pattern. The GNN attends over these neighbours.")
    with st.expander("Model input (raw BAF fields)"):
        st.json(res["raw"])
