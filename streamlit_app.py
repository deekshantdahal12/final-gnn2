"""Final-GNN2: Bank Account Fraud using Heterogeneous Graph Neural Network. Streamlit app.
Run:  streamlit run streamlit_app.py"""
import streamlit as st

st.set_page_config(page_title="Final-GNN2 · Bank Account Fraud", page_icon="🛡️", layout="wide")

pages = {
    "Customer": [st.Page("views/signup.py", title="Create account", icon="📝")],
    "Fraud team": [
        st.Page("views/overview.py", title="Dashboard", icon="📊", default=True),
        st.Page("views/review.py", title="Review queue", icon="🕵️"),
        st.Page("views/graph_explorer.py", title="Graph explorer", icon="🕸️"),
        st.Page("views/performance.py", title="Model performance", icon="📈"),
    ],
    "Project": [st.Page("views/about.py", title="About Final-GNN2", icon="ℹ️")],
}
with st.sidebar:
    st.markdown("### 🛡️ Final-GNN2")
    st.caption("Bank Account Fraud using Heterogeneous Graph Neural Network")
st.navigation(pages).run()
