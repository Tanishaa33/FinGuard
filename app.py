import sys
from pathlib import Path

import streamlit as st
import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prediction import predict_fraud
from preprocessing import model_config


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FinGuard | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. MODERN OBSIDIAN DARK THEME CSS
# ============================================================

BG = "#090D16"
SIDEBAR = "#0D1322"
CARD = "#111827"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
BORDER = "#1E293B"
ACCENT = "#10B981"      # Emerald
CYAN = "#38BDF8"
INPUT_BG = "#1E293B"

st.markdown(
    f"""
    <style>
    /* Base App */
    .stApp {{
        background-color: {BG};
        color: {TEXT};
    }}

    .block-container {{
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background-color: {SIDEBAR};
        border-right: 1px solid {BORDER};
    }}

    [data-testid="stSidebar"] * {{
        color: {TEXT};
    }}

    /* Typography */
    h1, h2, h3, h4 {{
        color: {TEXT} !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }}

    p, label, li, span {{
        color: {TEXT};
    }}

    .subtitle {{
        color: {MUTED};
        font-size: 15px;
        margin-top: -12px;
        margin-bottom: 24px;
    }}

    /* Metric Cards */
    .metric-card {{
        background: linear-gradient(145deg, {CARD} 0%, #0F172A 100%);
        border: 1px solid {BORDER};
        border-radius: 16px;
        padding: 22px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }}

    .metric-card:hover {{
        border-color: {CYAN};
        transform: translateY(-2px);
    }}

    .metric-label {{
        color: {MUTED};
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }}

    .metric-value {{
        color: {TEXT};
        font-size: 30px;
        font-weight: 800;
        margin-top: 6px;
    }}

    /* Hero Banner */
    .hero-box {{
        background: linear-gradient(135deg, #111827 0%, #064E3B 150%);
        border: 1px solid #1E293B;
        border-radius: 18px;
        padding: 28px;
        margin-bottom: 24px;
    }}

    .badge {{
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.15);
        color: {ACCENT};
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 12px;
    }}

    /* Buttons */
    .stButton > button {{
        background: linear-gradient(90deg, {ACCENT} 0%, {CYAN} 100%);
        color: #090D16 !important;
        border: none;
        border-radius: 10px;
        padding: 12px 24px;
        font-weight: 700;
        font-size: 15px;
        transition: opacity 0.2s ease;
    }}

    .stButton > button:hover {{
        opacity: 0.9;
        color: #090D16 !important;
    }}

    .stDownloadButton button {{
        background-color: {CYAN};
        color: #090D16 !important;
        border-radius: 10px;
        border: none;
        font-weight: 700;
    }}

    /* Form Inputs & Expander */
    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] {{
        background-color: {INPUT_BG} !important;
        color: {TEXT} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 10px;
    }}

    [data-testid="stExpander"] {{
        background-color: {CARD};
        border: 1px solid {BORDER};
        border-radius: 12px;
    }}

    /* Dividers & Tables */
    hr {{
        border-color: {BORDER};
        margin: 1.8rem 0;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 12px;
        overflow: hidden;
    }}
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. CONFIGURATION & UI HELPERS
# ============================================================

THRESHOLD = float(model_config["threshold"])


def page_header(title, description):
    st.markdown(f"# {title}")
    st.markdown(f'<p class="subtitle">{description}</p>', unsafe_allow_html=True)


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_prediction_result(probability, prediction):
    percentage = probability * 100
    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        metric_card("Fraud Risk Score", f"{percentage:.2f}%")
    with c2:
        metric_card("Decision", prediction.upper())

    st.write("")
    if prediction == "Fraud":
        st.error("⚠️ High Fraud Risk Detected — Flagged for review.")
    else:
        st.success("✅ Transaction Appears Legitimate.")


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("## 🛡️ FinGuard")
st.sidebar.caption("Real-Time Fraud Detection")
st.sidebar.divider()

page = st.sidebar.radio(
    "MENU",
    ["Overview", "Single Check", "Batch Upload"],
    label_visibility="collapsed"
)

st.sidebar.divider()
st.sidebar.caption(f"Model: Logistic Regression\n\nThreshold: {THRESHOLD:.2f}")


# ============================================================
# 6. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    page_header(
        "FinGuard Dashboard",
        "Fast, lightweight machine learning screening for financial transactions."
    )

    st.markdown(
        f"""
        <div class="hero-box">
            <span class="badge">● SYSTEM ONLINE</span>
            <h2 style="margin:0;">Intelligent Fraud Screening</h2>
            <p style="color:{MUTED}; margin-top:8px; margin-bottom:0;">
                Analyze individual transactions in real time or upload CSV files for instant batch scoring.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Model Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Accuracy", "99.10%")
    with c2:
        metric_card("Precision", "58.06%")
    with c3:
        metric_card("Recall", "56.25%")
    with c4:
        metric_card("F1 Score", "57.14%")

    st.divider()

    st.subheader("Training Data Summary")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Total Records", "20,000")
    with c2:
        metric_card("Legitimate", "19,785")
    with c3:
        metric_card("Fraudulent", "215")


# ============================================================
# 7. SINGLE TRANSACTION CHECK
# ============================================================

elif page == "Single Check":

    page_header(
        "Single Transaction Check",
        "Enter the key transaction details below to calculate fraud risk."
    )

    with st.form("single_transaction_form"):

        # Primary, high-impact fields shown prominently
        c1, c2 = st.columns(2)

        with c1:
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=250.0, step=10.0)
            transactions_24h = st.number_input("Transactions in Last 24 Hours", min_value=0, value=3)
            card_present = st.selectbox("Card Present", ["yes", "no"])

        with c2:
            distance = st.number_input("Distance From Home (KM)", min_value=0.0, value=10.0, step=1.0)
            international = st.selectbox("International Transaction", ["no", "yes"])
            transaction_type = st.selectbox(
                "Transaction Type",
                ["online", "pos", "contactless", "atm"]
            )

        st.write("")

        # Remaining 6 model features tucked cleanly inside an expander
        with st.expander("Advanced Transaction Details"):
            a1, a2 = st.columns(2)

            with a1:
                average_amount = st.number_input("30-Day Avg Amount ($)", min_value=0.0, value=180.0, step=10.0)
                account_age = st.number_input("Account Age (Days)", min_value=0, value=1200)
                time_value = st.number_input("Transaction Time (Seconds)", min_value=0.0, value=50000.0)

            with a2:
                merchant = st.selectbox(
                    "Merchant Category",
                    ["electronics", "fashion", "fuel", "grocery", "health", "restaurant", "travel"]
                )
                location = st.selectbox(
                    "Location Type",
                    ["same_city", "nearby_city", "different_state", "international"]
                )
                device = st.selectbox(
                    "Device Type",
                    ["mobile", "desktop", "pos_terminal", "atm"]
                )

        st.write("")
        submitted = st.form_submit_button("Analyze Transaction", use_container_width=True)

    if submitted:
        # All 12 features preserved in exact schema order
        transaction = {
            "Time": time_value,
            "Amount": amount,
            "Merchant_Category": merchant,
            "Transaction_Type": transaction_type,
            "Location_Type": location,
            "Device_Type": device,
            "Card_Present": card_present,
            "Account_Age_Days": account_age,
            "Transactions_Last_24H": transactions_24h,
            "Customer_Avg_Amount_30D": average_amount,
            "Distance_From_Home_KM": distance,
            "International_Transaction": international
        }

        try:
            result = predict_fraud(pd.DataFrame([transaction]))
            probability = float(result["Fraud_Probability"].iloc[0])
            prediction = result["Prediction"].iloc[0]
            show_prediction_result(probability, prediction)

        except Exception as error:
            st.error(f"Prediction error: {error}")


# ============================================================
# 8. BATCH UPLOAD
# ============================================================

elif page == "Batch Upload":

    page_header(
        "Batch Transaction Upload",
        "Upload a CSV containing the 12 transaction feature columns for bulk scoring."
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if uploaded_file is not None:
        try:
            batch_data = pd.read_csv(uploaded_file)
            st.caption(f"Loaded {len(batch_data):,} rows")
            st.dataframe(batch_data.head(5), use_container_width=True)

            if st.button("Run Batch Prediction", use_container_width=True):
                with st.spinner("Scoring transactions..."):
                    results = predict_fraud(batch_data)

                fraud_count = int((results["Prediction"] == "Fraud").sum())
                legitimate_count = int((results["Prediction"] == "Legitimate").sum())

                st.divider()
                c1, c2, c3 = st.columns(3)
                with c1:
                    metric_card("Total Processed", f"{len(results):,}")
                with c2:
                    metric_card("Flagged Fraud", f"{fraud_count:,}")
                with c3:
                    metric_card("Legitimate", f"{legitimate_count:,}")

                st.write("")
                st.dataframe(results, use_container_width=True)

                csv_data = results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Scored CSV",
                    data=csv_data,
                    file_name="finguard_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as error:
            st.error(f"File processing error: {error}")