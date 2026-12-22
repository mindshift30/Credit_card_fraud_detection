"""Streamlit demo for scoring synthetic credit-card transactions."""

from __future__ import annotations

import hashlib
from datetime import date, datetime, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import RAW_COLUMNS, build_features


ROOT = Path(__file__).resolve().parent
PIPELINE_PATH = ROOT / "fraud_pipeline.pkl"
SAMPLE_PATH = ROOT / "sample_queue.csv"
PAGE_SIZE = 50

st.set_page_config(page_title="Transaction Risk Desk", page_icon="", layout="wide")
st.markdown(
    """
    <style>
    .block-container { max-width: 1280px; padding-top: 2rem; }
    [data-testid="stMetric"] { border-left: 3px solid #087f8c; padding-left: 1rem; }
    h1 { color: #173b45; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Transaction Risk Desk")
st.caption("Synthetic-data fraud scoring demo")

st.sidebar.header("Decision thresholds")
review_threshold = st.sidebar.slider("Review from", 0, 99, 30, format="%d%%")
block_threshold_setting = st.sidebar.slider("Block above", 1, 100, 70, format="%d%%")
block_threshold = max(block_threshold_setting, review_threshold + 1)
if block_threshold != block_threshold_setting:
    st.sidebar.caption(f"Block threshold adjusted to {block_threshold}% to stay above Review.")

if not PIPELINE_PATH.exists():
    st.error("The model file is missing. In the project folder, run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_pipeline():
    return joblib.load(PIPELINE_PATH)


pipeline = load_pipeline()
category_options = pipeline.named_steps["preprocess"].named_transformers_["category"].categories_[0]
category_options = [str(category) for category in category_options]


def score_chunks(chunks) -> pd.DataFrame:
    scored_parts = []
    row_offset = 0
    fraud_class_index = int(np.flatnonzero(pipeline.classes_ == 1)[0])
    for raw in chunks:
        raw = raw.reset_index(drop=True)
        features = build_features(raw)
        risks = pipeline.predict_proba(features)[:, fraud_class_index] * 100
        timestamps = pd.to_datetime(raw["trans_date_trans_time"])
        scored_parts.append(
            pd.DataFrame(
                {
                    "row_number": np.arange(row_offset + 1, row_offset + len(raw) + 1),
                    "transaction_time": timestamps.astype(str),
                    "category": features["category"].to_numpy(),
                    "amount": features["amt"].to_numpy(),
                    "customer_age": features["customer_age"].to_numpy(),
                    "city_population": features["city_pop"].to_numpy(),
                    "distance_km": features["distance_km"].to_numpy(),
                    "risk_score": risks,
                }
            )
        )
        row_offset += len(raw)
    if not scored_parts:
        raise ValueError("The uploaded CSV has no transactions to score.")
    return pd.concat(scored_parts, ignore_index=True)


def score_csv_path(path: Path) -> pd.DataFrame:
    chunks = pd.read_csv(
        path,
        usecols=lambda column: column in RAW_COLUMNS,
        chunksize=50_000,
    )
    return score_chunks(chunks)


def decision_for(risk: float) -> str:
    decision = "Review"
    if risk < review_threshold:
        decision = "Approve"
    elif risk > block_threshold:
        decision = "Block"
    return decision


def summarize_dashboard(data: pd.DataFrame, source: str) -> None:
    if data.empty:
        st.info("No transactions are available yet. Upload a CSV in Review queue to populate the dashboard.")
        return
    flagged = data[data["risk_score"] >= review_threshold]
    first, second = st.columns(2)
    first.metric("Total transactions", f"{len(data):,}")
    second.metric("Flagged for review or block", f"{len(flagged):,}")
    st.caption(f"Dashboard data: {source}. Transactions at or above the Review threshold are counted as flagged.")

    left, right = st.columns(2)
    with left:
        st.subheader("Flagged by category")
        category_counts = flagged["category"].value_counts().rename_axis("Category").to_frame("Transactions")
        st.bar_chart(category_counts)
    with right:
        st.subheader("Risk score distribution")
        bins = pd.cut(data["risk_score"], bins=np.arange(0, 110, 10), include_lowest=True)
        histogram = bins.value_counts(sort=False).rename_axis("Risk score").to_frame("Transactions")
        histogram.index = histogram.index.astype(str)
        st.bar_chart(histogram)


check_tab, queue_tab, dashboard_tab = st.tabs(
    ["Check transaction", "Review queue", "Dashboard"]
)

with check_tab:
    st.subheader("Check a transaction")
    with st.form("transaction_form"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            amount = st.number_input("Amount ($)", min_value=0.0, value=50.0, step=1.0)
            category = st.selectbox("Category", category_options)
            transaction_date = st.date_input("Transaction date", value=date.today())
            transaction_time = st.time_input("Transaction time", value=time(12, 0))
        with col_b:
            customer_age = st.number_input("Customer age", min_value=18, max_value=120, value=35)
            city_population = st.number_input("City population", min_value=0, value=50_000, step=1_000)
            customer_lat = st.number_input("Customer latitude", min_value=-90.0, max_value=90.0, value=40.7128, format="%.5f")
            customer_lon = st.number_input("Customer longitude", min_value=-180.0, max_value=180.0, value=-74.0060, format="%.5f")
        with col_c:
            merchant_lat = st.number_input("Merchant latitude", min_value=-90.0, max_value=90.0, value=40.7306, format="%.5f")
            merchant_lon = st.number_input("Merchant longitude", min_value=-180.0, max_value=180.0, value=-73.9352, format="%.5f")
        submitted = st.form_submit_button("Check risk", type="primary")

    if submitted:
        transaction = pd.DataFrame(
            [
                {
                    "trans_date_trans_time": datetime.combine(transaction_date, transaction_time),
                    "category": category,
                    "amt": amount,
                    "city_pop": city_population,
                    "customer_age": customer_age,
                    "lat": customer_lat,
                    "long": customer_lon,
                    "merch_lat": merchant_lat,
                    "merch_long": merchant_lon,
                }
            ]
        )
        features = build_features(transaction)
        class_index = int(np.flatnonzero(pipeline.classes_ == 1)[0])
        risk = float(pipeline.predict_proba(features)[0, class_index] * 100)
        decision = decision_for(risk)
        st.metric("Fraud risk score", f"{risk:.1f}%")
        if decision == "Approve":
            st.success("Decision: Approve")
        elif decision == "Review":
            st.warning("Decision: Review")
        else:
            st.error("Decision: Block")

with queue_tab:
    st.subheader("Review queue")
    st.write("Upload a synthetic transaction CSV. Identifier columns are ignored and are not retained for scoring.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], key="queue_upload")
    fingerprint = st.session_state.get("queue_fingerprint", "no-upload")
    if uploaded_file is not None:
        uploaded_file.seek(0)
        content_hash = hashlib.file_digest(uploaded_file, "sha256").hexdigest()
        uploaded_file.seek(0)
        fingerprint = f"{uploaded_file.name}-{uploaded_file.size}-{content_hash}"
        if st.session_state.get("queue_fingerprint") != fingerprint:
            try:
                with st.spinner("Scoring every transaction..."):
                    chunks = pd.read_csv(
                        uploaded_file,
                        usecols=lambda column: column in RAW_COLUMNS,
                        chunksize=50_000,
                    )
                    scored_data = score_chunks(chunks)
                st.session_state["queue_fingerprint"] = fingerprint
                st.session_state["queue_data"] = scored_data
                st.session_state["queue_decisions"] = {}
                st.session_state["dashboard_data"] = scored_data[["category", "risk_score"]].copy()
                st.session_state["dashboard_source"] = uploaded_file.name
            except Exception as error:
                st.error(f"Could not score this CSV: {error}")

    if "queue_data" in st.session_state:
        queue_data = st.session_state["queue_data"]
        flagged = queue_data[queue_data["risk_score"] >= review_threshold].sort_values(
            "risk_score", ascending=False
        ).reset_index(drop=True)
        st.caption(f"{len(queue_data):,} transactions scored; {len(flagged):,} flagged at the current threshold.")
        if flagged.empty:
            st.info("No transactions meet the current Review threshold.")
        else:
            pages = (len(flagged) + PAGE_SIZE - 1) // PAGE_SIZE
            page_options = [f"{page} / {pages}" for page in range(1, pages + 1)]
            page_choice = st.selectbox("Queue page", page_options, key=f"queue_page_{fingerprint}_{review_threshold}_{block_threshold}")
            page_number = int(page_choice.split(" /")[0])
            start = (page_number - 1) * PAGE_SIZE
            page = flagged.iloc[start : start + PAGE_SIZE].copy()
            decisions = st.session_state.setdefault("queue_decisions", {})
            page["Review decision"] = page["row_number"].map(
                lambda row: decisions.get(int(row), "Pending")
            )
            edited = st.data_editor(
                page,
                key=f"queue_editor_{fingerprint}_{review_threshold}_{block_threshold}_{page_number}",
                hide_index=True,
                width="stretch",
                height=420,
                disabled=[column for column in page.columns if column != "Review decision"],
                column_config={
                    "risk_score": st.column_config.NumberColumn("Risk (%)", format="%.1f%%"),
                    "Review decision": st.column_config.SelectboxColumn(
                        "Review decision",
                        options=["Pending", "Confirmed fraud", "False alarm"],
                        required=True,
                    ),
                },
            )
            for _, row in edited.iterrows():
                decisions[int(row["row_number"])] = row["Review decision"]
            export = flagged.copy()
            export["Review decision"] = export["row_number"].map(
                lambda row: decisions.get(int(row), "Pending")
            )
            st.download_button(
                "Download decisions",
                data=export.to_csv(index=False).encode("utf-8"),
                file_name="fraud_review_decisions.csv",
                mime="text/csv",
            )
    else:
        st.info("Choose a CSV to start scoring. `sample_queue.csv` contains 500 synthetic test transactions.")

with dashboard_tab:
    st.subheader("Fraud overview")
    if "dashboard_data" not in st.session_state and SAMPLE_PATH.exists():
        try:
            with st.spinner("Scoring the sample dashboard data..."):
                st.session_state["dashboard_data"] = score_csv_path(SAMPLE_PATH)[
                    ["category", "risk_score"]
                ]
                st.session_state["dashboard_source"] = SAMPLE_PATH.name
        except Exception as error:
            st.error(f"Could not load sample dashboard data: {error}")
    if "dashboard_data" in st.session_state:
        summarize_dashboard(
            st.session_state["dashboard_data"],
            st.session_state.get("dashboard_source", "current queue"),
        )
    else:
        st.info("Upload a CSV in Review queue, or add sample_queue.csv to populate the dashboard.")