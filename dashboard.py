import io
import os

import httpx
import pandas as pd
import streamlit as st

from churn_analytics.config import SAMPLE_DATA_PATH

st.set_page_config(page_title="Churn Analytics", page_icon="📊", layout="wide")
st.title("Predictive Customer Churn Analytics")
st.caption("Identify e-commerce customers at risk and plan targeted retention outreach.")

api_url = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


@st.cache_data(show_spinner=False)
def score_file(contents: bytes, filename: str) -> dict:
    response = httpx.post(
        f"{api_url}/predict",
        files={"file": (filename, contents, "text/csv")},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def read_predictions(result: dict) -> pd.DataFrame:
    rows = []
    for item in result["predictions"]:
        rows.append(
            {
                "Customer ID": item["customer_id"],
                "Churn Probability": item["churn_probability"],
                "Risk Tier": item["risk_tier"],
                "Recommended Action": item["recommended_action"],
                "Monetary": item["features"]["monetary"],
                "Recency Days": item["features"]["recency_days"],
                "Explanations": item["explanations"],
            }
        )
    return pd.DataFrame(rows)


try:
    health = httpx.get(f"{api_url}/health", timeout=3).json()
    st.sidebar.success("API connected")
    if not health["model_loaded"]:
        st.sidebar.warning("Model is not trained yet.")
except (httpx.HTTPError, KeyError):
    st.sidebar.error(f"API unavailable at {api_url}")

st.sidebar.header("Upload")
uploaded = st.sidebar.file_uploader("Transaction CSV", type=["csv"])
use_sample = st.sidebar.button("Use bundled sample data", disabled=not SAMPLE_DATA_PATH.exists())
sample_label = uploaded.name if uploaded else "sample_transactions.csv"
contents = uploaded.getvalue() if uploaded else SAMPLE_DATA_PATH.read_bytes() if use_sample else None

if contents:
    try:
        with st.spinner("Computing customer risk scores..."):
            result = score_file(contents, sample_label)
        predictions = read_predictions(result)

        st.subheader("Portfolio overview")
        metrics = st.columns(4)
        metrics[0].metric("Customers", result["customer_count"])
        metrics[1].metric("High risk", int((predictions["Risk Tier"] == "High").sum()))
        metrics[2].metric("Average risk", f"{predictions['Churn Probability'].mean():.1%}")
        metrics[3].metric("Observation date", result["observation_date"])

        st.divider()
        st.subheader("Retention targets")
        tiers = st.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High", "Medium"])
        minimum_spend = st.number_input("Minimum historical spend", min_value=0.0, value=0.0)
        filtered = predictions[
            predictions["Risk Tier"].isin(tiers) & (predictions["Monetary"] >= minimum_spend)
        ].sort_values("Churn Probability", ascending=False)

        display = filtered.drop(columns=["Explanations"])
        st.dataframe(
            display.style.format(
                {"Churn Probability": "{:.1%}", "Monetary": "${:,.2f}", "Recency Days": "{:.0f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Export retention list",
            display.to_csv(index=False).encode("utf-8"),
            file_name="retention_targets.csv",
            mime="text/csv",
        )

        if not filtered.empty:
            st.divider()
            st.subheader("Customer risk explanation")
            customer = st.selectbox("Select a customer", filtered["Customer ID"].tolist())
            selected = filtered.loc[filtered["Customer ID"] == customer].iloc[0]
            st.write(f"**{customer}** has a **{selected['Churn Probability']:.1%}** churn probability.")
            explanation_frame = pd.DataFrame(selected["Explanations"])
            if not explanation_frame.empty:
                st.bar_chart(explanation_frame, x="feature", y="contribution", color="direction")
            st.write(f"**Next step:** {selected['Recommended Action']}")
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json().get("detail", exc.response.text)
        st.error(f"Prediction failed: {detail}")
    except httpx.HTTPError as exc:
        st.error(f"Could not reach the API: {exc}")
else:
    st.info("Upload a transaction CSV or load the bundled sample to begin.")
    st.write(
        "Required columns: `CustomerID`, `InvoiceDate`, `Quantity`, and `UnitPrice`. "
        "Optional columns include `InvoiceNo`, `StockCode`, `Description`, and `Country`."
    )
    if SAMPLE_DATA_PATH.exists():
        preview = pd.read_csv(SAMPLE_DATA_PATH, nrows=8)
        st.dataframe(preview, hide_index=True, use_container_width=True)

