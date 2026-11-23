"""Page 5: Objective 4 - AI Anomaly Explorer (Isolation Forest)."""

import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="AI Anomaly Explorer | MPLAD-Insight", page_icon="🤖", layout="wide")

if "df" not in st.session_state or "model_meta" not in st.session_state:
    st.warning("Please load data from Dashboard first.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
model_meta = st.session_state["model_meta"]

st.title("🤖 Objective 4: AI-Based Anomaly Detection (Isolation Forest)")
st.markdown(
    "Applies an unsupervised **Isolation Forest** ensemble algorithm across multi-dimensional features "
    "(log expenditure, execution duration, and sector distributions) to surface multi-attribute outliers."
)

st.info(
    "ℹ️ **Evaluation Note:** Unsupervised anomaly scores prioritize records that deviate from typical multivariate "
    "profiles. High anomaly scores represent unusual combinations requiring administrative review, not evidence of wrongdoing."
)

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("Model Status", model_meta.get("status", "N/A"))
with m2:
    st.metric("Total AI Anomalies", int(df["is_ai_anomaly"].sum()))
with m3:
    st.metric("Contamination Rate", f"{model_meta.get('contamination', 0.10):.0%}")
with m4:
    st.metric("Features Utilized", len(model_meta.get("features_used", [])))

if model_meta.get("status") == "ACTIVE":
    # Score distribution
    fig = px.histogram(
        df,
        x="ai_anomaly_score",
        nbins=20,
        color="is_ai_anomaly",
        color_discrete_map={True: "#DC2626", False: "#2563EB"},
        labels={"ai_anomaly_score": "Isolation Forest Anomaly Score (0.0 to 1.0)"},
        title="Distribution of Multi-Feature Anomaly Scores",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Ranked Records by AI Anomaly Priority")
    ranked_df = df.sort_values(by="ai_anomaly_rank").copy()

    st.dataframe(
        ranked_df[[
            "ai_anomaly_rank",
            "ai_anomaly_score",
            "project_id",
            "work_name",
            "district",
            "expenditure",
            "duration_days",
            "is_ai_anomaly",
            "ai_flag_reason",
        ]],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.warning(f"Model Inactive: {model_meta.get('message')}")
