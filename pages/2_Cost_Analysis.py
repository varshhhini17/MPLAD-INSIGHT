"""Page 2: Objective 1 - Cost & Expenditure Analysis."""

import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Cost Analysis | MPLAD-Insight", page_icon="💰", layout="wide")

if "df" not in st.session_state:
    st.warning("Please load data from Dashboard first.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]

st.title("💰 Objective 1: Unusual Project Cost / Expenditure Detection")
st.markdown(
    "Detects cost and expenditure anomalies by evaluating project spend against peer baselines "
    "(district and sector). High spend is flagged only when statistical peer comparison data is sufficient."
)

peer_groups = sorted(df["cost_peer_group"].dropna().unique().tolist())
selected_group = st.selectbox("Select Peer Group Baseline:", ["All Peer Groups"] + peer_groups)

chart_df = df.copy()
if selected_group != "All Peer Groups":
    chart_df = chart_df[chart_df["cost_peer_group"] == selected_group]

# Distribution plot
fig = px.box(
    chart_df,
    x="cost_peer_group" if selected_group == "All Peer Groups" else "project_type",
    y="expenditure",
    points="all",
    color="is_cost_anomaly",
    color_discrete_map={True: "#DC2626", False: "#2563EB"},
    hover_data=["project_id", "work_name", "expenditure", "cost_flag_reason"],
    labels={"is_cost_anomaly": "Cost Flag", "expenditure": "Expenditure (Lakhs)"},
    title="Expenditure Distribution Across Peer Groups",
)
st.plotly_chart(fig, use_container_width=True)

# Outliers Table
st.subheader("Records Flagged for Cost Anomalies (O1)")
cost_anomalies = df[df["is_cost_anomaly"]].copy()

if not cost_anomalies.empty:
    st.dataframe(
        cost_anomalies[[
            "project_id",
            "work_name",
            "cost_peer_group",
            "expenditure",
            "cost_peer_median",
            "cost_peer_size",
            "cost_flag_type",
            "cost_flag_reason",
        ]],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.success("No expenditure anomalies detected.")
