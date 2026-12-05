"""
Page 2: Objective 1 - Cost & Expenditure Analysis for MPLAD-Insight.

Detects abnormal project expenditures compared against peer baselines
(district & sector clusters) using robust IQR statistical thresholds with false alarm suppression.
"""

from __future__ import annotations
import sys
from pathlib import Path

# Ensure project root is in sys.path
_CUR = Path(__file__).resolve()
_ROOT_DIR = next((p for p in [_CUR] + list(_CUR.parents) if (p / "src").is_dir() and (p / "src" / "app.py").exists()), _CUR.parent.parent)
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from src.ui_theme import (
    inject_custom_theme,
    apply_dark_plotly_theme,
    render_top_navbar,
    render_active_dataset_banner,
    render_objective_readiness_warnings,
    render_child_sidebar_session,
    render_bottom_banner,
    safe_display,
    safe_html,
)

st.set_page_config(page_title="Cost Analysis | MPLAD-Insight", page_icon="📊", layout="wide")
inject_custom_theme()

if not st.session_state.get("authenticated", False) or "df" not in st.session_state:
    render_top_navbar("Cost Analysis", "Detect abnormal project costs")
    st.info("ℹ️ Please visit the main Dashboard to sign in and initialize your audit session.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
meta = st.session_state.get("meta", {})
qa = st.session_state.get("qa", {})
model_meta = st.session_state.get("model_meta", {})
is_synthetic = meta.get("is_synthetic", False)

render_child_sidebar_session(meta)
render_top_navbar(
    "Cost Analysis",
    "Detect abnormal project costs across category and district peer baselines",
    is_synthetic=is_synthetic,
)
render_active_dataset_banner(meta, len(df))
render_objective_readiness_warnings(qa, model_meta, df, target_objective="O1")


def format_inr_cost(val: float | None) -> str:
    """Formats expenditure in Lakhs (L) or Crores (Cr) matching reference design."""
    if val is None or pd.isna(val):
        return "Not Available"
    try:
        num = float(val)
    except (ValueError, TypeError):
        return "Not Available"

    if num >= 100.0:
        cr = num / 100.0
        return f"₹{cr:.2f} Cr"
    elif num <= -100.0:
        cr = abs(num) / 100.0
        return f"-₹{cr:.2f} Cr"
    else:
        return f"₹{num:.1f} L"


def format_cost_reason(row: pd.Series) -> str:
    """Derives a concise, informative reason badge label matching the reference mockup."""
    exp = row.get("expenditure")
    median_val = row.get("cost_peer_median")
    flag_type = row.get("cost_flag_type", "")

    if pd.isna(exp):
        return "Missing Spend"
    if exp <= 0:
        return "Zero/Negative"

    if pd.notna(median_val) and median_val > 0:
        mult = exp / median_val
        if mult >= 1.5:
            return f"{mult:.1f}x higher"
        elif mult <= 0.2:
            return "Low Spend"

    if flag_type == "HIGH_OUTLIER":
        return "Outlier"
    elif flag_type == "LOW_OUTLIER":
        return "Low Spend"
    return "High Deviation"


# Optional Peer Group Filter (Compact baseline selector)
peer_groups = sorted(df["cost_peer_group"].dropna().unique().tolist()) if "cost_peer_group" in df.columns else []

chart_df = df.copy()

# --- Two-Panel Row: Cost Distribution + Top Cost Anomalies ---
col_chart, col_top = st.columns([1.3, 1], gap="medium")

with col_chart:
    with st.container(border=True):
        st.markdown(
            '<div style="font-size: 1.15rem; font-weight: 700; color: #FFFFFF; margin-bottom: 4px;">Cost Distribution</div>',
            unsafe_allow_html=True,
        )

        valid_exp = chart_df["expenditure"].dropna() if "expenditure" in chart_df.columns else pd.Series(dtype=float)
        valid_exp_pos = valid_exp[valid_exp > 0]

        if not valid_exp_pos.empty:
            q75 = float(np.percentile(valid_exp_pos, 75))
            q25 = float(np.percentile(valid_exp_pos, 25))
            iqr = q75 - q25
            threshold_val = float(q75 + 1.5 * iqr)

            # Histogram with uniform blue bars matching mockup
            fig_hist = go.Figure()

            fig_hist.add_trace(
                go.Histogram(
                    x=valid_exp_pos,
                    nbinsx=min(18, max(6, len(valid_exp_pos) // 2)),
                    marker=dict(
                        color="#2563EB",
                        line=dict(color="rgba(56, 189, 248, 0.45)", width=1),
                    ),
                    name="Projects",
                    showlegend=False,
                    hovertemplate="Cost: ₹%{x:.1f}L<br>Projects: %{y}<extra></extra>",
                )
            )

            # Red dashed threshold line
            fig_hist.add_vline(
                x=threshold_val,
                line_dash="dash",
                line_color="#EF4444",
                line_width=2,
            )

            # Legend entry for Threshold
            fig_hist.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="lines",
                    line=dict(color="#EF4444", dash="dash", width=2),
                    name="Threshold",
                    showlegend=True,
                )
            )

            fig_hist.update_layout(
                height=280,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=40, r=20, t=15, b=40),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=1.18,
                    xanchor="right",
                    x=1.0,
                    font=dict(color="#EF4444", size=12),
                ),
                xaxis=dict(
                    title="Cost (₹ Lakhs)",
                    title_font=dict(color="#94A3B8", size=12),
                    tickfont=dict(color="#94A3B8", size=11),
                    showgrid=False,
                    zeroline=False,
                ),
                yaxis=dict(
                    title="",
                    tickfont=dict(color="#94A3B8", size=11),
                    showgrid=True,
                    gridcolor="rgba(255, 255, 255, 0.07)",
                    zeroline=False,
                ),
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            no_exp_html = (
                '<div style="background: rgba(14, 23, 47, 0.5); border: 1px dashed rgba(56, 189, 248, 0.2); '
                'border-radius: 8px; padding: 60px 20px; text-align: center; color: #94A3B8;">'
                '<div style="font-size: 2rem; margin-bottom: 8px;">📊</div>'
                '<div style="font-weight: 600; color: #CBD5E1;">No Expenditure Values to Display</div>'
                '<div style="font-size: 0.82rem;">The dataset does not contain positive numerical expenditure values.</div>'
                '</div>'
            )
            st.markdown(no_exp_html, unsafe_allow_html=True)

with col_top:
    with st.container(border=True):
        st.markdown(
            '<div style="font-size: 1.15rem; font-weight: 700; color: #FFFFFF; margin-bottom: 12px;">Top Cost Anomalies</div>',
            unsafe_allow_html=True,
        )

        cost_anomalies = chart_df[chart_df["is_cost_anomaly"]].copy() if "is_cost_anomaly" in chart_df.columns else pd.DataFrame()

        if not cost_anomalies.empty:
            # Sort by expenditure descending
            if "expenditure" in cost_anomalies.columns:
                cost_anomalies = cost_anomalies.sort_values(by="expenditure", ascending=False)
            top_subset = cost_anomalies.head(6)

            table_rows_html = []
            for _, r in top_subset.iterrows():
                pid = safe_html(r.get("project_id"))
                cost_str = safe_html(format_inr_cost(r.get("expenditure")))
                reason_str = safe_html(format_cost_reason(r))

                row_html = (
                    '<tr style="border-bottom: 1px solid rgba(56, 189, 248, 0.1);">'
                    f'<td style="padding: 11px 8px; font-weight: 600; color: #FFFFFF; font-size: 0.9rem;">{pid}</td>'
                    f'<td style="padding: 11px 8px; color: #F1F5F9; font-size: 0.9rem;">{cost_str}</td>'
                    '<td style="padding: 11px 8px;">'
                    f'<span style="background: rgba(239, 68, 68, 0.16); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 6px; padding: 3px 10px; font-size: 0.78rem; font-weight: 600; white-space: nowrap;">{reason_str}</span>'
                    '</td>'
                    '</tr>'
                )
                table_rows_html.append(row_html)

            full_table_html = (
                '<table style="width: 100%; border-collapse: collapse; text-align: left; margin-top: 4px;">'
                '<thead>'
                '<tr style="border-bottom: 1px solid rgba(56, 189, 248, 0.2); color: #94A3B8; font-size: 0.85rem;">'
                '<th style="padding: 8px 8px; font-weight: 500;">Project ID</th>'
                '<th style="padding: 8px 8px; font-weight: 500;">Cost (₹)</th>'
                '<th style="padding: 8px 8px; font-weight: 500;">Reason</th>'
                '</tr>'
                '</thead>'
                f'<tbody>{"".join(table_rows_html)}</tbody>'
                '</table>'
            )
            st.markdown(full_table_html, unsafe_allow_html=True)
        else:
            # Clean empty state when no cost anomalies exist
            empty_html = (
                '<div style="display: flex; flex-direction: column; align-items: center; justify-content: center; height: 260px; text-align: center; color: #94A3B8;">'
                '<div style="font-size: 2.2rem; margin-bottom: 8px;">✅</div>'
                '<div style="font-weight: 600; color: #F1F5F9; font-size: 1rem; margin-bottom: 4px;">No Cost Anomalies Detected</div>'
                '<div style="font-size: 0.82rem; max-width: 320px; line-height: 1.45;">All analyzed projects fall within standard peer group baseline expenditures.</div>'
                '</div>'
            )
            st.markdown(empty_html, unsafe_allow_html=True)

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# --- Peer Group Baseline Explorer (Detailed Audit Section) ---
with st.expander("🔍 Peer Group Baseline Deep-Dive & Detailed Audit Table", expanded=False):
    st.markdown(
        """
        <div style="font-size: 0.85rem; color: #94A3B8; margin-bottom: 12px; line-height: 1.45;">
            Projects are benchmarked against statistical peer baselines (District & Project Type).
            To suppress false alarms, statistical IQR boundaries require a minimum cluster sample size (n &ge; 4).
        </div>
        """,
        unsafe_allow_html=True,
    )

    if peer_groups:
        selected_peer = st.selectbox(
            "Filter Detailed Audit by Peer Group:",
            ["All Peer Groups"] + peer_groups,
            key="deep_dive_peer_group",
        )
    else:
        selected_peer = "All Peer Groups"

    filtered_deep = df.copy()
    if selected_peer != "All Peer Groups" and "cost_peer_group" in filtered_deep.columns:
        filtered_deep = filtered_deep[filtered_deep["cost_peer_group"] == selected_peer]

    # Peer group box plot
    if "expenditure" in filtered_deep.columns and filtered_deep["expenditure"].notna().sum() > 0:
        x_dim = "project_type" if selected_peer == "All Peer Groups" and "project_type" in filtered_deep.columns else "cost_peer_group"
        fig_box = px.box(
            filtered_deep,
            x=x_dim,
            y="expenditure",
            points="all",
            color="is_cost_anomaly" if "is_cost_anomaly" in filtered_deep.columns else None,
            color_discrete_map={True: "#EF4444", False: "#2563EB"},
            hover_data=["project_id", "work_name", "expenditure", "cost_flag_reason"],
            labels={"is_cost_anomaly": "Cost Flag", "expenditure": "Expenditure (₹ Lakhs)", x_dim: "Category"},
        )
        apply_dark_plotly_theme(fig_box)
        fig_box.update_layout(height=300, showlegend=True, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_box, use_container_width=True)

    # Detailed table of flagged anomalies
    detailed_flags = filtered_deep[filtered_deep["is_cost_anomaly"]].copy() if "is_cost_anomaly" in filtered_deep.columns else pd.DataFrame()
    if not detailed_flags.empty:
        if "expenditure" in detailed_flags.columns:
            detailed_flags["Expenditure (₹ L)"] = detailed_flags["expenditure"].apply(
                lambda x: f"₹{x:,.2f} L" if pd.notna(x) else "Not Available"
            )
        if "cost_peer_median" in detailed_flags.columns:
            detailed_flags["Peer Median (₹ L)"] = detailed_flags["cost_peer_median"].apply(
                lambda x: f"₹{x:,.2f} L" if pd.notna(x) else "Not Available"
            )
        for col_txt in ("project_id", "work_name", "cost_peer_group", "cost_flag_type", "cost_flag_reason"):
            if col_txt in detailed_flags.columns:
                detailed_flags[col_txt] = detailed_flags[col_txt].apply(safe_display)

        table_cols = [
            "project_id",
            "work_name",
            "cost_peer_group",
            "Expenditure (₹ L)",
            "Peer Median (₹ L)",
            "cost_peer_size",
            "cost_flag_type",
            "cost_flag_reason",
        ]
        avail_cost_cols = [c for c in table_cols if c in detailed_flags.columns]
        st.dataframe(
            detailed_flags[avail_cost_cols],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No cost anomalies in current selection.")

render_bottom_banner(is_synthetic=is_synthetic)
