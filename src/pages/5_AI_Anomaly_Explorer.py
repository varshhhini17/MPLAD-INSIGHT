"""
Page 5: Objective 4 - AI Anomaly Explorer (Isolation Forest) for MPLAD-Insight.

Unsupervised machine learning model that evaluates multi-dimensional combinations
of project features (log expenditure, duration, cost variance, sector encoding)
to identify unusual multi-attribute anomalies without supervision.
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
import plotly.express as px

from src.ui_theme import (
    inject_custom_theme,
    apply_dark_plotly_theme,
    render_top_navbar,
    render_active_dataset_banner,
    render_objective_readiness_warnings,
    render_child_sidebar_session,
    render_bottom_banner,
    render_kpi_card,
    safe_display,
    safe_html,
)

st.set_page_config(page_title="AI Anomaly Explorer | MPLAD-Insight", page_icon="🤖", layout="wide")
inject_custom_theme()

if not st.session_state.get("authenticated", False) or "df" not in st.session_state or "model_meta" not in st.session_state:
    render_top_navbar("AI Anomaly Explorer", "ML-powered anomaly detection using Isolation Forest")
    st.info("ℹ️ Please visit the main Dashboard to sign in and initialize your audit session.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
model_meta = st.session_state["model_meta"]
meta = st.session_state.get("meta", {})
qa = st.session_state.get("qa", {})
is_synthetic = meta.get("is_synthetic", False)

render_child_sidebar_session(meta)
render_top_navbar(
    "AI Anomaly Explorer",
    f"Unsupervised Isolation Forest multivariate scoring across {len(df)} project records",
    is_synthetic=is_synthetic,
)
render_active_dataset_banner(meta, len(df))
render_objective_readiness_warnings(qa, model_meta, df, target_objective="O4")

# --- Non-Fraud & Unsupervised Model Notice ---
st.markdown(
    """
    <div style="background: rgba(14, 23, 47, 0.7); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 12px 18px; margin-bottom: 18px; display: flex; align-items: center; gap: 12px;">
        <span style="font-size: 1.25rem;">⚖️</span>
        <span style="font-size: 0.83rem; color: #94A3B8; line-height: 1.45;">
            <strong style="color: #F8FAFC;">Unsupervised Anomaly Modeling Notice:</strong> The Isolation Forest algorithm identifies statistical outliers
            across multi-feature combinations. <em>An anomaly score or priority rank is an administrative screening metric, not a probability or proof of fraud.</em>
            Complex civil works with unique requirements naturally produce distinct multi-attribute profiles.
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Summary KPI Cards (Objective 4) ---
model_status = safe_display(model_meta.get("status"), "INACTIVE")
ai_flagged_count = int(df["is_ai_anomaly"].sum()) if "is_ai_anomaly" in df.columns else 0
contamination_val = model_meta.get("contamination", 0.10)
features_used_list = model_meta.get("features_used", [])
num_features = len(features_used_list)

c1, c2, c3, c4 = st.columns(4)
with c1:
    status_icon = "🟢" if model_status == "ACTIVE" else "🟡"
    st.markdown(
        render_kpi_card(
            title="Model Status",
            value=f"{status_icon} {model_status}",
            delta="Isolation Forest",
            icon="🤖",
            icon_bg="rgba(56, 189, 248, 0.15)",
            icon_color="#38BDF8",
        ),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        render_kpi_card(
            title="AI Flagged Anomalies",
            value=f"{ai_flagged_count:,}",
            delta="Multivariate Outliers",
            icon="🚨",
            icon_bg="rgba(239, 68, 68, 0.15)",
            icon_color="#EF4444",
        ),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        render_kpi_card(
            title="Contamination Setting",
            value=f"{contamination_val:.0%}",
            delta="Configured Outlier Share",
            icon="⚙️",
            icon_bg="rgba(245, 158, 11, 0.15)",
            icon_color="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        render_kpi_card(
            title="Features Evaluated",
            value=f"{num_features}",
            delta="Attribute Dimensions",
            icon="📊",
            icon_bg="rgba(168, 85, 247, 0.15)",
            icon_color="#A855F7",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

# --- Visual Insights: Score Distribution + Model Configuration & Features Used ---
col_score_chart, col_model_config = st.columns([1.3, 1], gap="medium")

with col_score_chart:
    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-panel-title">📈 Anomaly Score Distribution (0.0 to 1.0)</div>
            <div class="glass-panel-sub">Normalized Isolation Forest scores (higher scores represent greater deviation from peer distribution)</div>
            """,
            unsafe_allow_html=True,
        )

        if model_status == "ACTIVE" and "ai_anomaly_score" in df.columns:
            fig_score = px.histogram(
                df,
                x="ai_anomaly_score",
                nbins=min(25, max(5, len(df))),
                color="is_ai_anomaly" if "is_ai_anomaly" in df.columns else None,
                color_discrete_map={True: "#EF4444", False: "#38BDF8"},
                labels={"ai_anomaly_score": "Isolation Forest Score (0.0 - 1.0)", "is_ai_anomaly": "AI Flagged"},
            )
            apply_dark_plotly_theme(fig_score)
            fig_score.update_layout(height=280, showlegend=True, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_score, use_container_width=True)
        else:
            st.markdown(
                f"""
                <div style="background: rgba(14, 23, 47, 0.5); border: 1px dashed rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 45px 20px; text-align: center; color: #94A3B8;">
                    <div style="font-size: 2rem; margin-bottom: 6px;">🤖</div>
                    <div style="font-weight: 600; color: #CBD5E1;">AI Model Disabled or Inactive</div>
                    <div style="font-size: 0.82rem;">{safe_html(model_meta.get('message'), 'Insufficient record sample size to train Isolation Forest.')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with col_model_config:
    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-panel-title">⚙️ Model Specifications & Features</div>
            <div class="glass-panel-sub">Parameters and feature dimensions utilized by the ensemble</div>
            """,
            unsafe_allow_html=True,
        )

        if features_used_list:
            feat_tags = "".join([
                f'<div style="background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 6px; padding: 6px 12px; margin-bottom: 6px; font-size: 0.82rem; color: #F8FAFC; display: flex; justify-content: space-between;">'
                f'<span>• <strong>{f.replace("_", " ").title()}</strong></span>'
                f'<code style="color: #38BDF8; font-size: 0.75rem;">{f}</code>'
                f'</div>'
                for f in features_used_list
            ])
        else:
            feat_tags = '<div style="color: #94A3B8; font-size: 0.82rem;">No features were evaluated.</div>'

        st.markdown(
            f"""
            <div style="font-size: 0.83rem; color: #94A3B8; margin-bottom: 10px;">
                <div>Algorithm: <strong style="color: #F8FAFC;">scikit-learn IsolationForest</strong></div>
                <div>Estimators: <strong style="color: #F8FAFC;">{model_meta.get('n_estimators', 100)} trees</strong></div>
                <div>Contamination Threshold: <strong style="color: #F8FAFC;">{contamination_val:.0%} (Top {contamination_val:.0%} decision scores flagged)</strong></div>
                <div>Random State: <strong style="color: #F8FAFC;">{safe_html(model_meta.get('random_state'), '42')}</strong></div>
                <div>Total Samples Evaluated: <strong style="color: #F8FAFC;">{len(df)} records</strong></div>
            </div>
            <div style="font-size: 0.82rem; font-weight: 600; color: #38BDF8; margin-bottom: 6px;">Features Used in Detection Matrix:</div>
            {feat_tags}
            """,
            unsafe_allow_html=True,
        )

# --- Ranked Records Table ---
with st.container(border=True):
    st.markdown(
        """
        <div class="glass-panel-title">📋 Priority Ranked Projects by Anomaly Score (O4)</div>
        <div class="glass-panel-sub">Records ordered by normalized anomaly score (Rank #1 = highest deviation; screening score only, not fraud probability)</div>
        """,
        unsafe_allow_html=True,
    )

    if model_status == "ACTIVE" and "ai_anomaly_rank" in df.columns:
        ranked_df = df.sort_values(by="ai_anomaly_rank").copy()

        if "expenditure" in ranked_df.columns:
            ranked_df["Expenditure (₹ L)"] = ranked_df["expenditure"].apply(
                lambda x: f"₹{x:,.2f} L" if pd.notna(x) else "Not Available"
            )
        if "duration_days" in ranked_df.columns:
            ranked_df["Duration (Days)"] = ranked_df["duration_days"].apply(
                lambda x: f"{int(x)} days" if pd.notna(x) and x >= 0 else ("Negative (Error)" if pd.notna(x) and x < 0 else "Not Available")
            )
        if "ai_anomaly_score" in ranked_df.columns:
            ranked_df["Anomaly Score"] = ranked_df["ai_anomaly_score"].apply(
                lambda x: f"{x:.4f}" if pd.notna(x) else "Not Available"
            )
        if "is_ai_anomaly" in ranked_df.columns:
            ranked_df["AI Status"] = ranked_df["is_ai_anomaly"].map({True: "🚨 Flagged Anomaly", False: "Unflagged by Model"})
        for col_txt in ("project_id", "work_name", "district", "project_type", "ai_flag_reason"):
            if col_txt in ranked_df.columns:
                ranked_df[col_txt] = ranked_df[col_txt].apply(safe_display)

        ranked_cols = [
            "ai_anomaly_rank",
            "Anomaly Score",
            "AI Status",
            "project_id",
            "work_name",
            "district",
            "project_type",
            "Expenditure (₹ L)",
            "Duration (Days)",
            "ai_flag_reason",
        ]
        avail_ranked_cols = [c for c in ranked_cols if c in ranked_df.columns]

        st.dataframe(
            ranked_df[avail_ranked_cols],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.markdown(
            f"""
            <div style="background: rgba(14, 23, 47, 0.5); border: 1px dashed rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 35px 20px; text-align: center; color: #94A3B8;">
                <div style="font-size: 2rem; margin-bottom: 6px;">ℹ️</div>
                <div style="font-weight: 600; color: #CBD5E1;">No Ranked Records Available</div>
                <div style="font-size: 0.82rem;">{safe_html(model_meta.get('message'), 'Model is inactive.')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

render_bottom_banner(is_synthetic=is_synthetic)
