"""
MPLAD-Insight: AI Anomaly Detection in MPLADS Project Records
Main Streamlit Application Dashboard - Portfolio Overview.
"""

from __future__ import annotations
import base64
import io
import sys
from pathlib import Path

# Ensure project root is in sys.path so 'src' can always be imported
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.data_loader import load_csv_data, validate_objective_columns, DataIngestionError, MAX_UPLOAD_BYTES
from src.auth import authenticate_user, is_auth_configured
from src.data_cleaning import clean_and_validate_data
from src.features import compute_derived_features
from src.cost_checks import detect_cost_anomalies
from src.duplicate_checks import detect_duplicate_projects
from src.timeline_checks import detect_timeline_anomalies
from src.anomaly_model import run_isolation_forest_detection
from src.flag_aggregator import aggregate_flags, get_detection_summary_metrics
from src.ui_theme import (
    inject_custom_theme,
    apply_dark_plotly_theme,
    render_kpi_card,
    render_top_navbar,
    render_active_dataset_banner,
    render_objective_readiness_warnings,
    render_bottom_banner,
    safe_display,
    safe_html,
    clear_audit_session_state,
    get_asset_b64,
    inject_login_page_css,
)

# Set Page Config
st.set_page_config(
    page_title="MPLAD-Insight | Portfolio Overview",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom dark navy theme
inject_custom_theme()

_NEUTRAL_SHIELD_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 76 76" width="76" height="76" fill="none">
  <defs>
    <linearGradient id="mpladShieldGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#1D4ED8"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
  </defs>
  <path d="M38 6 L66 17 V37 C66 53 53.5 64.5 38 70 C22.5 64.5 10 53 10 37 V17 Z"
        fill="url(#mpladShieldGrad)" fill-opacity="0.22" stroke="#38BDF8" stroke-width="2.5"/>
  <path d="M38 12 L60 20.8 V36.8 C60 49.6 50 58.8 38 63.4 C26 58.8 16 49.6 16 36.8 V20.8 Z"
        fill="#0E172F" fill-opacity="0.88" stroke="#FFFFFF" stroke-opacity="0.75" stroke-width="1.4"/>
  <rect x="24" y="38" width="6" height="12" rx="1.5" fill="#38BDF8"/>
  <rect x="35" y="30" width="6" height="20" rx="1.5" fill="#FFFFFF"/>
  <rect x="46" y="24" width="6" height="26" rx="1.5" fill="#38BDF8"/>
  <path d="M24 32 L36 25 L49 19" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>
  <circle cx="49" cy="19" r="2.2" fill="#FFFFFF"/>
</svg>"""


# Authentication state (enforced via Streamlit Secrets)
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False


def _build_csv_template_bytes() -> bytes:
    """Builds a minimal CSV upload template aligned with canonical MPLADS fields."""
    template_csv = (
        "project_id,work_name,project_type,district,locality,sanctioned_amount,expenditure,start_date,completion_date,status\n"
        "SAMPLE-001,Sample Community Hall Work,Community Halls,Sample District,Ward 1,25.00,24.50,2024-01-10,2024-06-15,Completed\n"
    )
    return template_csv.encode("utf-8")


class _NamedBytesIO(io.BytesIO):
    """BytesIO stream carrying a filename attribute for CSV loader provenance."""

    def __init__(self, data: bytes, name: str) -> None:
        super().__init__(data)
        self.name = name


@st.cache_data(show_spinner=False)
def process_pipeline(
    source_path_or_bytes: str | bytes,
    source_filename: str = "dataset.csv",
    is_synthetic_override: bool = False,
    contamination: float = 0.10,
):
    if isinstance(source_path_or_bytes, bytes):
        source_input: str | io.BytesIO = _NamedBytesIO(source_path_or_bytes, source_filename)
        default_source = "Uploaded CSV"
    else:
        source_input = source_path_or_bytes
        default_source = "SYNTHETIC_DEMO_BENCHMARK"

    raw_df, mapped_df, meta = load_csv_data(
        source_input,
        default_source_name=default_source,
        is_synthetic=is_synthetic_override,
    )
    readiness = {
        obj: validate_objective_columns(mapped_df, obj)
        for obj in ("O1_COST", "O2_DUPLICATE", "O3_TIMELINE", "O4_AI")
    }
    cleaned_df, qa = clean_and_validate_data(mapped_df)
    feat_df = compute_derived_features(cleaned_df)
    o1_df = detect_cost_anomalies(feat_df)
    o2_df, candidate_pairs = detect_duplicate_projects(o1_df)
    o3_df = detect_timeline_anomalies(o2_df)
    o4_df, model_meta = run_isolation_forest_detection(o3_df, contamination=contamination)
    final_df = aggregate_flags(o4_df)
    metrics = get_detection_summary_metrics(final_df)
    return raw_df, final_df, qa, metrics, model_meta, meta, candidate_pairs, readiness


# ==========================================
# LOGIN SCREEN (Streamlit Secrets Auth)
# ==========================================
if not st.session_state.get("authenticated", False):
    # Load background backdrop and neutral shield-and-analytics icon
    p_b64 = get_asset_b64("src/assets/parliament.jpg")
    shield_b64 = base64.b64encode(_NEUTRAL_SHIELD_SVG.encode("utf-8")).decode("ascii")
    inject_login_page_css(p_b64)

    # Screen indicator matching reference mockup
    st.markdown(
        '<div style="font-size: 1.25rem; font-weight: 700; color: #FFFFFF; margin-bottom: 22px;">Secure Sign In</div>',
        unsafe_allow_html=True,
    )

    col_hero, col_login = st.columns([1.18, 1], gap="small")

    with col_hero:
        emblem_tag = (
            f'<img src="data:image/svg+xml;base64,{shield_b64}" '
            'style="width: 76px; height: auto; filter: drop-shadow(0 0 12px rgba(56, 189, 248, 0.55));" '
            'alt="MPLAD-Insight Analytics Shield" />'
        )

        bg_style = (
            f"background: linear-gradient(180deg, rgba(6, 11, 28, 0.65) 0%, rgba(9, 16, 38, 0.6) 40%, rgba(5, 9, 22, 0.94) 100%), url('data:image/jpeg;base64,{p_b64}') center 60% / cover no-repeat;"
            if p_b64
            else "background: radial-gradient(circle at 50% 35%, #152754 0%, #0B132B 85%);"
        )

        hero_html = f"""<div class="login-hero-container" style="{bg_style} border-radius: 16px 0 0 16px; padding: 42px 32px; height: 100%; min-height: 480px; display: flex; flex-direction: column; justify-content: space-between; border-right: 1px solid rgba(56, 189, 248, 0.2);">
<div style="text-align: center; margin-top: 5px;">
{emblem_tag}
</div>
<div style="text-align: center; margin-top: auto; margin-bottom: auto; padding: 20px 0;">
<h1 style="font-size: 2.35rem; font-weight: 800; color: #FFFFFF; margin: 0 0 8px 0; letter-spacing: -0.5px; text-shadow: 0 2px 12px rgba(0,0,0,0.9);">MPLAD<span style="color: #38BDF8;">-Insight</span></h1>
<p style="font-size: 0.98rem; color: #E2E8F0; margin: 0; line-height: 1.45; text-shadow: 0 2px 8px rgba(0,0,0,0.9); font-weight: 500;">AI-Powered Anomaly Detection<br>for MPLADS Projects</p>
</div>
<div style="font-size: 0.8rem; color: #94A3B8; text-align: center; letter-spacing: 0.5px; text-shadow: 0 1px 4px rgba(0,0,0,0.9); margin-top: auto;">
Transparency &bull; Accountability &bull; Better Governance
</div>
</div>"""
        st.markdown(hero_html, unsafe_allow_html=True)

    with col_login:
        st.markdown(
            """<div style="text-align: center; margin-top: 15px; margin-bottom: 24px;">
<h2 style="font-size: 1.85rem; font-weight: 700; color: #FFFFFF; margin: 0 0 6px 0;">Welcome to MPLAD-Insight</h2>
<div style="color: #94A3B8; font-size: 0.92rem;">Sign in to access the analytics dashboard</div>
</div>""",
            unsafe_allow_html=True,
        )

        auth_ready = is_auth_configured()
        if not auth_ready:
            st.warning(
                "🔒 Authentication is not configured. Add hashed credentials under `[auth.users]` in Streamlit Secrets before signing in."
            )

        login_username = st.text_input(
            "Username",
            value="",
            max_chars=50,
            placeholder="👤   Username",
            label_visibility="collapsed",
            key="demo_login_user",
        )
        login_password = st.text_input(
            "Password",
            value="",
            max_chars=128,
            type="password",
            placeholder="🔒   Password",
            label_visibility="collapsed",
            key="demo_login_pwd",
        )

        st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)
        if st.button("Sign In", use_container_width=True, type="primary", key="btn_login"):
            ok, result = authenticate_user(login_username, login_password)
            if ok:
                clear_audit_session_state(preserve_auth=False)
                st.session_state["authenticated"] = True
                st.session_state["username"] = result
                st.rerun()
            else:
                st.error(f"⚠️ {result}")

        st.markdown(
            '<div style="text-align: center; color: #94A3B8; font-size: 0.84rem; margin-top: 12px;">New user? Contact the administrator for access.</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            """<div class="demo-login-notice" style="margin-top: 14px;">
<strong style="color: #38BDF8;">🎓 Academic Project Disclaimer</strong><br>
MPLAD-Insight is a third-year CSE academic mini project and is not an official government portal.
Detected anomalies indicate statistical or heuristic patterns for review and do not prove fraud or corruption.
</div>""",
            unsafe_allow_html=True,
        )

    st.stop()


# ==========================================
# MAIN DASHBOARD (When Authenticated)
# ==========================================

# --- Sidebar Controls ---
if "data_source_mode" not in st.session_state:
    st.session_state["data_source_mode"] = "Synthetic Demo Benchmark"
if "uploaded_is_synthetic" not in st.session_state:
    st.session_state["uploaded_is_synthetic"] = False
if "contamination_rate" not in st.session_state:
    st.session_state["contamination_rate"] = 0.10

with st.sidebar:
    current_user = safe_html(st.session_state.get("username"), "Auditor")
    st.markdown(
        f"""
        <div style="background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 6px; padding: 6px 10px; margin-top: 8px; margin-bottom: 14px; font-size: 0.82rem; color: #38BDF8; display: flex; align-items: center; justify-content: space-between;">
            <span>👤 Signed in as: <strong>{current_user}</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    mode_options = ["Synthetic Demo Benchmark", "Upload Custom CSV"]
    default_mode_idx = mode_options.index(st.session_state["data_source_mode"]) if st.session_state["data_source_mode"] in mode_options else 0
    data_source_mode = st.radio(
        "Select Data Source:",
        mode_options,
        index=default_mode_idx,
    )
    st.session_state["data_source_mode"] = data_source_mode

    uploaded_file = None
    is_synthetic = True
    if data_source_mode == "Upload Custom CSV":
        st.download_button(
            label="📥 Download CSV Template",
            data=_build_csv_template_bytes(),
            file_name="mplad_insight_template.csv",
            mime="text/csv",
            use_container_width=True,
            key="sidebar_download_template",
        )
        uploaded_file = st.file_uploader("Upload MPLADS CSV File", type=["csv"], key="sidebar_csv_uploader")
        if uploaded_file is not None:
            safe_upload_name = Path(str(uploaded_file.name).replace("\\", "/")).name or "upload.csv"
            declared_size = getattr(uploaded_file, "size", None)
            if not safe_upload_name.lower().endswith(".csv"):
                st.error("⚠️ Only .csv files are permitted.")
            elif declared_size == 0:
                st.error("⚠️ Uploaded CSV file is empty (0 bytes).")
            elif isinstance(declared_size, int) and declared_size > MAX_UPLOAD_BYTES:
                st.error("⚠️ Uploaded CSV exceeds the 25 MB safety limit.")
            else:
                raw_bytes = uploaded_file.getvalue()
                if len(raw_bytes) == 0:
                    st.error("⚠️ Uploaded CSV file is empty (0 bytes).")
                elif len(raw_bytes) > MAX_UPLOAD_BYTES:
                    st.error("⚠️ Uploaded CSV exceeds the 25 MB safety limit.")
                else:
                    st.session_state["uploaded_csv_bytes"] = raw_bytes
                    st.session_state["uploaded_csv_name"] = safe_upload_name
        is_synthetic = st.checkbox(
            "Mark as Synthetic / Simulation Data",
            value=bool(st.session_state.get("uploaded_is_synthetic", False)),
            key="sidebar_mark_synth",
        )
        st.session_state["uploaded_is_synthetic"] = is_synthetic
        if st.session_state.get("uploaded_csv_name"):
            st.caption(f"Cached upload: **{safe_display(st.session_state['uploaded_csv_name'])}**")
    else:
        demo_path = _ROOT_DIR / "data" / "synthetic_demo.csv"
        if not demo_path.exists():
            st.error(f"Demo dataset not found at {demo_path}")

    st.markdown("---")
    st.markdown("<div style='font-size: 0.82rem; font-weight: 600; color: #94A3B8; margin-bottom: 8px;'>AI MODEL CONTROLS</div>", unsafe_allow_html=True)
    contamination_rate = st.slider(
        "Isolation Forest Contamination:",
        min_value=0.01,
        max_value=0.30,
        value=float(st.session_state.get("contamination_rate", 0.10)),
        step=0.01,
        help="Expected proportion of multivariate outliers in the dataset.",
    )
    st.session_state["contamination_rate"] = contamination_rate

    st.markdown("---")
    if st.button("🔒 Sign Out", use_container_width=True, key="btn_signout"):
        clear_audit_session_state(preserve_auth=False)
        st.rerun()


# --- Ingestion & Pipeline Run ---
if data_source_mode == "Upload Custom CSV" and not st.session_state.get("uploaded_csv_bytes"):
    render_top_navbar("Portfolio Overview", "Anomaly screening overview across MPLADS project records", is_synthetic=False)
    st.info("👋 Please upload a CSV file in the sidebar or switch to 'Synthetic Demo Benchmark'.")
    st.stop()

try:
    with st.spinner("Processing records through detection engine..."):
        if data_source_mode == "Upload Custom CSV":
            source_arg: str | bytes = st.session_state["uploaded_csv_bytes"]
            source_filename = st.session_state.get("uploaded_csv_name", "uploaded.csv")
        else:
            source_arg = str(_ROOT_DIR / "data" / "synthetic_demo.csv")
            source_filename = "synthetic_demo.csv"

        raw_df, df, qa, metrics, model_meta, meta, candidate_pairs, readiness = process_pipeline(
            source_arg,
            source_filename=source_filename,
            is_synthetic_override=is_synthetic,
            contamination=contamination_rate,
        )
except DataIngestionError as err:
    render_top_navbar("Portfolio Overview", "Anomaly screening overview across MPLADS project records", is_synthetic=False)
    st.error(f"⚠️ Data Ingestion Failed: {str(err)}")
    st.info("Please verify that your CSV is not empty, possesses valid headers, and conforms to expected CSV structure.")
    st.stop()
except Exception as exc:
    render_top_navbar("Portfolio Overview", "Anomaly screening overview across MPLADS project records", is_synthetic=False)
    st.error(f"⚠️ Unexpected error while reading file: {str(exc)}")
    st.stop()

# Reset stale per-record inspection state when dataset changes
dataset_signature = (
    data_source_mode,
    source_filename,
    len(st.session_state.get("uploaded_csv_bytes", b"")) if data_source_mode == "Upload Custom CSV" else 0,
)
if st.session_state.get("active_dataset_signature") != dataset_signature:
    for stale_key in ("selected_record_idx", "selected_record_id", "inspector_record_select", "records_current_page"):
        st.session_state.pop(stale_key, None)
    st.session_state["active_dataset_signature"] = dataset_signature

# Store in session state for child pages
st.session_state["df"] = df
st.session_state["raw_df"] = raw_df
st.session_state["qa"] = qa
st.session_state["metrics"] = metrics
st.session_state["model_meta"] = model_meta
st.session_state["meta"] = meta
st.session_state["candidate_pairs"] = candidate_pairs
st.session_state["readiness"] = readiness

is_synthetic_active = meta.get("is_synthetic", False)

# --- Top Header, Dataset Banner & Validation Feedback ---
render_top_navbar(
    "Portfolio Overview",
    "Anomaly screening overview across MPLADS project records",
    is_synthetic=is_synthetic_active,
)
render_active_dataset_banner(meta, len(df))

if data_source_mode == "Upload Custom CSV":
    mapped_count = len(meta.get("mapped_columns", {}))
    unmapped_cols = meta.get("unmapped_columns", [])
    st.success(
        f"Validated upload **{meta.get('file_name', 'upload.csv')}**: {meta.get('total_raw_rows', len(df)):,} rows × {meta.get('total_raw_cols', 0)} columns "
        f"({mapped_count} canonical field(s) mapped)."
    )
    if unmapped_cols:
        st.caption(f"Unmapped columns preserved in raw dataframe: {', '.join(str(c) for c in unmapped_cols)}")

render_objective_readiness_warnings(qa, model_meta, df)

# --- Mutually Exclusive Coverage Calculation (No Double Counting) ---
total_recs = metrics["total_records"]
flagged_recs = metrics["total_flagged_records"]
flag_pct = (flagged_recs / total_recs * 100) if total_recs > 0 else 0.0

missing_exp = df["expenditure"].isna() if "expenditure" in df.columns else pd.Series([True] * len(df), index=df.index)
missing_work = (df["work_name"].astype(str).str.strip() == "") if "work_name" in df.columns else pd.Series([True] * len(df), index=df.index)
missing_start = df["start_date_parsed"].isna() if "start_date_parsed" in df.columns else pd.Series([True] * len(df), index=df.index)
incomplete_mask = missing_exp | missing_work | missing_start

flagged_mask = df["has_any_flag"].fillna(False).astype(bool) if "has_any_flag" in df.columns else pd.Series([False] * len(df), index=df.index)
evaluated_unflagged_recs = int((~flagged_mask & ~incomplete_mask).sum())
unflagged_incomplete_recs = int((~flagged_mask & incomplete_mask).sum())
eval_unflagged_pct = (evaluated_unflagged_recs / total_recs * 100) if total_recs > 0 else 0.0

# --- Row 1: Portfolio Record Coverage KPIs (Anomaly-Centric, Counting Unit = Individual Records) ---
r1_c1, r1_c2, r1_c3 = st.columns(3)
with r1_c1:
    st.markdown(
        render_kpi_card(
            title="Total Project Records",
            value=f"{total_recs:,}",
            delta="Counting unit: individual dataset rows",
            icon="📁",
            icon_bg="rgba(56, 189, 248, 0.18)",
            icon_color="#38BDF8",
            card_bg="linear-gradient(135deg, #101B36 0%, #15244A 100%)",
        ),
        unsafe_allow_html=True,
    )
with r1_c2:
    st.markdown(
        render_kpi_card(
            title="Unique Flagged Records",
            value=f"{flagged_recs:,}",
            delta=f"{flag_pct:.1f}% of total (at least 1 flag; no double-count)",
            icon="⚠️",
            icon_bg="rgba(239, 68, 68, 0.2)",
            icon_color="#EF4444",
            card_bg="linear-gradient(135deg, #241424 0%, #2D1525 100%)",
        ),
        unsafe_allow_html=True,
    )
with r1_c3:
    st.markdown(
        render_kpi_card(
            title="Evaluated (Unflagged)",
            value=f"{evaluated_unflagged_recs:,}",
            delta=f"{eval_unflagged_pct:.1f}% evaluated unflagged • {unflagged_incomplete_recs:,} missing fields",
            icon="📊",
            icon_bg="rgba(16, 185, 129, 0.2)",
            icon_color="#10B981",
            card_bg="linear-gradient(135deg, #0F2228 0%, #132D2E 100%)",
        ),
        unsafe_allow_html=True,
    )

# --- Row 2: Four Detection Objectives KPI Cards ---
r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
with r2_c1:
    o1_sub = "Peer IQR expenditure check" if qa.get("is_ready_for_o1", True) else "Unavailable (missing expenditure)"
    st.markdown(
        render_kpi_card(
            title="O1: Cost Anomalies",
            value=f"{metrics['o1_cost_flags']:,}",
            delta=o1_sub,
            icon="💰",
            icon_bg="rgba(56, 189, 248, 0.15)",
            icon_color="#38BDF8",
        ),
        unsafe_allow_html=True,
    )
with r2_c2:
    o2_sub = f"{len(candidate_pairs):,} candidate pair(s)" if qa.get("is_ready_for_o2", True) else "Unavailable (missing work_name)"
    st.markdown(
        render_kpi_card(
            title="O2: Duplicate Records",
            value=f"{metrics['o2_duplicate_flags']:,}",
            delta=o2_sub,
            icon="📑",
            icon_bg="rgba(245, 158, 11, 0.15)",
            icon_color="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
with r2_c3:
    o3_sub = "Chronology & duration check" if qa.get("is_ready_for_o3", True) else "Unavailable (missing start_date)"
    st.markdown(
        render_kpi_card(
            title="O3: Timeline Anomalies",
            value=f"{metrics['o3_timeline_flags']:,}",
            delta=o3_sub,
            icon="⏳",
            icon_bg="rgba(239, 68, 68, 0.15)",
            icon_color="#EF4444",
        ),
        unsafe_allow_html=True,
    )
with r2_c4:
    o4_sub = f"Contamination: {contamination_rate:.0%}" if model_meta.get("status") == "ACTIVE" else "Model Disabled"
    st.markdown(
        render_kpi_card(
            title="O4: Isolation Forest",
            value=f"{metrics['o4_ai_flags']:,}",
            delta=o4_sub,
            icon="🤖",
            icon_bg="rgba(168, 85, 247, 0.15)",
            icon_color="#A855F7",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

# --- Row 3: Charts (Module Bar Chart + Mutually Exclusive Coverage Donut) ---
col_bar, col_donut = st.columns([1.3, 1], gap="medium")

with col_bar:
    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-panel-title">Anomaly Counts Across Detection Modules</div>
            <div class="glass-panel-sub">Flagged records per objective (a single record may appear in multiple bars if multiple flags trigger)</div>
            """,
            unsafe_allow_html=True,
        )

        mod_df = pd.DataFrame([
            {"Module": "O1: Cost", "Count": int(metrics["o1_cost_flags"]), "Color": "#38BDF8"},
            {"Module": "O2: Duplicates", "Count": int(metrics["o2_duplicate_flags"]), "Color": "#F59E0B"},
            {"Module": "O3: Timeline", "Count": int(metrics["o3_timeline_flags"]), "Color": "#EF4444"},
            {"Module": "O4: Isolation Forest", "Count": int(metrics["o4_ai_flags"]), "Color": "#A855F7"},
        ])

        fig_bar = go.Figure(
            go.Bar(
                x=mod_df["Module"],
                y=mod_df["Count"],
                marker=dict(color=mod_df["Color"], line=dict(color="rgba(255,255,255,0.18)", width=1)),
                text=mod_df["Count"],
                textposition="auto",
                textfont=dict(color="#F8FAFC", size=12),
                hovertemplate="%{x}: %{y} record(s)<extra></extra>",
            )
        )
        apply_dark_plotly_theme(fig_bar)
        fig_bar.update_layout(
            height=280,
            showlegend=False,
            margin=dict(l=20, r=20, t=15, b=30),
            xaxis=dict(title="", showgrid=False),
            yaxis=dict(title="Records Flagged", dtick=max(1, int(max(mod_df["Count"].max(), 1) / 4)) if mod_df["Count"].max() > 4 else 1),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with col_donut:
    with st.container(border=True):
        st.markdown(
            """
            <div class="glass-panel-title">Mutually Exclusive Record Coverage</div>
            <div class="glass-panel-sub">Separates flagged records, evaluated unflagged records, and records missing key fields</div>
            """,
            unsafe_allow_html=True,
        )

        cov_rows = [
            {"Category": "Flagged for Review", "Count": flagged_recs, "Color": "#EF4444"},
            {"Category": "Evaluated (Unflagged)", "Count": evaluated_unflagged_recs, "Color": "#10B981"},
            {"Category": "Insufficient Data (Unflagged)", "Count": unflagged_incomplete_recs, "Color": "#64748B"},
        ]
        cov_df = pd.DataFrame([r for r in cov_rows if r["Count"] > 0])

        if not cov_df.empty:
            fig_donut = go.Figure(
                go.Pie(
                    labels=cov_df["Category"],
                    values=cov_df["Count"],
                    hole=0.56,
                    marker=dict(colors=cov_df["Color"], line=dict(color="#0B132B", width=2)),
                    textinfo="value+percent",
                    textfont=dict(color="#F8FAFC", size=12),
                    hovertemplate="%{label}: %{value} record(s) (%{percent})<extra></extra>",
                )
            )
            apply_dark_plotly_theme(fig_donut)
            fig_donut.update_layout(
                height=280,
                margin=dict(l=10, r=10, t=10, b=35),
                legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info("No records available to display coverage breakdown.")

# --- Legal & Scope Disclaimer Box ---
st.markdown(
    """
    <div style="background: rgba(14, 23, 47, 0.7); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 12px 18px; margin-bottom: 16px; display: flex; align-items: center; gap: 12px;">
        <span style="font-size: 1.25rem;">⚖️</span>
        <span style="font-size: 0.84rem; color: #94A3B8; line-height: 1.45;">
            <strong style="color: #F8FAFC;">Administrative Screening Notice:</strong> Flagged records indicate statistical anomalies,
            chronological discrepancies, or candidate duplicates requiring verification. Unflagged records have not triggered automated thresholds
            and are not guaranteed fraud-free. <em>An anomaly flag or score does not establish fraud or wrongdoing.</em>
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Prioritized Flagged Records Table ---
with st.container(border=True):
    st.markdown(
        """
        <div class="glass-panel-title">🚨 Prioritized Flagged Records</div>
        <div class="glass-panel-sub">Ranked by multi-objective flag count and Isolation Forest anomaly score. Open <strong>Project Records</strong> in the sidebar to inspect full evidence for any record.</div>
        """,
        unsafe_allow_html=True,
    )

    flagged_subset = df[df["has_any_flag"]].copy() if "has_any_flag" in df.columns else pd.DataFrame()

    if not flagged_subset.empty:
        sort_cols = [c for c in ("total_flags_count", "ai_anomaly_score") if c in flagged_subset.columns]
        if sort_cols:
            flagged_subset = flagged_subset.sort_values(by=sort_cols, ascending=False)

        display_df = flagged_subset.copy()
        if "expenditure" in display_df.columns:
            display_df["Expenditure (₹ L)"] = display_df["expenditure"].apply(
                lambda x: f"₹{x:,.2f} L" if pd.notna(x) else "Not Available"
            )
        for col_txt in ("project_id", "work_name", "district", "project_type", "active_detectors", "unified_flag_summary", "review_status"):
            if col_txt in display_df.columns:
                display_df[col_txt] = display_df[col_txt].apply(safe_display)

        cols_order = [
            "project_id",
            "work_name",
            "district",
            "project_type",
            "Expenditure (₹ L)",
            "active_detectors",
            "unified_flag_summary",
            "review_status",
        ]
        available_display_cols = [c for c in cols_order if c in display_df.columns]

        st.dataframe(
            display_df[available_display_cols],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No anomalies detected across the active detection modules.")

# --- Bottom QA Diagnostics & Data Quality Summary ---
with st.expander("📋 Data Ingestion & Quality Diagnostics (QA Audit Summary)"):
    st.markdown(
        """
        <div style="font-size: 0.85rem; color: #94A3B8; margin-bottom: 12px;">
            The QA diagnostic layer inspects raw ingestion inputs for malformed data types, missing required attributes,
            and data entry inconsistencies prior to detector execution.
        </div>
        """,
        unsafe_allow_html=True,
    )
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Duplicate IDs", f"{qa['duplicate_id_count']}")
    q2.metric("Missing Costs", f"{qa['missing_expenditure_count']}")
    q3.metric("Negative / Zero Spend", f"{qa['negative_expenditure_count'] + qa['zero_expenditure_count']}")
    q4.metric("Missing Dates", f"{qa['missing_start_dates'] + qa['missing_completion_dates']}")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    col_q_sub1, col_q_sub2 = st.columns(2)
    with col_q_sub1:
        st.write(f"• **Distinct Reporting Sectors**: {qa.get('distinct_project_types', 0)}")
        st.write(f"• **Distinct Districts**: {qa.get('distinct_districts', 0)}")
    with col_q_sub2:
        st.write(f"• **Ready for O1 Cost Comparison**: {'✅ Yes' if qa.get('is_ready_for_o1') else '⚠️ Incomplete'}")
        st.write(f"• **Ready for O2 Duplicate Detection**: {'✅ Yes' if qa.get('is_ready_for_o2') else '⚠️ Incomplete'}")
        st.write(f"• **Ready for O3 Timeline Checks**: {'✅ Yes' if qa.get('is_ready_for_o3') else '⚠️ Incomplete'}")
        st.write(f"• **Ready for O4 Isolation Forest**: {'✅ Yes' if qa.get('is_ready_for_o4') else '⚠️ Incomplete'}")

    if qa.get("issues"):
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        st.markdown("<strong style='color: #F8FAFC;'>Identified Data Quality Warnings:</strong>", unsafe_allow_html=True)
        for issue in qa["issues"]:
            st.warning(issue.get("message", "Quality warning identified."))

render_bottom_banner(is_synthetic=is_synthetic_active)
