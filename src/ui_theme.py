"""
UI Theme and Styling Components for MPLAD-Insight.

Provides dark navy glassmorphic design system, custom card generators,
status badge renderers, and dark-themed Plotly charts.
"""

from __future__ import annotations
import html
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

_LOGO_PATH = str(Path(__file__).resolve().parent / "assets" / "logo.svg")

# Color Constants
COLOR_BG = "#0B132B"
COLOR_CARD = "#111A35"
COLOR_CARD_BORDER = "rgba(56, 189, 248, 0.15)"
COLOR_PRIMARY = "#38BDF8"
COLOR_ACCENT_BLUE = "#2563EB"
COLOR_TEXT_PRIMARY = "#F8FAFC"
COLOR_TEXT_MUTED = "#94A3B8"
COLOR_FLAGGED = "#EF4444"
COLOR_FLAGGED_BG = "rgba(239, 68, 68, 0.18)"
COLOR_CLEAN = "#10B981"
COLOR_CLEAN_BG = "rgba(16, 185, 129, 0.18)"
COLOR_PURPLE = "#A855F7"


def inject_custom_theme() -> None:
    """Injects comprehensive dark navy CSS styling matching the design mockup."""
    # Render logo in sidebar if available
    if hasattr(st, "logo") and Path(_LOGO_PATH).exists():
        try:
            st.logo(_LOGO_PATH, size="large")
        except Exception:
            pass

    st.markdown(
        f"""
        <style>
        /* Base page styling */
        .stApp {{
            background-color: {COLOR_BG} !important;
            color: {COLOR_TEXT_PRIMARY} !important;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}

        /* Header bar elements */
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}

        /* Main container spacing */
        .block-container {{
            padding-top: 1.8rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1400px !important;
        }}

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {{
            background-color: #0E172F !important;
            border-right: 1px solid rgba(56, 189, 248, 0.12) !important;
        }}
        section[data-testid="stSidebar"] div.stRadio > label {{
            color: {COLOR_TEXT_PRIMARY} !important;
        }}

        /* Sidebar Logo Header */
        div[data-testid="stSidebarHeader"] {{
            padding: 1.25rem 1.1rem 0.5rem 1.1rem !important;
            display: flex !important;
            align-items: center !important;
        }}
        div[data-testid="stLogo"] img {{
            height: 38px !important;
            width: auto !important;
            max-height: 44px !important;
        }}

        /* Sidebar Nav Links */
        div[data-testid="stSidebarNav"] {{
            padding-top: 0.2rem !important;
            margin-bottom: 0.5rem !important;
        }}
        div[data-testid="stSidebarNav"] ul {{
            padding: 0 !important;
            margin: 0 !important;
            list-style: none !important;
        }}
        div[data-testid="stSidebarNav"] ul li {{
            margin: 0 !important;
            padding: 0 !important;
        }}
        div[data-testid="stSidebarNav"] ul li a {{
            border-radius: 8px !important;
            margin: 3px 10px !important;
            padding: 9px 14px !important;
            color: #94A3B8 !important;
            font-size: 0.92rem !important;
            font-weight: 500 !important;
            text-decoration: none !important;
            transition: all 0.15s ease-in-out !important;
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            border-left: none !important;
        }}
        div[data-testid="stSidebarNav"] ul li a:hover {{
            background-color: rgba(56, 189, 248, 0.08) !important;
            color: #F8FAFC !important;
            transform: translateX(2px);
        }}
        div[data-testid="stSidebarNav"] ul li a[aria-current="page"] {{
            background: linear-gradient(90deg, #1D4ED8 0%, #2563EB 100%) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 14px rgba(29, 78, 216, 0.45) !important;
            border-left: none !important;
        }}

        /* Hide default Streamlit link text & icons */
        div[data-testid="stSidebarNav"] ul li a span {{
            display: none !important;
        }}

        /* Nav item 1: Dashboard */
        div[data-testid="stSidebarNav"] ul li:nth-child(1) a::before,
        div[data-testid="stSidebarNav"] ul li a[href$="app"]::before,
        div[data-testid="stSidebarNav"] ul li a[href*="app.py"]::before {{
            content: "🏠  Dashboard" !important;
            display: inline-block;
            color: inherit;
            font-weight: inherit;
        }}

        /* Nav item 2: Project Records */
        div[data-testid="stSidebarNav"] ul li:nth-child(2) a::before,
        div[data-testid="stSidebarNav"] ul li a[href*="Project_Records"]::before {{
            content: "🗃️  Project Records" !important;
            display: inline-block;
            color: inherit;
            font-weight: inherit;
        }}

        /* Nav item 3: Cost Analysis */
        div[data-testid="stSidebarNav"] ul li:nth-child(3) a::before,
        div[data-testid="stSidebarNav"] ul li a[href*="Cost_Analysis"]::before {{
            content: "📊  Cost Analysis" !important;
            display: inline-block;
            color: inherit;
            font-weight: inherit;
        }}

        /* Nav item 4: Duplicate Detection */
        div[data-testid="stSidebarNav"] ul li:nth-child(4) a::before,
        div[data-testid="stSidebarNav"] ul li a[href*="Duplicate_Detection"]::before {{
            content: "📑  Duplicate Detection" !important;
            display: inline-block;
            color: inherit;
            font-weight: inherit;
        }}

        /* Nav item 5: Timeline Analysis */
        div[data-testid="stSidebarNav"] ul li:nth-child(5) a::before,
        div[data-testid="stSidebarNav"] ul li a[href*="Timeline_Analysis"]::before {{
            content: "⏳  Timeline Analysis" !important;
            display: inline-block;
            color: inherit;
            font-weight: inherit;
        }}

        /* Nav item 6: AI Anomaly Explorer */
        div[data-testid="stSidebarNav"] ul li:nth-child(6) a::before,
        div[data-testid="stSidebarNav"] ul li a[href*="AI_Anomaly_Explorer"]::before {{
            content: "🤖  AI Anomaly Explorer" !important;
            display: inline-block;
            color: inherit;
            font-weight: inherit;
        }}

        /* Nav item 7: Reports & Export */
        div[data-testid="stSidebarNav"] ul li:nth-child(7) a::before,
        div[data-testid="stSidebarNav"] ul li a[href*="Reports_Export"]::before {{
            content: "📄  Reports & Export" !important;
            display: inline-block;
            color: inherit;
            font-weight: inherit;
        }}

        /* Bottom element: Dark Mode */
        div[data-testid="stSidebarNav"]::after {{
            content: "🌙  Dark Mode";
            display: flex;
            align-items: center;
            color: #94A3B8;
            font-size: 0.92rem;
            font-weight: 500;
            margin: 14px 10px 8px 10px;
            padding: 9px 14px;
            border-top: 1px solid rgba(56, 189, 248, 0.12);
        }}

        /* KPI Metric Cards */
        .kpi-card {{
            background: linear-gradient(135deg, #111A35 0%, #162244 100%);
            border: 1px solid {COLOR_CARD_BORDER};
            border-radius: 12px;
            padding: 18px 20px;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25);
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.35);
        }}
        .kpi-title {{
            color: {COLOR_TEXT_MUTED};
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 4px;
        }}
        .kpi-value {{
            color: {COLOR_TEXT_PRIMARY};
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.5px;
            line-height: 1.2;
        }}
        .kpi-delta {{
            font-size: 0.78rem;
            font-weight: 600;
            margin-top: 4px;
        }}
        .kpi-delta-up {{
            color: #34D399;
        }}
        .kpi-delta-down {{
            color: #F87171;
        }}
        .kpi-icon-box {{
            width: 44px;
            height: 44px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.3rem;
            flex-shrink: 0;
        }}

        /* Glass Panel */
        .glass-panel {{
            background: #111A35;
            border: 1px solid {COLOR_CARD_BORDER};
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 18px;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        }}
        .glass-panel-title {{
            font-size: 1.1rem;
            font-weight: 600;
            color: {COLOR_TEXT_PRIMARY};
            margin-bottom: 4px;
        }}
        .glass-panel-sub {{
            font-size: 0.85rem;
            color: {COLOR_TEXT_MUTED};
            margin-bottom: 14px;
        }}

        /* Bordered Containers (Native Glass Cards) */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: #111A35 !important;
            border: 1px solid rgba(56, 189, 248, 0.18) !important;
            border-radius: 14px !important;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25) !important;
            margin-bottom: 14px !important;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] > div {{
            background-color: transparent !important;
            border: none !important;
            padding: 16px 20px !important;
        }}

        /* Badges */
        .badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.3px;
        }}
        .badge-clean {{
            background-color: {COLOR_CLEAN_BG};
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }}
        .badge-flagged {{
            background-color: {COLOR_FLAGGED_BG};
            color: #F87171;
            border: 1px solid rgba(239, 68, 68, 0.3);
        }}
        .badge-info {{
            background-color: rgba(56, 189, 248, 0.15);
            color: #38BDF8;
            border: 1px solid rgba(56, 189, 248, 0.3);
        }}
        .badge-synthetic {{
            background: rgba(245, 158, 11, 0.18) !important;
            color: #FBBF24 !important;
            border: 1px solid rgba(245, 158, 11, 0.4) !important;
            padding: 3px 10px !important;
            border-radius: 9999px !important;
            font-size: 0.74rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.5px !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 5px !important;
        }}

        /* Action Buttons */
        .stButton > button {{
            background: linear-gradient(90deg, #2563EB 0%, #1D4ED8 100%) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
            border: none !important;
            padding: 0.45rem 1.1rem !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.3) !important;
            transition: all 0.15s ease-in-out !important;
        }}
        .stButton > button:hover {{
            box-shadow: 0 4px 12px rgba(56, 189, 248, 0.4) !important;
            transform: translateY(-1px);
        }}

        /* Top Bar Styling */
        .top-navbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            padding-bottom: 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid rgba(56, 189, 248, 0.12);
        }}
        .top-navbar-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {COLOR_TEXT_PRIMARY};
            margin: 0;
            letter-spacing: -0.3px;
        }}
        .top-navbar-sub {{
            font-size: 0.85rem;
            color: {COLOR_TEXT_MUTED};
            margin-top: 2px;
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
        }}
        .top-navbar-actions {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}

        /* Responsive Breakpoints */
        @media (max-width: 768px) {{
            .top-navbar {{
                flex-direction: column;
                align-items: flex-start;
            }}
            .kpi-card {{
                padding: 14px 16px;
            }}
            .kpi-value {{
                font-size: 1.35rem;
            }}
            .kpi-icon-box {{
                width: 38px;
                height: 38px;
                font-size: 1.1rem;
            }}
        }}
        .nav-avatar {{
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background: linear-gradient(135deg, #2563EB, #38BDF8);
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.9rem;
            color: white;
            box-shadow: 0 2px 6px rgba(0,0,0,0.3);
        }}
        .nav-bell {{
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background: #111A35;
            border: 1px solid {COLOR_CARD_BORDER};
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1rem;
            color: {COLOR_TEXT_MUTED};
        }}

        /* Bottom Banner */
        .bottom-banner {{
            background: linear-gradient(135deg, #0D1630 0%, #152248 100%);
            border: 1px solid {COLOR_CARD_BORDER};
            border-radius: 12px;
            padding: 24px;
            text-align: center;
            margin-top: 30px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }}

        /* Dataframe styling */
        div[data-testid="stDataFrame"] {{
            border: 1px solid {COLOR_CARD_BORDER};
            border-radius: 10px;
            overflow: hidden;
        }}

        /* Streamlit text input & select box refinement */
        div[data-baseweb="input"] {{
            background-color: #0E172F !important;
            border-color: rgba(56, 189, 248, 0.2) !important;
            border-radius: 8px !important;
        }}
        div[data-baseweb="select"] > div {{
            background-color: #0E172F !important;
            border-color: rgba(56, 189, 248, 0.2) !important;
            border-radius: 8px !important;
        }}

        /* Expander refinement */
        div[data-testid="stExpander"] {{
            background-color: #111A35 !important;
            border: 1px solid {COLOR_CARD_BORDER} !important;
            border-radius: 10px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_dark_plotly_theme(fig: go.Figure) -> go.Figure:
    """Applies unified dark navy aesthetic to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLOR_TEXT_MUTED, family="sans-serif", size=12),
        margin=dict(l=24, r=24, t=36, b=24),
        xaxis=dict(
            gridcolor="rgba(56, 189, 248, 0.08)",
            zerolinecolor="rgba(56, 189, 248, 0.12)",
            tickfont=dict(color=COLOR_TEXT_MUTED),
        ),
        yaxis=dict(
            gridcolor="rgba(56, 189, 248, 0.08)",
            zerolinecolor="rgba(56, 189, 248, 0.12)",
            tickfont=dict(color=COLOR_TEXT_MUTED),
        ),
        legend=dict(
            font=dict(color=COLOR_TEXT_PRIMARY),
            bgcolor="rgba(17, 26, 53, 0.8)",
            bordercolor="rgba(56, 189, 248, 0.15)",
            borderwidth=1,
        ),
    )
    return fig


def render_kpi_card(
    title: str,
    value: str,
    delta: str = "",
    icon: str = "📁",
    icon_bg: str = "rgba(56, 189, 248, 0.15)",
    icon_color: str = "#38BDF8",
    delta_is_up: bool | None = None,
    card_bg: str = "",
    *args,
    **kwargs,
) -> str:
    """Returns HTML for a modern KPI card without fabricated trend arrows unless requested."""
    if "card_bg" in kwargs:
        card_bg = kwargs["card_bg"]

    delta_html = ""
    if delta:
        if delta_is_up is None:
            delta_html = f'<div class="kpi-delta" style="color: {COLOR_TEXT_MUTED}; font-weight: 500;">{delta}</div>'
        else:
            delta_class = "kpi-delta-up" if delta_is_up else "kpi-delta-down"
            arrow = "↑" if delta_is_up else "↓"
            delta_html = f'<div class="kpi-delta {delta_class}">{arrow} {delta}</div>'

    style_attr = f'style="background: {card_bg};"' if card_bg else ""

    html = f"""
    <div class="kpi-card" {style_attr}>
        <div>
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        <div class="kpi-icon-box" style="background: {icon_bg}; color: {icon_color};">
            {icon}
        </div>
    </div>
    """
    return html


def safe_display(val: object, default: str = "Not Available") -> str:
    """Safely converts None, NaN, NaT, empty, or placeholder values to a clean label."""
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except Exception:
        pass
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "nat", "null", "n/a", "<na>"}:
        return default
    return s


def safe_html(val: object, default: str = "Not Available") -> str:
    """Normalizes display values and escapes HTML entities before rendering in HTML."""
    return html.escape(safe_display(val, default), quote=True)


def clear_audit_session_state(preserve_auth: bool = False) -> None:
    """Clears dataset, pipeline, and page inspection state for clean session isolation."""
    keys_to_clear = [
        "df",
        "raw_df",
        "qa",
        "metrics",
        "model_meta",
        "meta",
        "candidate_pairs",
        "readiness",
        "selected_record_idx",
        "selected_record_id",
        "inspector_record_select",
        "records_current_page",
        "active_dataset_signature",
    ]
    if not preserve_auth:
        keys_to_clear.extend(
            [
                "authenticated",
                "username",
                "data_source_mode",
                "uploaded_csv_bytes",
                "uploaded_csv_name",
                "uploaded_is_synthetic",
            ]
        )
    for k in keys_to_clear:
        st.session_state.pop(k, None)
    if not preserve_auth:
        st.session_state["authenticated"] = False


def render_top_navbar(
    title: str = "MPLAD-Insight",
    subtitle: str = "Audit Portal",
    is_synthetic: bool = False,
    *args,
    **kwargs,
) -> None:
    """Renders the clean page header with title, subtitle, and synthetic badge."""
    if "is_synthetic" in kwargs:
        is_synthetic = bool(kwargs["is_synthetic"])

    synthetic_pill = ""
    if is_synthetic:
        synthetic_pill = '<span class="badge-synthetic">⚠️ SYNTHETIC BENCHMARK DATA</span>'

    st.markdown(
        f"""
        <div class="top-navbar">
            <div>
                <h1 class="top-navbar-title">{safe_html(title, title)}</h1>
                <div class="top-navbar-sub">
                    <span>{safe_html(subtitle, subtitle)}</span>
                    {synthetic_pill}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_active_dataset_banner(meta: dict | None, total_records: int = 0) -> None:
    """Displays active dataset name, source, and type consistently across pages."""
    meta = meta or {}
    file_name = safe_html(meta.get("file_name"), "Not Available")
    source_name = safe_html(meta.get("source_name"), "Not Available")
    loaded_at_raw = safe_display(meta.get("loaded_at"), "")
    loaded_at = safe_html(loaded_at_raw[:19].replace("T", " "), "Not Available") if loaded_at_raw else "Not Available"
    is_synthetic = bool(meta.get("is_synthetic", False))

    badge_html = (
        '<span class="badge-synthetic">⚠️ SYNTHETIC BENCHMARK DATA</span>'
        if is_synthetic
        else '<span class="badge badge-info">📂 USER-UPLOADED DATASET</span>'
    )

    st.markdown(
        f"""
        <div style="background: rgba(17, 26, 53, 0.72); border: 1px solid {COLOR_CARD_BORDER}; border-radius: 8px; padding: 8px 14px; margin-bottom: 14px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
            <div style="font-size: 0.84rem; color: #94A3B8; display: flex; align-items: center; flex-wrap: wrap; gap: 10px;">
                <span>Active Dataset: <strong style="color: #F8FAFC;">{file_name}</strong></span>
                <span>• Source: <strong style="color: #CBD5E1;">{source_name}</strong></span>
                <span>• Records: <strong style="color: #CBD5E1;">{total_records:,}</strong></span>
                {badge_html}
            </div>
            <div style="font-size: 0.78rem; color: #64748B;">
                Loaded: <span style="color: #94A3B8;">{loaded_at}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_objective_readiness_warnings(
    qa: dict | None,
    model_meta: dict | None,
    df: "pd.DataFrame | None" = None,
    target_objective: str | None = None,
) -> None:
    """Displays explicit warnings when required fields for objectives are missing or insufficient."""
    qa = qa or {}
    model_meta = model_meta or {}
    warnings: list[str] = []

    if target_objective in (None, "O1") and not qa.get("is_ready_for_o1", True):
        warnings.append(
            "O1 (Cost Analysis): Cannot establish peer cost baselines because valid expenditure values are missing or fewer than 4 records have expenditure."
        )
    if target_objective in (None, "O2") and not qa.get("is_ready_for_o2", True):
        warnings.append(
            "O2 (Duplicate Detection): Cannot evaluate project similarity because `work_name` descriptions are missing or empty."
        )
    if target_objective in (None, "O3") and not qa.get("is_ready_for_o3", True):
        warnings.append(
            "O3 (Timeline Analysis): Cannot evaluate chronological timelines because valid `start_date` values are unavailable."
        )
    elif target_objective == "O3" and df is not None and "completion_date_parsed" in df.columns:
        if int(df["completion_date_parsed"].notna().sum()) == 0:
            warnings.append(
                "O3 (Timeline Analysis): No valid `completion_date` values exist in the active dataset; execution duration checks cannot compute project durations."
            )

    if target_objective in (None, "O4") and model_meta.get("status") == "DISABLED":
        warnings.append(
            f"O4 (Isolation Forest): Disabled — {model_meta.get('message', 'insufficient valid numerical/categorical records (requires ≥ 10 records).')}"
        )

    if warnings:
        if len(warnings) == 1:
            st.warning(f"⚠️ {warnings[0]}")
        else:
            joined = "\n".join(f"- {w}" for w in warnings)
            st.warning(f"⚠️ **Module Coverage Notices (Missing or Insufficient Dataset Fields):**\n{joined}")


def render_child_sidebar_session(meta: dict | None) -> None:
    """Renders consistent, non-duplicated user & active dataset sidebar info on subpages."""
    meta = meta or {}
    current_user = safe_html(st.session_state.get("username"), "Demo Auditor")
    active_file = safe_html(meta.get("file_name"), "Not Available")
    active_source = safe_html(meta.get("source_name"), "Not Available")

    with st.sidebar:
        st.markdown(
            f"""
            <div style="background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 6px; padding: 6px 10px; margin-top: 8px; margin-bottom: 10px; font-size: 0.82rem; color: #38BDF8;">
                👤 Signed in as: <strong>{current_user}</strong>
            </div>
            <div style="background: rgba(17, 26, 53, 0.7); border: 1px solid {COLOR_CARD_BORDER}; border-radius: 6px; padding: 8px 10px; margin-bottom: 12px; font-size: 0.79rem; color: #94A3B8; line-height: 1.4;">
                <div>Dataset: <strong style="color: #F8FAFC;">{active_file}</strong></div>
                <div>Source: <strong style="color: #CBD5E1;">{active_source}</strong></div>
                <div style="margin-top: 4px; color: #64748B;">Switch datasets from the Dashboard sidebar.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🔒 Sign Out", use_container_width=True, key="btn_child_signout"):
            clear_audit_session_state(preserve_auth=False)
            st.rerun()


def render_bottom_banner(is_synthetic: bool = False, *args, **kwargs) -> None:
    """Renders the Parliament footer banner matching the reference."""
    if "is_synthetic" in kwargs:
        is_synthetic = bool(kwargs["is_synthetic"])

    synthetic_notice = ""
    if is_synthetic:
        synthetic_notice = (
            '<div style="color: #FBBF24; font-size: 0.8rem; margin-top: 6px;">'
            '⚠️ Note: Active dataset is synthetic benchmark data for evaluation purposes.'
            '</div>'
        )

    st.markdown(
        f"""
        <div class="bottom-banner">
            <div style="display: flex; align-items: center; justify-content: center; gap: 14px; margin-bottom: 6px;">
                <div style="width: 38px; height: 38px; border-radius: 50%; background: #064E3B; border: 2px solid #10B981; display: flex; align-items: center; justify-content: center; font-size: 1.2rem; color: #34D399;">
                    ✓
                </div>
                <div style="font-size: 1.5rem; font-weight: 700; color: #F8FAFC; letter-spacing: -0.3px;">
                    MPLAD<span style="color: #38BDF8;">-Insight</span>
                </div>
            </div>
            <div style="color: #94A3B8; font-size: 0.95rem; font-weight: 500;">
                Smart. Transparent. Accountable.
            </div>
            <div style="color: #94A3B8; font-size: 0.78rem; margin-top: 8px; line-height: 1.4;">
                🎓 Academic Project Notice: MPLAD-Insight is a student academic mini project and is NOT an official government portal.
                Detected anomalies indicate statistical or heuristic screening patterns and do not prove fraud or corruption.
            </div>
            {synthetic_notice}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_asset_b64(rel_path: str) -> str:
    """Reads a file from the project directory and returns base64 encoded string, or empty string if missing."""
    from pathlib import Path
    import base64
    try:
        p = Path(__file__).resolve().parent.parent / rel_path
        if p.exists() and p.is_file():
            with open(p, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        pass
    return ""


def inject_login_page_css(parliament_b64: str = "") -> None:
    """Injects custom CSS specifically for the two-panel login screen."""
    st.markdown(
        """
        <style>
        /* Hide sidebar and logo completely on login page */
        section[data-testid="stSidebar"],
        div[data-testid="stLogo"],
        [data-testid="stLogo"] {
            display: none !important;
        }

        /* Center login block and adjust max-width */
        .block-container {
            max-width: 1020px !important;
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
        }

        /* Two-panel unified card container */
        div[data-testid="stHorizontalBlock"] {
            background: #0A1128 !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
            border-radius: 20px !important;
            box-shadow: 0 0 35px rgba(14, 165, 233, 0.2), 0 25px 60px rgba(0, 0, 0, 0.85) !important;
            overflow: hidden !important;
            gap: 0px !important;
            align-items: stretch !important;
        }

        /* Normalize inner column paddings */
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"],
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            padding: 0px !important;
            display: flex !important;
            flex-direction: column !important;
        }

        /* Right column content container */
        .login-right-content {
            padding: 44px 38px !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            height: 100% !important;
            background: #0B132B !important;
        }

        /* Form input styling inside right panel */
        div[data-testid="stHorizontalBlock"] div[data-baseweb="input"] {
            background-color: #111A33 !important;
            border: 1px solid rgba(56, 189, 248, 0.2) !important;
            border-radius: 8px !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
            height: 48px !important;
            margin-bottom: 6px !important;
        }
        div[data-testid="stHorizontalBlock"] div[data-baseweb="input"]:focus-within {
            border-color: #38BDF8 !important;
            box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25) !important;
        }
        div[data-testid="stHorizontalBlock"] input {
            color: #F8FAFC !important;
            font-size: 0.95rem !important;
            padding-left: 12px !important;
        }
        div[data-testid="stHorizontalBlock"] input::placeholder {
            color: #64748B !important;
        }

        /* Primary Login Button */
        div[data-testid="stHorizontalBlock"] button[kind="primary"] {
            background: #0066FF !important;
            background-color: #0066FF !important;
            color: #FFFFFF !important;
            font-size: 1rem !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
            height: 44px !important;
            border: none !important;
            box-shadow: 0 4px 14px rgba(0, 102, 255, 0.35) !important;
            transition: all 0.2s ease !important;
            margin-top: 4px !important;
        }
        div[data-testid="stHorizontalBlock"] button[kind="primary"]:hover {
            background: #2563EB !important;
            background-color: #2563EB !important;
            box-shadow: 0 6px 20px rgba(0, 102, 255, 0.5) !important;
            transform: translateY(-1px) !important;
        }

        /* Secondary Admin Login Button */
        div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
            background: transparent !important;
            border: 1px solid rgba(56, 189, 248, 0.22) !important;
            color: #94A3B8 !important;
            font-size: 0.92rem !important;
            font-weight: 500 !important;
            border-radius: 8px !important;
            height: 42px !important;
            transition: all 0.2s ease !important;
        }
        div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {
            color: #38BDF8 !important;
            border-color: #38BDF8 !important;
            background: rgba(56, 189, 248, 0.08) !important;
        }

        /* Divider styling */
        .login-divider {
            display: flex;
            align-items: center;
            margin: 18px 0 14px 0;
            text-align: center;
        }
        .divider-line {
            flex-grow: 1;
            height: 1px;
            background: rgba(148, 163, 184, 0.2);
        }
        .divider-text {
            padding: 0 12px;
            color: #94A3B8;
            font-size: 0.85rem;
            font-weight: 500;
        }

        /* Demo evaluation notice box */
        .demo-login-notice {
            margin-top: 20px;
            padding: 10px 14px;
            background: rgba(15, 23, 42, 0.8);
            border: 1px dashed rgba(56, 189, 248, 0.25);
            border-radius: 8px;
            font-size: 0.78rem;
            color: #94A3B8;
            line-height: 1.45;
            text-align: center;
        }

        /* Responsive Breakpoints for mobile screens */
        @media (max-width: 768px) {
            div[data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
                border-radius: 16px !important;
            }
            .login-hero-container {
                border-radius: 16px 16px 0 0 !important;
                border-right: none !important;
                border-bottom: 1px solid rgba(56, 189, 248, 0.2) !important;
                min-height: 380px !important;
            }
            .login-right-content {
                padding: 30px 22px !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

