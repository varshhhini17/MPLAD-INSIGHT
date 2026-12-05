"""Streamlit AppTest smoke checks for all Phase 2 updated pages."""

from __future__ import annotations
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.auth import hash_password

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(PROJECT_ROOT / "src" / "app.py")
PAGES_DIR = PROJECT_ROOT / "src" / "pages"


def test_dashboard_login_metrics_and_charts():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.secrets["auth"] = {"users": {"audit_user": hash_password("TestAudit#2026")}}
    at.run()
    assert not at.session_state.get("authenticated", False)

    at.text_input(key="demo_login_user").set_value("audit_user")
    at.text_input(key="demo_login_pwd").set_value("TestAudit#2026")
    at.button(key="btn_login").click().run()
    assert at.session_state["authenticated"] is True
    assert at.session_state["username"] == "audit_user"
    assert len(at.exception) == 0

    rendered_md = "\n".join(m.value for m in at.markdown)
    # Confirm removal of hardcoded deltas, expenditure card, and UP fallback
    assert "2.5%" not in rendered_md
    assert "3.1%" not in rendered_md
    assert "Total Expenditure" not in rendered_md
    assert "Uttar Pradesh" not in rendered_md
    assert "Unique Flagged Records" in rendered_md
    assert "synthetic_demo.csv" in rendered_md
    assert ">nan<" not in rendered_md.lower()


def test_all_subpages_render_cleanly_with_pipeline_state():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.secrets["auth"] = {"users": {"audit_user": hash_password("TestAudit#2026")}}
    at.run()
    at.text_input(key="demo_login_user").set_value("audit_user")
    at.text_input(key="demo_login_pwd").set_value("TestAudit#2026")
    at.button(key="btn_login").click().run()
    assert len(at.exception) == 0

    page_names = [
        "1_Project_Records.py",
        "2_Cost_Analysis.py",
        "3_Duplicate_Detection.py",
        "4_Timeline_Analysis.py",
        "5_AI_Anomaly_Explorer.py",
        "6_Reports_Export.py",
    ]
    for page_name in page_names:
        page_path = str(PAGES_DIR / page_name)
        ap = AppTest.from_file(page_path, default_timeout=15)
        for key, val in at.session_state.items():
            ap.session_state[key] = val
        ap.run()
        assert len(ap.exception) == 0, f"{page_name} raised: {[e.message for e in ap.exception]}"

        page_md = "\n".join(m.value for m in ap.markdown)
        assert "synthetic_demo.csv" in page_md
        assert ">nan<" not in page_md.lower()
        if page_name == "3_Duplicate_Detection.py":
            assert "confidence" not in page_md.lower()
            assert "heuristic match score" in page_md.lower()


def test_readiness_warning_shown_when_required_fields_missing():
    cost_page_path = str(PAGES_DIR / "2_Cost_Analysis.py")
    ap = AppTest.from_file(cost_page_path, default_timeout=15)
    ap.session_state["authenticated"] = True
    ap.session_state["df"] = pd.DataFrame(
        {"project_id": ["P1"], "work_name": ["Road"], "is_cost_anomaly": [False], "has_any_flag": [False]}
    )
    ap.session_state["qa"] = {
        "is_ready_for_o1": False,
        "is_ready_for_o2": True,
        "is_ready_for_o3": False,
        "is_ready_for_o4": False,
    }
    ap.session_state["model_meta"] = {"status": "DISABLED", "message": "Sample size below threshold"}
    ap.session_state["meta"] = {
        "file_name": "partial_upload.csv",
        "source_name": "Uploaded CSV",
        "is_synthetic": False,
    }
    ap.run()
    assert len(ap.exception) == 0
    assert len(ap.warning) >= 1
