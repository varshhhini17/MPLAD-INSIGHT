"""Phase 6 security regression tests for MPLAD-Insight."""

from __future__ import annotations
import io
import tomllib
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import load_csv_data, DataIngestionError, MAX_UPLOAD_BYTES
from src.reporting import sanitize_csv_cell, prepare_export_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(PROJECT_ROOT / "src" / "app.py")
PAGES_DIR = PROJECT_ROOT / "src" / "pages"


class _NamedBytesIO(io.BytesIO):
    def __init__(self, data: bytes, name: str) -> None:
        super().__init__(data)
        self.name = name


def test_streamlit_config_enables_cors_and_xsrf():
    cfg_path = PROJECT_ROOT / ".streamlit" / "config.toml"
    with open(cfg_path, "rb") as f:
        cfg = tomllib.load(f)
    assert cfg["server"]["enableCORS"] is True
    assert cfg["server"]["enableXsrfProtection"] is True


def test_html_escaping_prevents_xss_in_dashboard_and_records():
    xss_csv = (
        "project_id,work_name,district,project_type,expenditure,start_date,status\n"
        "P-XSS,<script>alert(1)</script>Road,<img src=x onerror=alert(2)>,Roads,10.0,2023-01-10,Completed\n"
    ).encode("utf-8")

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.session_state["authenticated"] = True
    at.session_state["username"] = "<b>EvilUser</b>"
    at.session_state["data_source_mode"] = "Upload Custom CSV"
    at.session_state["uploaded_csv_bytes"] = xss_csv
    at.session_state["uploaded_csv_name"] = "../../<script>bad.csv"
    at.run()

    assert len(at.exception) == 0
    dash_md = "\n".join(m.value for m in at.markdown)
    assert "<script>alert(1)</script>" not in dash_md
    assert "<b>EvilUser</b>" not in dash_md
    assert "&lt;b&gt;EvilUser&lt;/b&gt;" in dash_md

    p1 = AppTest.from_file(str(PAGES_DIR / "1_Project_Records.py"), default_timeout=20)
    for k, v in at.session_state.items():
        p1.session_state[k] = v
    p1.run()

    assert len(p1.exception) == 0
    p1_md = "\n".join(m.value for m in p1.markdown)
    assert "<script>alert(1)</script>" not in p1_md
    assert "<img src=x" not in p1_md
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in p1_md


def test_csv_formula_injection_sanitized_on_export():
    assert sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert sanitize_csv_cell("+HYPERLINK(\"http://example.com\")") == "'+HYPERLINK(\"http://example.com\")"
    assert sanitize_csv_cell("-1+1") == "'-1+1"
    assert sanitize_csv_cell("@SUM(1+1)") == "'@SUM(1+1)"
    assert sanitize_csv_cell("\t=1+1") == "'\t=1+1"
    assert sanitize_csv_cell(" =SUM(A1:A2)") == "' =SUM(A1:A2)"

    # Numeric negative values must not be altered
    assert sanitize_csv_cell("-107") == "-107"
    assert sanitize_csv_cell("-0.15") == "-0.15"
    assert sanitize_csv_cell(-107.0) == -107.0

    df = pd.DataFrame(
        {
            "project_id": ["P1", "P2"],
            "work_name": ["=1+1", "Normal Road"],
            "duration_days": [-107, 45],
            "has_any_flag": [True, False],
        }
    )
    exported = prepare_export_dataset(df)
    assert exported.loc[0, "work_name"] == "'=1+1"
    assert exported.loc[1, "work_name"] == "Normal Road"
    assert exported.loc[0, "duration_days"] == -107


def test_upload_validation_rejects_bad_extensions_oversized_and_strips_traversal():
    bad_ext = _NamedBytesIO(b"a,b\n1,2\n", "payload.exe")
    with pytest.raises(DataIngestionError, match="Unsupported file type"):
        load_csv_data(bad_ext)

    class _OversizedStream(io.BytesIO):
        name = "huge.csv"
        size = MAX_UPLOAD_BYTES + 1

    with pytest.raises(DataIngestionError, match="25 MB safety limit"):
        load_csv_data(_OversizedStream(b"project_id,work_name\n1,Road\n"))

    traversal = _NamedBytesIO(b"project_id,work_name,expenditure\n1,Road,5.0\n", "../../folder/clean_name.csv")
    _, _, meta = load_csv_data(traversal)
    assert meta["file_name"] == "clean_name.csv"


def test_signout_clears_session_state_and_blocks_subpages():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.session_state.get("authenticated", False)

    at.button(key="btn_login").click().run()
    assert at.session_state["authenticated"] is True
    assert "df" in at.session_state

    at.button(key="btn_signout").click().run()
    assert at.session_state["authenticated"] is False
    assert "df" not in at.session_state
    assert "username" not in at.session_state

    for page_name in (
        "1_Project_Records.py",
        "2_Cost_Analysis.py",
        "3_Duplicate_Detection.py",
        "4_Timeline_Analysis.py",
        "5_AI_Anomaly_Explorer.py",
        "6_Reports_Export.py",
    ):
        ap = AppTest.from_file(str(PAGES_DIR / page_name), default_timeout=15)
        ap.run()
        assert len(ap.exception) == 0
        assert len(ap.dataframe) == 0
        assert any("Dashboard to sign in" in info.value for info in ap.info)
