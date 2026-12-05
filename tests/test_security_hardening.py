"""Phase 6 security regression tests for MPLAD-Insight."""

from __future__ import annotations
import io
import tomllib
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.auth import hash_password, verify_password_hash, authenticate_user, is_auth_configured
from src.data_loader import load_csv_data, DataIngestionError, MAX_UPLOAD_BYTES
from src.reporting import sanitize_csv_cell, prepare_export_dataset, generate_audit_summary_report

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
    at.secrets["auth"] = {"users": {"audit_user": hash_password("TestAudit#2026")}}
    at.run()
    assert not at.session_state.get("authenticated", False)

    at.text_input(key="demo_login_user").set_value("audit_user")
    at.text_input(key="demo_login_pwd").set_value("TestAudit#2026")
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


def test_authentication_unit_rules_and_plaintext_rejection():
    import hashlib
    hashed = hash_password("StrongPass#2026")
    raw_sha = hashlib.sha256(b"WeakPass").hexdigest()
    prefixed_sha = f"sha256${raw_sha}"
    salted_sha = f"sha256$salt123${hashlib.sha256(b'salt123WeakPass').hexdigest()}"
    low_iter_pbkdf2 = f"pbkdf2_sha256$1000$00112233445566778899aabbccddeeff${hashlib.pbkdf2_hmac('sha256', b'WeakPass', bytes.fromhex('00112233445566778899aabbccddeeff'), 1000).hex()}"

    secrets_map = {
        "auth": {
            "users": {
                "auditor": hashed,
                "bad_plain_user": "PlaintextNotAllowed",
                "weak_sha_raw": raw_sha,
                "weak_sha_pref": prefixed_sha,
                "weak_sha_salted": salted_sha,
                "weak_pbkdf2": low_iter_pbkdf2,
            }
        }
    }

    assert is_auth_configured(secrets_map) is True
    assert is_auth_configured({}) is False
    assert verify_password_hash("StrongPass#2026", hashed) is True
    assert verify_password_hash("wrong", hashed) is False
    assert verify_password_hash("PlaintextNotAllowed", "PlaintextNotAllowed") is False
    assert verify_password_hash("WeakPass", raw_sha) is False
    assert verify_password_hash("WeakPass", prefixed_sha) is False
    assert verify_password_hash("WeakPass", salted_sha) is False
    assert verify_password_hash("WeakPass", low_iter_pbkdf2) is False

    # Empty credentials rejected
    ok_empty_u, _ = authenticate_user("   ", "StrongPass#2026", secrets_map)
    ok_empty_p, _ = authenticate_user("auditor", "", secrets_map)
    assert ok_empty_u is False
    assert ok_empty_p is False

    # Incorrect credentials, weak hashes & missing secrets fail closed
    ok_wrong, msg_wrong = authenticate_user("auditor", "WrongPass", secrets_map)
    ok_plain, _ = authenticate_user("bad_plain_user", "PlaintextNotAllowed", secrets_map)
    ok_weak1, _ = authenticate_user("weak_sha_raw", "WeakPass", secrets_map)
    ok_weak2, _ = authenticate_user("weak_sha_salted", "WeakPass", secrets_map)
    ok_weak3, _ = authenticate_user("weak_pbkdf2", "WeakPass", secrets_map)
    ok_missing, msg_missing = authenticate_user("auditor", "StrongPass#2026", {})
    assert ok_wrong is False and "Invalid username or password" in msg_wrong
    assert ok_plain is False
    assert ok_weak1 is False and ok_weak2 is False and ok_weak3 is False
    assert ok_missing is False and "not configured" in msg_missing

    # Valid credential succeeds
    ok_good, user_out = authenticate_user(" auditor ", "StrongPass#2026", secrets_map)
    assert ok_good is True
    assert user_out == "auditor"


def test_login_ui_fails_closed_without_secrets_and_no_demo_admin_bypass():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.secrets["auth"] = {}
    at.run()
    assert len(at.exception) == 0
    assert not at.session_state.get("authenticated", False)
    # Unrestricted Demo Admin button must not exist
    assert all(b.key != "btn_admin_login" for b in at.button)
    assert len(at.warning) >= 1

    # Attempt empty login & arbitrary login -> blocked with error
    at.button(key="btn_login").click().run()
    assert not at.session_state.get("authenticated", False)
    assert len(at.error) >= 1

    at.text_input(key="demo_login_user").set_value("admin")
    at.text_input(key="demo_login_pwd").set_value("admin")
    at.button(key="btn_login").click().run()
    assert not at.session_state.get("authenticated", False)
    assert any("not configured" in e.value for e in at.error)

    login_md = "\n".join(m.value for m in at.markdown).lower()
    assert "not an official government portal" in login_md
    assert "do not prove fraud or corruption" in login_md


def test_academic_disclaimers_and_upload_csv_template():
    # Dashboard footer disclaimer + sidebar CSV template button in Upload Custom CSV mode
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.secrets["auth"] = {"users": {"audit_user": hash_password("TestAudit#2026")}}
    at.session_state["authenticated"] = True
    at.session_state["username"] = "audit_user"
    at.session_state["data_source_mode"] = "Upload Custom CSV"
    at.run()
    assert len(at.exception) == 0

    dl_btns = at.get("download_button")
    assert any("CSV Template" in b.label for b in dl_btns)

    # Check footer disclaimer on authenticated dashboard
    at_bench = AppTest.from_file(APP_PATH, default_timeout=20)
    at_bench.session_state["authenticated"] = True
    at_bench.session_state["username"] = "audit_user"
    at_bench.run()
    dash_md = "\n".join(m.value for m in at_bench.markdown).lower()
    assert "not an official government portal" in dash_md

    # Check exported audit report disclaimer
    report_txt = " ".join(
        generate_audit_summary_report(
            summary_metrics={"total_records": 30, "total_flagged_records": 10, "flagged_percentage": 33.3, "multi_flag_records": 3},
            qa_report={},
            model_metadata={},
            source_name="SYNTHETIC_DEMO_BENCHMARK",
            is_synthetic=True,
        )
        .lower()
        .split()
    )
    assert "not an official government portal" in report_txt
    assert "proof of corruption, fraud" in report_txt
