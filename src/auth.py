"""
Authentication helper module for MPLAD-Insight.

Validates user credentials against hashed passwords stored in Streamlit Secrets
([auth.users]) using constant-time comparison and fails closed when secrets are missing.
"""

from __future__ import annotations
import hashlib
import hmac
import os
from typing import Any, Dict, Tuple


_PBKDF2_PREFIX = "pbkdf2_sha256"
_DEFAULT_ITERATIONS = 260_000
_MIN_ITERATIONS = 100_000
# Dummy PBKDF2 hash used to keep failed-lookup timing uniform without exposing usernames.
_DUMMY_HASH = (
    "pbkdf2_sha256$260000$"
    "00000000000000000000000000000000$"
    "0000000000000000000000000000000000000000000000000000000000000000"
)


def hash_password(
    password: str,
    iterations: int = _DEFAULT_ITERATIONS,
    salt: bytes | None = None,
) -> str:
    """Generates a salted PBKDF2-HMAC-SHA256 hash string suitable for Streamlit Secrets."""
    if not isinstance(password, str) or password == "":
        raise ValueError("Password must be a non-empty string.")
    if iterations < 100_000:
        raise ValueError("PBKDF2 iteration count must be at least 100,000.")
    salt_bytes = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, iterations)
    return f"{_PBKDF2_PREFIX}${iterations}${salt_bytes.hex()}${digest.hex()}"


def verify_password_hash(password: str, stored_hash: str) -> bool:
    """
    Verifies a plaintext password strictly against a salted PBKDF2-HMAC-SHA256 hash:
      - pbkdf2_sha256$<iterations>$<salt_hex>$<digest_hex> (iterations >= 100,000)
    Plaintext strings and weak SHA-256-only password hashes are always rejected.
    """
    if not isinstance(password, str) or password == "" or not isinstance(stored_hash, str):
        return False

    candidate = stored_hash.strip()
    if not candidate or not candidate.startswith(f"{_PBKDF2_PREFIX}$"):
        return False

    parts = candidate.split("$")
    if len(parts) != 4:
        return False
    _, iter_str, salt_hex, expected_hex = parts
    try:
        iterations = int(iter_str)
        salt_bytes = bytes.fromhex(salt_hex)
        expected_bytes = bytes.fromhex(expected_hex)
    except ValueError:
        return False
    if iterations < _MIN_ITERATIONS or not salt_bytes or not expected_bytes:
        return False
    actual_bytes = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, iterations)
    return hmac.compare_digest(actual_bytes, expected_bytes)


def load_configured_users(secrets_mapping: Any = None) -> Dict[str, str]:
    """
    Safely loads [auth.users] mapping from Streamlit Secrets (or injected mapping).
    Returns an empty dict when secrets are missing or unconfigured.
    """
    source = secrets_mapping
    if source is None:
        try:
            import streamlit as st
            source = st.secrets
        except Exception:
            return {}

    try:
        auth_section = source.get("auth") if hasattr(source, "get") else source["auth"]
    except Exception:
        return {}

    if auth_section is None:
        return {}

    try:
        raw_users = auth_section.get("users") if hasattr(auth_section, "get") else auth_section["users"]
    except Exception:
        return {}

    if raw_users is None:
        return {}

    users: Dict[str, str] = {}
    try:
        items = raw_users.items()
    except Exception:
        return {}

    for raw_user, raw_hash in items:
        uname = str(raw_user).strip()
        uhash = str(raw_hash).strip() if raw_hash is not None else ""
        if uname and uhash:
            users[uname] = uhash
    return users


def is_auth_configured(secrets_mapping: Any = None) -> bool:
    """Returns True only when at least one user hash is configured in Streamlit Secrets."""
    return len(load_configured_users(secrets_mapping)) > 0


def authenticate_user(
    username: str,
    password: str,
    secrets_mapping: Any = None,
) -> Tuple[bool, str]:
    """
    Authenticates username & password against configured Streamlit Secrets hashes.
    Fails closed when inputs are empty or secrets are missing.
    Returns (is_authenticated, normalized_username_or_error_message).
    """
    clean_user = username.strip() if isinstance(username, str) else ""
    if not clean_user or not isinstance(password, str) or password == "":
        return False, "Please enter both username and password."

    users = load_configured_users(secrets_mapping)
    if not users:
        return (
            False,
            "Authentication is unavailable: Streamlit Secrets ([auth.users]) are not configured.",
        )

    matched_hash = None
    for configured_user, configured_hash in users.items():
        if hmac.compare_digest(clean_user.encode("utf-8"), configured_user.encode("utf-8")):
            matched_hash = configured_hash

    if matched_hash is None:
        verify_password_hash(password, _DUMMY_HASH)
        return False, "Invalid username or password."

    if verify_password_hash(password, matched_hash):
        return True, clean_user

    return False, "Invalid username or password."
