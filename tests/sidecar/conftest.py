"""Sidecar test fixtures."""

from __future__ import annotations

import pytest

pytest_plugins = ["tests.sidecar.conftest_query_attachments"]


@pytest.fixture(autouse=True)
def _disable_attachment_audit_unless_test_enables(monkeypatch, tmp_path):
    """Prevent sidecar tests from appending to the developer's WORKING_DIR audit logs.

    Tests that exercise audit opt in via ``audit_log_paths`` or by setting
    ``ATTACHMENT_AUDIT_ENABLED`` after this fixture runs.
    """
    monkeypatch.setenv("ATTACHMENT_AUDIT_ENABLED", "false")
    monkeypatch.setenv(
        "ATTACHMENT_AUDIT_COLLECT_LOG",
        str(tmp_path / "audit" / "llm_select_figure_collect.jsonl"),
    )
    monkeypatch.setenv(
        "ATTACHMENT_AUDIT_DECLARE_LOG",
        str(tmp_path / "audit" / "llm_select_figure_declare.jsonl"),
    )
    monkeypatch.setenv(
        "ATTACHMENT_AUDIT_OFF_COLLECT_LOG",
        str(tmp_path / "audit" / "off_figure_collect.jsonl"),
    )
    monkeypatch.setenv(
        "ATTACHMENT_AUDIT_ATTACH_LOG",
        str(tmp_path / "audit" / "figure_attach.jsonl"),
    )
