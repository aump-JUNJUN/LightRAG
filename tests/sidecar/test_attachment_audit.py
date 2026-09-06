"""Tests for opt-in attachment audit JSONL (collect + declare stages)."""

from __future__ import annotations

import json

import pytest

from lightrag.sidecar.attachment_audit import (
    ATTACHMENT_AUDIT_CORRELATION_KEY,
    AUDIT_ATTACH_FILENAME,
    AUDIT_COLLECT_FILENAME,
    AUDIT_OFF_COLLECT_FILENAME,
    AUDIT_DECLARE_FILENAME,
    FIGURE_CHUNK_SOURCE,
    TEXT_CHUNK_SOURCE,
    audit_index_figures_collect,
    audit_off_collect_retrieval,
    classify_present_drawings_tag,
    collect_figure_source_attribution,
    collect_pass_attribution,
    is_attachment_audit_enabled,
    resolve_attachment_audit_attach_log_path,
    resolve_attachment_audit_collect_log_path,
    resolve_attachment_audit_off_collect_log_path,
    resolve_attachment_audit_declare_log_path,
)
from lightrag.sidecar.query_attachments import (
    apply_present_drawings_to_raw_data,
    enrich_raw_data_attachments,
)
from tests.sidecar.conftest_query_attachments import FakeFullDocs, GB_T_DOC_ID, GB_T_IM_ID_0002

_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"
_IM_0002 = GB_T_IM_ID_0002
_CHUNK_PROSE = f"{GB_T_DOC_ID}-chunk-prose"
_CHUNK_MM = f"{GB_T_DOC_ID}-mm-drawing-000"

_BLOCK_SIDECAR = {
    "type": "block",
    "id": "block-1",
    "refs": [{"type": "block", "id": "block-1"}],
}
_DRAWING_SIDECAR = {
    "type": "drawing",
    "id": _IM_0002,
    "refs": [{"type": "drawing", "id": _IM_0002}],
}


@pytest.fixture
def audit_log_paths(tmp_path, monkeypatch):
    """Point collect/declare/off-collect/attach audit logs at temp files for isolated tests."""
    audit_dir = tmp_path / "audit"
    collect_path = audit_dir / AUDIT_COLLECT_FILENAME
    declare_path = audit_dir / AUDIT_DECLARE_FILENAME
    off_collect_path = audit_dir / AUDIT_OFF_COLLECT_FILENAME
    attach_path = audit_dir / AUDIT_ATTACH_FILENAME
    monkeypatch.setenv("ATTACHMENT_AUDIT_ENABLED", "true")
    monkeypatch.setenv("ATTACHMENT_AUDIT_COLLECT_LOG", str(collect_path))
    monkeypatch.setenv("ATTACHMENT_AUDIT_DECLARE_LOG", str(declare_path))
    monkeypatch.setenv("ATTACHMENT_AUDIT_OFF_COLLECT_LOG", str(off_collect_path))
    monkeypatch.setenv("ATTACHMENT_AUDIT_ATTACH_LOG", str(attach_path))
    return collect_path, declare_path, off_collect_path, attach_path


class TestClassifyPresentDrawingsTag:
    def test_missing(self):
        present, status, inner = classify_present_drawings_tag("Answer only.")
        assert present is False
        assert status == "missing"
        assert inner is None

    def test_empty(self):
        present, status, inner = classify_present_drawings_tag(
            "Answer.\n<present_drawings></present_drawings>"
        )
        assert present is True
        assert status == "empty"
        assert inner == ""

    def test_declared(self):
        present, status, inner = classify_present_drawings_tag(
            f"Answer.\n<present_drawings>{_IM_0001},im-bad</present_drawings>"
        )
        assert present is True
        assert status == "declared"


class TestCollectFigureSourceAttribution:
    def test_sidecar_only_is_figure_chunk(self):
        raw = {
            "data": {
                "chunks": [{"chunk_id": _CHUNK_MM, "content": "[Image Name] diagram"}],
                "entities": [{"entity_name": _IM_0002, "entity_type": "drawing"}],
            }
        }
        records = {_CHUNK_MM: {"sidecar": _DRAWING_SIDECAR}}
        figure_chunk, text_chunk, attr = collect_figure_source_attribution(
            raw, records
        )

        # Entity must not appear as its own source (no Pass 2).
        assert figure_chunk == {_IM_0002}
        assert text_chunk == set()
        assert attr[_IM_0002] == [FIGURE_CHUNK_SOURCE]

    def test_content_tag_is_text_chunk(self):
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_PROSE,
                        "content": f'<drawing id="{_IM_0001}"/>',
                    }
                ],
                "entities": [],
            }
        }
        figure_chunk, text_chunk, attr = collect_figure_source_attribution(raw, {})
        assert figure_chunk == set()
        assert text_chunk == {_IM_0001}
        assert attr[_IM_0001] == [TEXT_CHUNK_SOURCE]

    def test_deprecated_alias_maps_legacy_p_tags(self):
        raw = {
            "data": {
                "chunks": [{"chunk_id": _CHUNK_MM, "content": ""}],
                "entities": [],
            }
        }
        records = {_CHUNK_MM: {"sidecar": _DRAWING_SIDECAR}}
        pass1, pass2, pass3, attr = collect_pass_attribution(raw, records)
        assert pass1 == set()
        assert pass2 == set()
        assert pass3 == {_IM_0002}
        assert attr[_IM_0002] == ["P3"]


class TestAttachmentAuditPaths:
    def test_disabled_by_default(self, monkeypatch):
        monkeypatch.delenv("ATTACHMENT_AUDIT_ENABLED", raising=False)
        monkeypatch.delenv("ATTACHMENT_AUDIT_COLLECT_LOG", raising=False)
        monkeypatch.delenv("ATTACHMENT_AUDIT_DECLARE_LOG", raising=False)
        assert not is_attachment_audit_enabled()
        assert resolve_attachment_audit_collect_log_path() is None
        assert resolve_attachment_audit_declare_log_path() is None

    def test_off_collect_and_attach_paths(self, monkeypatch, tmp_path):
        off_collect = tmp_path / "off_collect.jsonl"
        attach = tmp_path / "attach.jsonl"
        monkeypatch.setenv("ATTACHMENT_AUDIT_ENABLED", "true")
        monkeypatch.setenv("ATTACHMENT_AUDIT_OFF_COLLECT_LOG", str(off_collect))
        monkeypatch.setenv("ATTACHMENT_AUDIT_ATTACH_LOG", str(attach))
        assert resolve_attachment_audit_off_collect_log_path() == off_collect
        assert resolve_attachment_audit_attach_log_path() == attach

    def test_scheme_b_default_filenames(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ATTACHMENT_AUDIT_ENABLED", "true")
        monkeypatch.setenv("WORKING_DIR", str(tmp_path / "corpus"))
        monkeypatch.delenv("ATTACHMENT_AUDIT_COLLECT_LOG", raising=False)
        monkeypatch.delenv("ATTACHMENT_AUDIT_DECLARE_LOG", raising=False)
        monkeypatch.delenv("ATTACHMENT_AUDIT_OFF_COLLECT_LOG", raising=False)
        monkeypatch.delenv("ATTACHMENT_AUDIT_ATTACH_LOG", raising=False)

        assert resolve_attachment_audit_collect_log_path() == (
            tmp_path / "corpus" / "audit" / AUDIT_COLLECT_FILENAME
        )
        assert resolve_attachment_audit_declare_log_path() == (
            tmp_path / "corpus" / "audit" / AUDIT_DECLARE_FILENAME
        )
        assert resolve_attachment_audit_off_collect_log_path() == (
            tmp_path / "corpus" / "audit" / AUDIT_OFF_COLLECT_FILENAME
        )
        assert resolve_attachment_audit_attach_log_path() == (
            tmp_path / "corpus" / "audit" / AUDIT_ATTACH_FILENAME
        )

    def test_explicit_log_paths(self, monkeypatch, tmp_path):
        collect = tmp_path / "custom_collect.jsonl"
        declare = tmp_path / "custom_declare.jsonl"
        monkeypatch.setenv("ATTACHMENT_AUDIT_ENABLED", "true")
        monkeypatch.setenv("ATTACHMENT_AUDIT_COLLECT_LOG", str(collect))
        monkeypatch.setenv("ATTACHMENT_AUDIT_DECLARE_LOG", str(declare))
        assert resolve_attachment_audit_collect_log_path() == collect
        assert resolve_attachment_audit_declare_log_path() == declare


_LEGACY_COLLECT_KEYS = frozenset(
    {
        "pass1_ids",
        "pass2_ids",
        "pass3_ids",
        "pass_attribution",
        "ordered_ids",
        "ordered_ids_top_k",
        "whitelist",
        "whitelist_n",
        "candidates_n",
        "candidate_top_k",
    }
)


def _assert_abc_collect_schema(record: dict) -> None:
    assert record["event"] == "collect"
    assert "collected_im_ids" in record
    assert "candidate_im_ids" in record
    assert "candidate_n" in record
    assert "figure_label_index" in record
    assert "figure_chunk" in record
    assert "text_chunk" in record
    assert "figure_attribution" in record
    assert isinstance(record.get("query"), str) and record["query"].strip()
    assert not _LEGACY_COLLECT_KEYS.intersection(record)


_LEGACY_DECLARE_KEYS = frozenset(
    {
        "whitelist",
        "whitelist_n",
        "declared_parsed_n",
        "declared_filtered_n",
    }
)


def _assert_abc_declare_schema(record: dict) -> None:
    assert record["event"] == "declare"
    assert "declared_labels" in record
    assert "declared_parsed" in record
    assert "declared_filtered" in record
    assert "candidate_n" in record
    assert not _LEGACY_DECLARE_KEYS.intersection(record)


@pytest.mark.asyncio
class TestAttachmentAuditCollectLog:
    async def test_index_collect_writes_abc_fields(self, audit_log_paths, monkeypatch):
        collect_path, declare_path, off_collect_path, attach_path = audit_log_paths
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "llm_select")
        raw = {
            "metadata": {"query": "index audit?"},
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_PROSE,
                        "content": f'<drawing id="{_IM_0001}"/>',
                    },
                    {
                        "chunk_id": f"{_CHUNK_PROSE}-2",
                        "content": f'<drawing id="{_IM_0002}"/>',
                    },
                ],
            },
        }
        await audit_index_figures_collect(
            raw,
            None,
            whitelist={_IM_0001, _IM_0002},
            figure_label_index={"a": _IM_0001, "b": _IM_0002},
            query="index audit?",
        )
        assert collect_path.is_file()
        assert not declare_path.exists()
        assert not off_collect_path.exists()
        assert not attach_path.exists()
        record = json.loads(collect_path.read_text(encoding="utf-8").strip())
        _assert_abc_collect_schema(record)
        assert record["query"] == "index audit?"
        assert record["collected_im_ids"] == [_IM_0001, _IM_0002]
        assert record["candidate_im_ids"] == sorted([_IM_0001, _IM_0002])
        assert record["candidate_n"] == 2
        assert record["figure_label_index"] == {"a": _IM_0001, "b": _IM_0002}
        # Content tags only → text_chunk; no sidecar records in this fixture.
        assert record["figure_chunk"] == []
        assert record["text_chunk"] == sorted([_IM_0001, _IM_0002])
        assert record["figure_attribution"][_IM_0001] == [TEXT_CHUNK_SOURCE]
        assert record["figure_attribution"][_IM_0002] == [TEXT_CHUNK_SOURCE]

    async def test_off_mode_skips_llm_select_collect(
        self, audit_log_paths, monkeypatch
    ):
        """off queries must not write llm_select_figure_collect.jsonl."""
        collect_path, _, _, _ = audit_log_paths
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "off")
        raw = {
            "metadata": {"query": "off should not pollute"},
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_PROSE,
                        "content": f'<drawing id="{_IM_0002}"/>',
                    }
                ],
            },
        }
        await audit_index_figures_collect(
            raw,
            None,
            whitelist={_IM_0002},
            figure_label_index={"a": _IM_0002},
            query="off should not pollute",
        )
        assert not collect_path.exists()

    async def test_index_collect_swallows_storage_errors(
        self, audit_log_paths, monkeypatch
    ):
        """Audit KV failures must not raise into the query path."""
        collect_path, _, _, _ = audit_log_paths
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "llm_select")

        class _BoomChunks:
            async def get_by_ids(self, _ids):
                raise RuntimeError("simulated storage failure")

        raw = {
            "metadata": {"query": "boom?"},
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_PROSE,
                        "content": f'<drawing id="{_IM_0001}"/>',
                    }
                ],
            },
        }
        await audit_index_figures_collect(
            raw,
            _BoomChunks(),
            whitelist={_IM_0001},
            figure_label_index={"a": _IM_0001},
            query="boom?",
        )
        assert not collect_path.exists()


class TestAttachmentAuditDeclareLog:
    def test_apply_writes_declare_event(self, audit_log_paths, monkeypatch):
        collect_path, declare_path, off_collect_path, attach_path = audit_log_paths
        monkeypatch.setenv("ATTACHMENT_AUDIT_RUN_LABEL", "deepseek")
        monkeypatch.setenv("QUERY_LLM_MODEL", "deepseek-chat")
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "llm_select")
        monkeypatch.setenv("ATTACHMENT_AUDIT_LLM_TAIL", "120")

        raw = {
            "metadata": {
                ATTACHMENT_AUDIT_CORRELATION_KEY: "fixed-correlation-id",
                "drawing_candidate_whitelist": [_IM_0001, _IM_0002],
                "query": "test query?",
            }
        }
        apply_present_drawings_to_raw_data(
            raw,
            (
                "Answer.\n<present_drawings>\n"
                f"- [a] {_IM_0001}\n"
                "bad-id\n"
                "</present_drawings>"
            ),
            whitelist={_IM_0001, _IM_0002},
        )

        assert declare_path.is_file()
        assert not collect_path.exists()
        assert not off_collect_path.exists()
        assert not attach_path.exists()
        record = json.loads(declare_path.read_text(encoding="utf-8").strip())
        _assert_abc_declare_schema(record)
        assert record["correlation_id"] == "fixed-correlation-id"
        assert record["query"] == "test query?"
        assert record["tag_status"] == "declared"
        assert record["declared_labels"] == ["a"]
        assert record["declared_parsed"] == [_IM_0001]
        assert record["declared_filtered"] == [_IM_0001]
        assert record["candidate_n"] == 2

    def test_missing_tag_logged(self, audit_log_paths):
        _, declare_path, _, _ = audit_log_paths
        raw = {"metadata": {"drawing_candidate_whitelist": [_IM_0001]}}
        apply_present_drawings_to_raw_data(
            raw,
            "Answer without tag.",
            whitelist={_IM_0001},
        )

        record = json.loads(declare_path.read_text(encoding="utf-8").strip())
        _assert_abc_declare_schema(record)
        assert record["tag_present"] is False
        assert record["tag_status"] == "missing"
        assert record["declared_labels"] == []
        assert record["candidate_n"] == 1

    @pytest.mark.asyncio
    async def test_collect_then_declare_share_correlation_id(
        self, audit_log_paths, monkeypatch
    ):
        collect_path, declare_path, off_collect_path, attach_path = audit_log_paths
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "llm_select")
        raw = {
            "metadata": {"query": "linked query?"},
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_PROSE,
                        "content": f'<drawing id="{_IM_0002}"/>',
                    }
                ],
            },
        }
        await audit_index_figures_collect(
            raw,
            None,
            whitelist={_IM_0002},
            figure_label_index={"a": _IM_0002},
            query="linked query?",
        )
        apply_present_drawings_to_raw_data(
            raw,
            (
                "Answer.\n<present_drawings>\n"
                f"- [a] {_IM_0002}\n"
                "</present_drawings>"
            ),
            whitelist={_IM_0002},
        )

        collect_row = json.loads(collect_path.read_text(encoding="utf-8").strip())
        declare_row = json.loads(declare_path.read_text(encoding="utf-8").strip())
        assert collect_row["correlation_id"] == declare_row["correlation_id"]
        assert collect_row["query"] == declare_row["query"] == "linked query?"
        _assert_abc_collect_schema(collect_row)
        _assert_abc_declare_schema(declare_row)
        assert declare_row["declared_labels"] == ["a"]
        assert declare_row["candidate_n"] == 1


@pytest.mark.asyncio
class TestAttachmentAuditOffCollectAndAttach:
    async def test_off_enrich_writes_off_collect_and_attach(
        self, audit_log_paths, gb_t_sidecar_uri, monkeypatch
    ):
        collect_path, declare_path, off_collect_path, attach_path = audit_log_paths
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "off")

        raw = {
            "metadata": {"query": "off mode golden?"},
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_PROSE,
                        "content": f'<drawing id="{_IM_0002}"/>',
                        "file_path": "x.md",
                    }
                ],
                "entities": [],
            },
        }
        await enrich_raw_data_attachments(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
        )

        assert not collect_path.exists()
        assert not declare_path.exists()
        assert off_collect_path.is_file()
        assert attach_path.is_file()

        off_row = json.loads(off_collect_path.read_text(encoding="utf-8").strip())
        attach_row = json.loads(attach_path.read_text(encoding="utf-8").strip())
        assert off_row["event"] == "collect"
        assert off_row["present_mode"] == "off"
        assert off_row["collected_ids"] == [_IM_0002]
        assert attach_row["event"] == "attach"
        assert attach_row["present_mode"] == "off"
        assert attach_row["input_im_ids"] == [_IM_0002]
        assert attach_row["attachment_im_ids"] == [_IM_0002]
        assert attach_row["dropped_ids"] == []
        assert off_row["correlation_id"] == attach_row["correlation_id"]

    async def test_llm_select_subset_attach_audit(
        self, audit_log_paths, gb_t_sidecar_uri, monkeypatch
    ):
        _, declare_path, off_collect_path, attach_path = audit_log_paths
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "llm_select")

        raw = {
            "metadata": {"query": "subset attach?"},
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_PROSE,
                        "content": f'<drawing id="{_IM_0002}"/>',
                    },
                    {
                        "chunk_id": f"{_CHUNK_PROSE}-2",
                        "content": f'<drawing id="{_IM_0001}"/>',
                    },
                ],
                "entities": [],
            },
        }
        await enrich_raw_data_attachments(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
            include_im_ids={_IM_0002},
        )

        assert not off_collect_path.exists()
        assert attach_path.is_file()
        attach_row = json.loads(attach_path.read_text(encoding="utf-8").strip())
        assert attach_row["present_mode"] == "llm_select"
        assert attach_row["input_im_ids"] == [_IM_0002]
        assert attach_row["attachment_im_ids"] == [_IM_0002]
        assert not declare_path.exists()

    async def test_off_collect_direct_helper(self, audit_log_paths, monkeypatch):
        _, _, off_collect_path, _ = audit_log_paths
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "off")
        raw = {
            "metadata": {"query": "direct off collect"},
            "data": {
                "chunks": [{"chunk_id": _CHUNK_PROSE, "content": ""}],
                "entities": [{"entity_name": _IM_0002, "entity_type": "drawing"}],
            },
        }
        await audit_off_collect_retrieval(
            raw,
            {},
            collected_ids={_IM_0002},
        )
        row = json.loads(off_collect_path.read_text(encoding="utf-8").strip())
        assert row["collected_ids"] == [_IM_0002]
        assert row["figure_chunk"] == []
        assert row["text_chunk"] == []
        assert "pass2_ids" not in row
