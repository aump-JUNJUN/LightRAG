"""Tests for abc scheme ``index_figures_on_chunks`` (P3→P1, a/b/c labels)."""

from __future__ import annotations

import pytest

from lightrag.sidecar.query_attachments import (
    NO_FIGURES_LIST_PLACEHOLDER,
    collect_im_ids_from_chunk_p3_then_p1,
    format_figure_list_str,
    format_figure_reference_lines,
    index_figures_on_chunks,
)
from tests.sidecar.conftest_query_attachments import (
    FakeFullDocs,
    GB_T_DOC_ID,
    GB_T_IM_ID_0002,
    GB_T_IM_0002_TITLE,
    gb_t_sidecar_uri,
)

_IM_A = "im-116da71bde652ed78cf28934d0712aa6-0001"
_IM_B = GB_T_IM_ID_0002


@pytest.mark.offline
class TestCollectP3ThenP1:
    def test_pass3_before_pass1(self):
        chunk = {
            "content": f'See <drawing id="{_IM_A}"/> detail.',
            "chunk_id": "doc-116da71bde652ed78cf28934d0712aa6-chunk-001",
        }
        record = {
            "sidecar": {
                "type": "drawing",
                "id": _IM_B,
                "refs": [{"type": "drawing", "id": _IM_B}],
            }
        }
        assert collect_im_ids_from_chunk_p3_then_p1(chunk, record) == [_IM_B, _IM_A]

    def test_empty_chunk(self):
        assert collect_im_ids_from_chunk_p3_then_p1({"content": "text"}, None) == []


@pytest.mark.offline
class TestFormatFigureStrings:
    def test_with_and_without_title(self):
        index = {"a": _IM_A, "b": _IM_B}
        titles = {_IM_A: None, _IM_B: GB_T_IM_0002_TITLE}
        assert format_figure_list_str(index, titles) == (
            f"[a] {_IM_A}\n[b] {_IM_B} | {GB_T_IM_0002_TITLE}"
        )
        assert format_figure_reference_lines(index, titles) == [
            f"- [a] {_IM_A}",
            f"- [b] {_IM_B} | {GB_T_IM_0002_TITLE}",
        ]

    def test_empty_index_placeholder(self):
        assert format_figure_list_str({}, {}) == NO_FIGURES_LIST_PLACEHOLDER


@pytest.mark.offline
class TestIndexFiguresOnChunks:
    @pytest.mark.asyncio
    async def test_index_assigns_labels_and_figure_ids(self, gb_t_sidecar_uri):
        chunks = [
            {
                "reference_id": "1",
                "content": f'Figure <drawing id="{_IM_A}"/> here.',
                "chunk_id": "doc-116da71bde652ed78cf28934d0712aa6-chunk-010",
                "file_path": "gb_t.md",
            },
            {
                "reference_id": "2",
                "content": "No figures in this chunk.",
                "chunk_id": "doc-116da71bde652ed78cf28934d0712aa6-chunk-011",
                "file_path": "gb_t.md",
            },
            {
                "reference_id": "1",
                "content": f'Also cites <drawing id="{_IM_B}"/>.',
                "chunk_id": "doc-116da71bde652ed78cf28934d0712aa6-chunk-012",
                "file_path": "gb_t.md",
            },
        ]
        result = await index_figures_on_chunks(
            chunks,
            text_chunks_db=None,
            full_docs_db=FakeFullDocs(gb_t_sidecar_uri),
        )
        assert len(result.whitelist) >= 2
        assert result.chunks[0]["figure_ids"]
        assert result.chunks[1]["figure_ids"] == []
        labels_a = result.chunks[0]["figure_ids"][0]
        labels_b = result.chunks[2]["figure_ids"][0]
        assert result.figure_label_index[labels_a] == _IM_A
        assert result.figure_label_index[labels_b] == _IM_B
        assert _IM_B in result.figure_list_str
        assert any(_IM_B in line for line in result.figure_reference_lines)

    @pytest.mark.asyncio
    async def test_no_full_docs_empty_whitelist(self):
        chunks = [
            {
                "reference_id": "1",
                "content": f'<drawing id="{_IM_A}"/>',
                "chunk_id": "x",
            }
        ]
        result = await index_figures_on_chunks(chunks, None, None)
        assert result.whitelist == set()
        assert result.chunks[0]["figure_ids"] == []
        assert result.figure_list_str == NO_FIGURES_LIST_PLACEHOLDER
