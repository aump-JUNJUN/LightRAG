"""Layer 3: enrich_raw_data_attachments end-to-end (mocked full_docs)."""

from __future__ import annotations

import pytest

from lightrag.sidecar.query_attachments import (
    clear_drawings_index_cache,
    enrich_raw_data_attachments,
)
from tests.sidecar.conftest_query_attachments import (
    FakeFullDocs,
    GB_T_DOC_ID,
    GB_T_IM_ID_0002,
    GB_T_IM_0002_TITLE,
    GB_T_JPG_SUFFIX,
    assert_valid_attachment,
)

_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"


class FakeTextChunks:
    def __init__(self, records: dict[str, dict]):
        self._records = records

    async def get_by_ids(self, ids: list[str]):
        return [self._records[cid] for cid in ids if cid in self._records]


@pytest.fixture(autouse=True)
def _clear_drawings_cache():
    clear_drawings_index_cache()
    yield
    clear_drawings_index_cache()


@pytest.mark.offline
class TestEnrichRawDataAttachments:
    @pytest.mark.asyncio
    async def test_enrich_empty_raw_data(self, gb_t_sidecar_uri):
        raw = {}
        result = await enrich_raw_data_attachments(
            raw, None, FakeFullDocs(gb_t_sidecar_uri)
        )
        assert result == {}

    @pytest.mark.asyncio
    async def test_enrich_no_im_ids(self, gb_t_sidecar_uri):
        raw = {"data": {"entities": [], "chunks": [{"content": "no drawings"}]}}
        result = await enrich_raw_data_attachments(
            raw, None, FakeFullDocs(gb_t_sidecar_uri)
        )
        assert result["data"]["attachments"] == []

    @pytest.mark.asyncio
    async def test_enrich_golden_shape(self, gb_t_sidecar_uri):
        chunk_id = f"{GB_T_DOC_ID}-chunk-017"
        raw = {
            "data": {
                "entities": [],
                "chunks": [
                    {
                        "chunk_id": chunk_id,
                        "content": f'<drawing id="{GB_T_IM_ID_0002}" format="jpg"/>',
                        "file_path": "MinerU_markdown_GB_T_70.3-2023.md",
                    }
                ],
                "references": [{"reference_id": "1", "file_path": "x.md"}],
            }
        }
        text_chunks = FakeTextChunks(
            {
                chunk_id: {
                    "chunk_id": chunk_id,
                    "full_doc_id": GB_T_DOC_ID,
                    "content": raw["data"]["chunks"][0]["content"],
                }
            }
        )
        refs_before = list(raw["data"]["references"])

        result = await enrich_raw_data_attachments(
            raw,
            text_chunks,
            FakeFullDocs(gb_t_sidecar_uri),
        )

        attachments = result["data"]["attachments"]
        assert len(attachments) >= 1
        golden = next(a for a in attachments if a["im_id"] == GB_T_IM_ID_0002)
        assert_valid_attachment(golden)
        assert GB_T_JPG_SUFFIX in golden["path"]
        assert golden["title"] == GB_T_IM_0002_TITLE
        assert result["data"]["references"] == refs_before
        assert result["data"]["chunks"] == raw["data"]["chunks"]

    @pytest.mark.asyncio
    async def test_enrich_without_full_docs(self):
        raw = {
            "data": {
                "chunks": [
                    {"content": f'<drawing id="{_IM_0001}"/>', "chunk_id": "c1"}
                ]
            }
        }
        result = await enrich_raw_data_attachments(raw, None, None)
        assert result["data"]["attachments"] == []

    @pytest.mark.asyncio
    async def test_enrich_idempotent(self, gb_t_sidecar_uri):
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": f"{GB_T_DOC_ID}-chunk-1",
                        "content": f'<drawing id="{GB_T_IM_ID_0002}"/>',
                    }
                ]
            }
        }
        full_docs = FakeFullDocs(gb_t_sidecar_uri)
        first = await enrich_raw_data_attachments(raw, None, full_docs)
        second = await enrich_raw_data_attachments(first, None, full_docs)
        assert second["data"]["attachments"] == first["data"]["attachments"]
