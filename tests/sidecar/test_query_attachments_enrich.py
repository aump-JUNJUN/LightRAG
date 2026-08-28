"""Layer 3: enrich_raw_data_attachments end-to-end (mocked full_docs).

PR-1 的 L3 层单测：把 L1 收集 + L2 解析串成 ``enrich_raw_data_attachments``，
在 ``raw_data["data"]["attachments"]`` 写入可返回给 API 的 attachment 列表。

覆盖范围：
- 空 raw_data / 无 im-id → 不破坏结构或返回空 attachments
- Golden：chunk 里一个 ``<drawing>`` → 完整 attachment 字段（path/title 等）
- 无 ``full_docs`` → 无法查 sidecar，降级为空列表
- 幂等：连续 enrich 两次结果一致

``FakeFullDocs`` 模拟 ``full_docs.get_by_id(doc_id) → sidecar_location``；
``FakeTextChunks`` 可选，模拟 ``text_chunks.get_by_ids`` 补 sidecar 元数据。
依赖 GB/T 70.3 parsed sidecar fixture（``gb_t_sidecar_uri``）。
"""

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
    """最小 ``text_chunks`` stub：按 chunk_id 返回持久化 chunk 记录（含 sidecar/full_doc_id）。"""

    def __init__(self, records: dict[str, dict]):
        self._records = records

    async def get_by_ids(self, ids: list[str]):
        return [self._records[cid] for cid in ids if cid in self._records]


@pytest.fixture(autouse=True)
def _clear_drawings_cache():
    """每个用例前后清空 drawings.json 进程内缓存，避免 L2 读盘结果污染其它测试。"""
    clear_drawings_index_cache()
    yield
    clear_drawings_index_cache()


@pytest.mark.offline
class TestEnrichRawDataAttachments:
    """``enrich_raw_data_attachments`` 端到端：L1 collect → L2 resolve → 写 attachments。"""

    @pytest.mark.asyncio
    async def test_enrich_empty_raw_data(self, gb_t_sidecar_uri):
        """边界：传入空 dict 时原样返回，不抛异常、不造 ``data`` 键。"""
        raw = {}
        result = await enrich_raw_data_attachments(
            raw, None, FakeFullDocs(gb_t_sidecar_uri)
        )
        assert result == {}

    @pytest.mark.asyncio
    async def test_enrich_no_im_ids(self, gb_t_sidecar_uri):
        """边界：有 ``data.chunks`` 但内容无 drawing 标签 → ``attachments: []``。"""
        raw = {"data": {"entities": [], "chunks": [{"content": "no drawings"}]}}
        result = await enrich_raw_data_attachments(
            raw, None, FakeFullDocs(gb_t_sidecar_uri)
        )
        assert result["data"]["attachments"] == []

    @pytest.mark.asyncio
    async def test_enrich_golden_shape(self, gb_t_sidecar_uri):
        """Golden：单 chunk 含 ``GB_T_IM_ID_0002`` → attachment 字段完整且其它 data 不被改写。

        验证 PR-1 核心契约：
        - attachments 至少 1 条，golden 图含 jpg path 与 title
        - ``assert_valid_attachment`` 检查 im_id/doc_id/type/format/path 等必填键
        - references / chunks 与 enrich 前完全一致（enrich 只追加 attachments）
        """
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
        # text_chunks 提供 chunk 级 full_doc_id，辅助 im-id → doc_id 映射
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
        """边界：``full_docs_db=None`` 时无法解析 sidecar_location → 降级为 ``attachments: []``。

        保证查询主路径不因 sidecar 不可用而失败（PR-1 设计：fail-soft）。
        """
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
        """幂等：对已有 attachments 的 raw_data 再 enrich 一次，结果不变。

        防止 ``aquery_llm`` 等路径重复调用 enrich 时 attachments 重复或漂移。
        """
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
