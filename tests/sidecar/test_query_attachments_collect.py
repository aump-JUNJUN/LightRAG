"""Layer 1: im-id collection helpers (no disk I/O).

PR-1 的 L1 层单测：从检索结果 ``raw_data`` 里收集 drawing 的 ``im-id``，
并建立 ``im-id → doc_id`` 映射，供 L2/L3 解析 sidecar 路径时使用。

覆盖范围：
- ``is_im_id`` / ``doc_id_from_im_id`` / ``doc_id_from_chunk_id`` 等格式工具
- 三条收集路径：KG 实体名、chunk ``<drawing>`` 标签、持久化 chunk sidecar 元数据
- 汇总入口 ``collect_im_ids`` 的去重合并
- ``build_im_to_doc_map`` 从 im-id 反推 doc_id

全程使用内存假数据，不读盘、不调 API；``@pytest.mark.offline`` 表示可离线跑。
"""

from __future__ import annotations

import pytest

from lightrag.sidecar.query_attachments import (
    build_im_to_doc_map,
    collect_im_ids,
    collect_im_ids_from_chunk_content,
    collect_im_ids_from_entities,
    collect_im_ids_from_sidecar_records,
    doc_id_from_chunk_id,
    doc_id_from_im_id,
    is_im_id,
)
from tests.sidecar.conftest_query_attachments import GB_T_DOC_ID, GB_T_IM_ID_0002

# 与国标 fixture 共用同一 doc hash，便于断言 doc_id 一致
_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
# 本文件自建的第一张图 im-id（seq=0001）
_IM_0001 = f"im-{_DOC_HASH}-0001"


@pytest.mark.offline
class TestImIdHelpers:
    """im-id / doc_id / chunk_id 格式识别与互转（L1 前置工具函数）。"""

    def test_is_im_id_valid(self):
        """合法 im-id 形如 ``im-{32位hex}-{4位序号}``，应被识别。"""
        assert is_im_id(_IM_0001)
        assert is_im_id(GB_T_IM_ID_0002)

    def test_is_im_id_rejects_garbage(self):
        """空串、中文、chunk/doc 前缀等非 im-id 字符串应被拒绝。"""
        assert not is_im_id("")
        assert not is_im_id("图1")
        assert not is_im_id("doc-abc-chunk-1")

    def test_doc_id_from_im_id(self):
        """从 ``im-{hash}-{seq}`` 提取 ``doc-{hash}``。"""
        assert doc_id_from_im_id(_IM_0001) == GB_T_DOC_ID

    def test_doc_id_from_chunk_id(self):
        """从 chunk_id 前缀解析所属 doc_id（含普通 chunk 与 mm-drawing chunk）。"""
        assert (
            doc_id_from_chunk_id(f"{GB_T_DOC_ID}-chunk-017") == GB_T_DOC_ID
        )
        assert (
            doc_id_from_chunk_id(f"{GB_T_DOC_ID}-mm-drawing-000")
            == GB_T_DOC_ID
        )


@pytest.mark.offline
class TestCollectImIds:
    """从检索 ``raw_data`` 三条路径收集 im-id，并验证汇总与映射逻辑。"""

    def test_entity_name_im_id(self):
        """路径 1：KG 实体名本身就是 im-id 时（如图谱节点），应被收集。"""
        entities = [{"entity_name": _IM_0001}]
        assert collect_im_ids_from_entities(entities) == {_IM_0001}

    def test_chunk_content_drawing_tags(self):
        """路径 2：chunk 正文里的 ``<drawing id="im-…"/>`` 标签应全部解析出来。"""
        content = (
            f'<drawing id="{_IM_0001}" format="jpg"/> '
            f'<drawing id="{GB_T_IM_ID_0002}" format="jpg"/>'
        )
        chunks = [{"content": content}]
        found = collect_im_ids_from_chunk_content(chunks)
        assert found == {_IM_0001, GB_T_IM_ID_0002}

    def test_chunk_content_no_drawing(self):
        """路径 2 边界：无 drawing 标签的纯文本 chunk 应返回空集。"""
        assert collect_im_ids_from_chunk_content([{"content": "plain text"}]) == set()

    def test_sidecar_id_on_mm_chunk(self):
        """路径 3：持久化 chunk 的 sidecar 元数据（type/id/refs）应贡献 im-id。"""
        records = [
            {
                "sidecar": {
                    "type": "drawing",
                    "id": _IM_0001,
                    "refs": [{"type": "drawing", "id": _IM_0001}],
                }
            }
        ]
        assert collect_im_ids_from_sidecar_records(records) == {_IM_0001}

    def test_collect_deduplicates(self):
        """汇总 ``collect_im_ids``：同一 im-id 从 entity、content、sidecar 三处出现只保留一份。"""
        raw_data = {
            "data": {
                "entities": [{"entity_name": _IM_0001}],
                "chunks": [
                    {
                        "chunk_id": f"{GB_T_DOC_ID}-chunk-1",
                        "content": f'<drawing id="{_IM_0001}"/>',
                    }
                ],
            }
        }
        # chunk_records_by_id 模拟 full_docs/chunks 存储里按 chunk_id 查 sidecar
        records = {
            f"{GB_T_DOC_ID}-chunk-1": {
                "sidecar": {
                    "type": "drawing",
                    "id": _IM_0001,
                    "refs": [{"type": "drawing", "id": _IM_0001}],
                }
            }
        }
        assert collect_im_ids(raw_data, records) == {_IM_0001}

    def test_build_im_to_doc_map_from_im_id(self):
        """``build_im_to_doc_map``：仅凭 im-id 自身 hash 段即可映射到 doc_id。"""
        im_ids = {_IM_0001, GB_T_IM_ID_0002}
        mapping = build_im_to_doc_map(im_ids)
        assert mapping[_IM_0001] == GB_T_DOC_ID
        assert mapping[GB_T_IM_ID_0002] == GB_T_DOC_ID
