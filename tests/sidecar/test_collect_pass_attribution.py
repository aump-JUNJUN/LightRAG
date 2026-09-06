"""Pass 1/2/3 归因测试 + ``llm_select`` 下的 ``collect_im_ids_ordered``（PR-4）。

两层结构：

- **Layer A**：控制变量 —— 每个 Pass **单独**测，其它 Pass 故意留空。
- **Layer B**：合并顺序 —— ``collect_im_ids_ordered`` 按 Pass 1 → 2 → 3 排队（menu 用）。
- **Layer C**：``build_drawing_candidates`` 与 ordered collect、top_k 的衔接。

离线复现（无需 WebUI / 无需起 server）::

    pytest tests/sidecar/test_collect_pass_attribution.py -v

Pass 定义（与 ``scripts/debug_collect_im_ids.py`` 一致）：

- **Pass 1**：``collect_im_ids_from_chunk_content`` —— chunk 正文里的 ``<drawing id="im-…">``（Route B / weak route）。
- **Pass 2**：``collect_im_ids_from_entities`` —— KG 实体名即 ``im-…``（Route A 身份，增强 id 进 LLM）。
- **Pass 3**：``collect_im_ids_from_sidecar_records`` —— KV 里 chunk 的 ``sidecar``（Route A 绑定，attachments 用）。
"""

from __future__ import annotations

import pytest

from lightrag.sidecar.query_attachments import (
    build_drawing_candidates,
    collect_im_ids,
    collect_im_ids_from_chunk_content,
    collect_im_ids_from_entities,
    collect_im_ids_from_sidecar_records,
    collect_im_ids_ordered,
)
from tests.sidecar.conftest_query_attachments import (
    FakeFullDocs,
    GB_T_DOC_ID,
    GB_T_IM_ID_0002,
    GB_T_IM_0002_TITLE,
)


# GB/T 70.3 文档 hash，与 conftest 及 dickens-part1 一致
_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"
_IM_0002 = GB_T_IM_ID_0002
_IM_0003 = f"im-{_DOC_HASH}-0003"
_IM_0008 = f"im-{_DOC_HASH}-0008"  # T1-A1 量规图等 pure Route A 示例常用


# prose chunk（Route B）与 mm-drawing chunk（Route A）的 chunk_id 形态
_CHUNK_PROSE = f"{GB_T_DOC_ID}-chunk-017"
_CHUNK_MM = f"{GB_T_DOC_ID}-mm-drawing-000"


# 普通正文 chunk 的 sidecar：type=block，Pass 3 不应从中抽出 drawing id
_BLOCK_SIDECAR = {
    "type": "block",
    "id": "block-1",
    "refs": [{"type": "block", "id": "block-1"}],
}


# Route A 典型正文：有 [Image Name]，render 后无 im-id 字符串
_ROUTE_A_CONTENT = (
    "[Image Name]内六角沉头螺钉尺寸示意图\n"
    "[Image Type]Illustration\n\n"
    "VLM description without im-id in rendered text."
)


def _sidecar_records(raw: dict, records: dict[str, dict]) -> list[dict | None]:
    """按 raw_data 里 chunk 顺序，从假 KV 取出 sidecar 记录列表（供 Pass 3）。"""
    chunks = raw.get("data", {}).get("chunks") or []
    return [
        records.get(chunk.get("chunk_id") or "")
        for chunk in chunks
        if chunk.get("chunk_id")
    ]


def _attribute_passes(
    raw: dict,
    records: dict[str, dict],
) -> dict[str, set[str]]:
    """分别跑 Pass 1/2/3 三个独立函数，返回各行归因结果（未合并）。"""
    data = raw.get("data") or {}
    chunks = data.get("chunks") or []
    entities = data.get("entities") or []
    return {
        "pass1": collect_im_ids_from_chunk_content(chunks),
        "pass2": collect_im_ids_from_entities(entities),
        "pass3": collect_im_ids_from_sidecar_records(_sidecar_records(raw, records)),
    }



@pytest.mark.offline
class TestPassAttributionIsolated:
    """Layer A：控制变量 —— 一次只让一条 Pass 有贡献，其余必须为空。"""

    def test_pass1_only_from_chunk_drawing_tags(self):
        """纯 Pass 1：prose 里带 ``<drawing id=``；无 im 实体；sidecar 为 block。"""
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_PROSE,
                        "content": f'<drawing id="{_IM_0001}" format="jpg"/>',
                    }
                ],
                "entities": [{"entity_name": "图1", "entity_type": "content"}],
            }
        }
        records = {_CHUNK_PROSE: {"sidecar": _BLOCK_SIDECAR}}
        attr = _attribute_passes(raw, records)
        assert attr["pass1"] == {_IM_0001}
        assert attr["pass2"] == set()
        assert attr["pass3"] == set()


    def test_pass2_only_from_kg_entity_name(self):
        """纯 Pass 2：``[Image Name]`` chunk 无 tag；KG 实体名为 im-id；sidecar 为 block。"""
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_MM,
                        "content": _ROUTE_A_CONTENT,
                    }
                ],
                "entities": [{"entity_name": _IM_0002, "entity_type": "drawing"}],
            }
        }
        records = {_CHUNK_MM: {"sidecar": _BLOCK_SIDECAR}}
        attr = _attribute_passes(raw, records)
        assert attr["pass1"] == set()
        assert attr["pass2"] == {_IM_0002}
        assert attr["pass3"] == set()


    def test_pass3_only_from_sidecar_metadata(self):
        """纯 Pass 3：正文无 tag、无 im 实体；mm chunk 的 sidecar.type=drawing。"""
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_MM,
                        "content": _ROUTE_A_CONTENT,
                    }
                ],
                "entities": [],
            }
        }
        records = {
            _CHUNK_MM: {
                "sidecar": {
                    "type": "drawing",
                    "id": _IM_0008,
                    "refs": [{"type": "drawing", "id": _IM_0008}],
                }
            }
        }
        attr = _attribute_passes(raw, records)
        assert attr["pass1"] == set()
        assert attr["pass2"] == set()
        assert attr["pass3"] == {_IM_0008}


    def test_route_a_pass2_and_pass3_without_pass1(self):
        """T1 式 pure Route A：Pass 2 + Pass 3 同时命中，Pass 1 为空（反驳只能 weak route）。"""
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_MM,
                        "content": (
                            "[Image Name]螺钉头部高度量规结构示意图\n"
                            "[Image Type]Illustration\n\n"
                            "Gauge figure description."
                        ),
                    }
                ],
                "entities": [{"entity_name": _IM_0008, "entity_type": "drawing"}],
            }
        }
        records = {
            _CHUNK_MM: {
                "sidecar": {
                    "type": "drawing",
                    "id": _IM_0008,
                    "refs": [{"type": "drawing", "id": _IM_0008}],
                }
            }
        }
        attr = _attribute_passes(raw, records)
        assert attr["pass1"] == set()
        assert attr["pass2"] == {_IM_0008}
        assert attr["pass3"] == {_IM_0008}


@pytest.mark.offline
class TestCollectImIdsOrderedForLlmSelect:
    """Layer B: chunk-centric ordered collect — P3→P1 per chunk, deduped (no Pass 2)."""

    def test_entity_pass2_not_collected(self):
        """Pass 2 (KG entity names) is omitted in the abc index scheme."""
        raw = {
            "data": {
                "chunks": [{"content": f'<drawing id="{_IM_0001}"/>'}],
                "entities": [
                    {"entity_name": _IM_0001},
                    {"entity_name": _IM_0002},
                ],
            }
        }
        assert collect_im_ids_ordered(raw) == [_IM_0001]


    def test_pass3_before_pass1_per_chunk(self):
        """Within one chunk, Pass 3 ids precede Pass 1 ids."""
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_MM,
                        "content": f'<drawing id="{_IM_0001}"/>',
                    }
                ],
                "entities": [{"entity_name": _IM_0002}],
            }
        }
        records = {
            _CHUNK_MM: {
                "sidecar": {
                    "type": "drawing",
                    "id": _IM_0003,
                    "refs": [{"type": "drawing", "id": _IM_0003}],
                }
            }
        }
        assert collect_im_ids_ordered(raw, records) == [_IM_0003, _IM_0001]


    def test_pass1_chunk_retrieval_order_preserved(self):
        """Pass 1 内多个 tag：顺序跟随 chunks 检索列表顺序。"""
        raw = {
            "data": {
                "entities": [],
                "chunks": [
                    {"content": f'<drawing id="{_IM_0003}"/>'},
                    {"content": f'<drawing id="{_IM_0001}"/>'},
                ],
            }
        }
        assert collect_im_ids_ordered(raw) == [_IM_0003, _IM_0001]


    def test_collect_im_ids_set_has_no_order(self):
        """``off`` 全量模式用 set union：只关心成员，无顺序（对比 ordered）。"""
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": _CHUNK_MM,
                        "content": f'<drawing id="{_IM_0001}"/>',
                    }
                ],
                "entities": [{"entity_name": _IM_0002}],
            }
        }
        records = {
            _CHUNK_MM: {
                "sidecar": {
                    "type": "drawing",
                    "id": _IM_0003,
                    "refs": [{"type": "drawing", "id": _IM_0003}],
                }
            }
        }
        assert collect_im_ids(raw, records) == {_IM_0001, _IM_0002, _IM_0003}


@pytest.mark.offline
class TestBuildDrawingCandidatesOrderedForLlmSelect:
    """Layer C：menu 候选构建与 ordered collect、top_k、drawings.json 标题解析。"""

    @pytest.mark.asyncio
    async def test_candidates_follow_collect_im_ids_ordered(self, gb_t_sidecar_uri):
        """候选列表顺序应与 ``collect_im_ids_ordered`` 一致（无 KG entity 趟）。"""
        raw = {
            "data": {
                "chunks": [
                    {"content": f'<drawing id="{_IM_0002}"/>'},
                    {"content": f'<drawing id="{_IM_0001}"/>'},
                ],
                # Entity im-ids are intentionally ignored by ordered collect.
                "entities": [{"entity_name": _IM_0003}],
            }
        }
        candidates, whitelist = await build_drawing_candidates(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
        )
        assert [c["im_id"] for c in candidates] == [_IM_0002, _IM_0001]
        assert whitelist == {_IM_0002, _IM_0001}
        assert _IM_0003 not in whitelist

    @pytest.mark.asyncio
    async def test_top_k_truncates_ordered_candidates(self, gb_t_sidecar_uri):
        """``ATTACHMENT_CANDIDATE_TOP_K``：在有序列表上截前 k 条进 menu。"""
        raw = {
            "data": {
                "chunks": [
                    {"content": f'<drawing id="{_IM_0001}"/>'},
                    {"content": f'<drawing id="{_IM_0002}"/>'},
                    {"content": f'<drawing id="{_IM_0003}"/>'},
                ],
                "entities": [],
            }
        }
        candidates, whitelist = await build_drawing_candidates(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
            top_k=2,
        )
        assert [c["im_id"] for c in candidates] == [_IM_0001, _IM_0002]
        assert whitelist == {_IM_0001, _IM_0002}


    @pytest.mark.asyncio
    async def test_pass1_candidate_resolves_title_from_drawings_index(
        self, gb_t_sidecar_uri
    ):
        """Pass 1 抽到的 id 应能从 ``drawings.json`` 解析出 ``[Image Name]`` 标题（需 VLM 入库）。"""
        chunk_id = _CHUNK_PROSE
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": chunk_id,
                        "content": f'<drawing id="{_IM_0002}"/>',
                    }
                ],
            }
        }
        candidates, _ = await build_drawing_candidates(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
        )
        golden = next(c for c in candidates if c["im_id"] == _IM_0002)
        assert golden["title"] == GB_T_IM_0002_TITLE
