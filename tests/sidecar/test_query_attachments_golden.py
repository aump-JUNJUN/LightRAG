"""Golden acceptance tests for PR-4 llm_select attachment presentation.

PR-4「Channel A」验收用例：在不调用真实 LLM 的前提下，模拟完整链路——

  检索 raw_data → 构建候选 whitelist → LLM 输出 ``<present_drawings>`` 标签
  → 解析/过滤选中 im-id → 仅对子集做 L3 enrich → ``data.attachments``

与 PR-1 全量 enrich（``include_im_ids=None``）对比，验证 llm_select 模式能：
- **Q1 尺寸题**：只展示 LLM 点名的相关图（2 张），而非检索到的全部 3 张
- **Q2 文献题**：LLM 输出空标签 → 0 attachments，避免 v1.0 off 模式误展示图

依赖 GB/T 70.3 parsed sidecar fixture（``gb_t_sidecar_uri``）。
"""

from __future__ import annotations

import pytest

from lightrag.sidecar.query_attachments import (
    apply_present_drawings_to_raw_data,
    build_drawing_candidates,
    enrich_raw_data_attachments,
    filter_im_ids_by_whitelist,
    parse_present_drawings,
    resolve_include_im_ids_for_enrich,
)
from tests.sidecar.conftest_query_attachments import (
    FakeFullDocs,
    GB_T_DOC_ID,
    GB_T_IM_ID_0002,
    assert_valid_attachment,
)

# 与 conftest 共用 doc hash；下列 im-id 均来自 GB/T 70.3 drawings.json
_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"  # 图 1（部分螺纹螺钉）
_IM_0003 = f"im-{_DOC_HASH}-0003"  # 图 3（型式尺寸相关）
_IM_0007 = f"im-{_DOC_HASH}-0007"  # 图 7（文献 chunk 里出现，Q2 不应展示）
_IM_FAKE = f"im-{_DOC_HASH}-9999"  # 伪造 id，用于 whitelist 过滤测试

# 两条 golden 问句（仅作文档/断言锚点，测试本身不发起 query）
_GOLDEN_DIMENSIONS_QUERY = "部分螺纹螺钉的型式尺寸如何规定？"
_GOLDEN_BIBLIOGRAPHY_QUERY = "内六角沉头螺钉的参考文献有哪些？"


def _dimension_retrieval_raw() -> dict:
    """模拟「尺寸/型式」问题检索到的 raw_data：3 个 chunk 各含一张 drawing。"""
    return {
        "data": {
            "chunks": [
                {
                    "chunk_id": f"{GB_T_DOC_ID}-chunk-017",
                    "content": f'<drawing id="{_IM_0001}"/> partial thread',
                },
                {
                    "chunk_id": f"{GB_T_DOC_ID}-chunk-018",
                    "content": f'<drawing id="{_IM_0003}"/> dimensions',
                },
                {
                    "chunk_id": f"{GB_T_DOC_ID}-chunk-019",
                    "content": f'<drawing id="{GB_T_IM_ID_0002}"/> head sizing',
                },
            ],
        },
        "metadata": {},
    }


def _bibliography_retrieval_raw() -> dict:
    """模拟「参考文献」问题检索到的 raw_data：正文无图需求，但 chunk 里仍夹带 drawing 标签。"""
    return {
        "data": {
            "chunks": [
                {
                    "chunk_id": f"{GB_T_DOC_ID}-chunk-040",
                    "content": "参考文献 GB/T 3098.1 …",
                },
                {
                    "chunk_id": f"{GB_T_DOC_ID}-chunk-017",
                    "content": f'<drawing id="{_IM_0001}"/>',
                },
                {
                    "chunk_id": f"{GB_T_DOC_ID}-chunk-018",
                    "content": f'<drawing id="{GB_T_IM_ID_0002}"/>',
                },
                {
                    "chunk_id": f"{GB_T_DOC_ID}-chunk-019",
                    "content": f'<drawing id="{_IM_0007}"/>',
                },
            ],
        },
        "metadata": {},
    }


async def _run_llm_select_pipeline(
    raw: dict,
    *,
    llm_text: str,
    full_docs: FakeFullDocs,
) -> tuple[str, list[dict]]:
    """Parse present_drawings, whitelist, and enrich the selected subset."""
    _, whitelist = await build_drawing_candidates(raw, None, full_docs)
    raw.setdefault("metadata", {})["drawing_candidate_whitelist"] = sorted(whitelist)
    clean = apply_present_drawings_to_raw_data(
        raw,
        llm_text,
        whitelist=whitelist,
    )
    include = resolve_include_im_ids_for_enrich(
        raw,
        {"attachment_present_mode": "llm_select"},
    )
    enriched = await enrich_raw_data_attachments(
        raw,
        None,
        full_docs,
        include_im_ids=include,
    )
    return clean, enriched["data"]["attachments"]


@pytest.mark.offline
class TestGoldenLlmSelect:
    """PR-4 golden 验收：llm_select 子集展示 vs off 模式全量展示的行为差异。"""

    @pytest.mark.asyncio
    async def test_golden_q1_dimensions_shows_related_figures(
        self, gb_t_sidecar_uri
    ):
        """Golden Q1：尺寸意图 — LLM 点名 im-0001、im-0003，只 enrich 这 2 张图。

        检索侧有 3 张候选（0001/0003/0002），LLM 正文末尾带
        ``<present_drawings>im-0001,im-0003</present_drawings>``。
        期望：attachments 恰好 2 条；标签从 clean 文本中剥离。
        对比 off 模式（``include_im_ids=None``）仍会 ≥3 条 — 说明 llm_select 做了子集裁剪。
        """
        full_docs = FakeFullDocs(gb_t_sidecar_uri)
        raw = _dimension_retrieval_raw()
        llm_text = (
            f"部分螺纹螺钉的型式应按图 1～图 4 规定。\n\n"
            f"<present_drawings>{_IM_0001},{_IM_0003}</present_drawings>"
        )

        clean, attachments = await _run_llm_select_pipeline(
            raw,
            llm_text=llm_text,
            full_docs=full_docs,
        )

        assert _GOLDEN_DIMENSIONS_QUERY.startswith("部分螺纹螺钉")
        assert "<present_drawings>" not in clean
        assert len(attachments) == 2
        im_ids = {item["im_id"] for item in attachments}
        assert im_ids == {_IM_0001, _IM_0003}
        for item in attachments:
            assert_valid_attachment(item)

        # v1.0 off-mode：不按 LLM 选择，检索到几张就 enrich 几张
        off_mode = await enrich_raw_data_attachments(
            raw,
            None,
            full_docs,
            include_im_ids=None,
        )
        assert len(off_mode["data"]["attachments"]) >= 3

    @pytest.mark.asyncio
    async def test_golden_q2_bibliography_shows_zero_figures(
        self, gb_t_sidecar_uri
    ):
        """Golden Q2：文献意图 — LLM 输出空 ``<present_drawings></present_drawings>`` → 0 图。

        检索 raw_data 里虽有 3 个 drawing chunk，但 LLM 明确表示不展示图。
        期望：attachments == []，metadata.present_drawings == []。
        对比 off 模式仍会 ≥3 条 — 即 v1.0 §8.1 误展示图的 bug 场景。
        """
        full_docs = FakeFullDocs(gb_t_sidecar_uri)
        raw = _bibliography_retrieval_raw()
        llm_text = (
            "参考文献包括 GB/T 3098.1 等标准。\n\n"
            "<present_drawings></present_drawings>"
        )

        clean, attachments = await _run_llm_select_pipeline(
            raw,
            llm_text=llm_text,
            full_docs=full_docs,
        )

        assert "参考文献" in _GOLDEN_BIBLIOGRAPHY_QUERY
        assert "<present_drawings>" not in clean
        assert attachments == []
        assert raw["metadata"]["present_drawings"] == []

        # v1.0 off-mode：不管 LLM 怎么说，检索有图就展示（bug）
        off_mode = await enrich_raw_data_attachments(
            raw,
            None,
            full_docs,
            include_im_ids=None,
        )
        assert len(off_mode["data"]["attachments"]) >= 3

    @pytest.mark.asyncio
    async def test_missing_tag_yields_zero_attachments(self, gb_t_sidecar_uri):
        """边界：LLM 回复里完全没有 ``<present_drawings>`` 标签 → 不 enrich 任何图。

        即使 whitelist 里有多张候选，parse 结果为空，``resolve_include_im_ids``
        在 llm_select 模式下应返回空集。
        """
        raw = _bibliography_retrieval_raw()
        _, whitelist = await build_drawing_candidates(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
        )
        raw["metadata"] = {"drawing_candidate_whitelist": sorted(whitelist)}
        clean, selected = parse_present_drawings("Answer without machine tag.")
        assert selected == []
        assert clean == "Answer without machine tag."

        include = resolve_include_im_ids_for_enrich(
            raw,
            {"attachment_present_mode": "llm_select"},
        )
        assert include == set()

    def test_whitelist_rejects_hallucinated_ids(self):
        """边界：LLM 幻觉出的 im-id 不在 whitelist 内时，``filter_im_ids_by_whitelist`` 丢弃。"""
        allowed = {_IM_0001, _IM_0003}
        selected = filter_im_ids_by_whitelist([_IM_0001, _IM_FAKE], allowed)
        assert selected == [_IM_0001]
