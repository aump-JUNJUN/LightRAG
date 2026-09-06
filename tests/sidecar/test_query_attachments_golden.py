"""Golden acceptance tests for PR-4 llm_select attachment presentation.

Simulates the full offline pipeline without a real LLM:

  retrieval raw_data → candidate whitelist → ``<present_drawings>`` tags
  → parse/filter selected im-ids → subset L3 enrich → ``data.attachments``

Compared against PR-1 full enrich (``include_im_ids=None``), verifies that
``llm_select`` mode can:
- **Q1 dimensions query**: show only LLM-selected figures (2) instead of all 3 retrieved
- **Q2 bibliography query**: honor an empty tag → zero attachments

Depends on the GB/T 70.3 parsed sidecar fixture (``gb_t_sidecar_uri``).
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

# im-ids below come from the GB/T 70.3 drawings.json fixture (shared doc hash).
_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"  # Figure 1 (partial thread screw)
_IM_0003 = f"im-{_DOC_HASH}-0003"  # Figure 3 (form/dimensions)
_IM_0007 = f"im-{_DOC_HASH}-0007"  # Figure 7 (appears in bibliography chunks)
_IM_FAKE = f"im-{_DOC_HASH}-9999"  # Hallucinated id for whitelist filtering tests

# Golden query strings (fixture anchors only; tests do not call the live query API).
_GOLDEN_DIMENSIONS_QUERY = "部分螺纹螺钉的型式尺寸如何规定？"
_GOLDEN_BIBLIOGRAPHY_QUERY = "内六角沉头螺钉的参考文献有哪些？"


def _dimension_retrieval_raw() -> dict:
    """Raw retrieval payload for a dimensions/form question with three drawing chunks."""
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
    """Raw retrieval payload where chunks contain drawings but the answer needs none."""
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
    """Parse present_drawings, apply whitelist filtering, and enrich the subset."""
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
    """Golden cases contrasting llm_select subset enrich vs off-mode full enrich."""

    @pytest.mark.asyncio
    async def test_golden_q1_dimensions_shows_related_figures(
        self, gb_t_sidecar_uri
    ):
        """Dimensions intent: LLM selects im-0001 and im-0003; only those two are enriched.

        Retrieval exposes three candidates (0001/0003/0002). The simulated LLM appends
        ``<present_drawings>im-0001,im-0003</present_drawings>``. Expect exactly two
        attachments and stripped tags in the visible answer. Off mode still enriches ≥3.
        """
        full_docs = FakeFullDocs(gb_t_sidecar_uri)
        raw = _dimension_retrieval_raw()
        llm_text = (
            f"部分螺纹螺钉的型式应按图 1～图 4 规定。\n\n"
            f"<present_drawings>\n"
            f"- [a] {_IM_0001}\n"
            f"- [c] {_IM_0003}\n"
            f"</present_drawings>"
        )

        clean, attachments = await _run_llm_select_pipeline(
            raw,
            llm_text=llm_text,
            full_docs=full_docs,
        )

        assert _GOLDEN_DIMENSIONS_QUERY.startswith("部分螺纹螺钉")
        assert "<present_drawings>" not in clean
        assert f"- [a] {_IM_0001}" in clean
        assert len(attachments) == 2
        im_ids = {item["im_id"] for item in attachments}
        assert im_ids == {_IM_0001, _IM_0003}
        for item in attachments:
            assert_valid_attachment(item)

        # Off mode (default): ignore LLM selection and enrich every retrieved id.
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
        """Bibliography intent: empty present_drawings tag → zero attachments.

        Retrieval still contains drawing chunks, but the LLM explicitly selects none.
        Expect ``attachments == []`` and ``metadata.present_drawings == []``. Off mode
        would still enrich ≥3 ids (legacy over-display behavior).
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

        # Off mode: enrich every retrieved drawing regardless of LLM intent.
        off_mode = await enrich_raw_data_attachments(
            raw,
            None,
            full_docs,
            include_im_ids=None,
        )
        assert len(off_mode["data"]["attachments"]) >= 3

    @pytest.mark.asyncio
    async def test_missing_tag_yields_zero_attachments(self, gb_t_sidecar_uri):
        """When the LLM output lacks present_drawings, llm_select resolves to an empty include set."""
        raw = _bibliography_retrieval_raw()
        _, whitelist = await build_drawing_candidates(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
        )
        raw["metadata"] = {"drawing_candidate_whitelist": sorted(whitelist)}
        clean, selected, _labels = parse_present_drawings("Answer without machine tag.")
        assert selected == []
        assert clean == "Answer without machine tag."

        include = resolve_include_im_ids_for_enrich(
            raw,
            {"attachment_present_mode": "llm_select"},
        )
        assert include == set()

    def test_whitelist_rejects_hallucinated_ids(self):
        """``filter_im_ids_by_whitelist`` drops ids that were not retrieval candidates."""
        allowed = {_IM_0001, _IM_0003}
        selected = filter_im_ids_by_whitelist([_IM_0001, _IM_FAKE], allowed)
        assert selected == [_IM_0001]
