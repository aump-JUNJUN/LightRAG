"""Layer 4: PR-4 present_drawings parsing, candidate menus, subset enrich."""

from __future__ import annotations

import pytest

from lightrag.sidecar.query_attachments import (
    append_drawing_menu_to_sys_prompt,
    apply_present_drawings_to_raw_data,
    build_drawing_candidates,
    clear_drawings_index_cache,
    collect_im_ids_ordered,
    enrich_raw_data_attachments,
    filter_im_ids_by_whitelist,
    format_drawing_menu_for_prompt,
    get_attachment_present_mode,
    is_llm_select_present_mode,
    parse_present_drawings,
    resolve_include_im_ids_for_enrich,
    wrap_present_drawings_stream,
)
from tests.sidecar.conftest_query_attachments import (
    FakeFullDocs,
    GB_T_DOC_ID,
    GB_T_IM_ID_0002,
    GB_T_IM_0002_TITLE,
    assert_valid_attachment,
)

_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"
_IM_0003 = f"im-{_DOC_HASH}-0003"
_IM_FAKE = f"im-{_DOC_HASH}-9999"


@pytest.fixture(autouse=True)
def _clear_drawings_cache():
    clear_drawings_index_cache()
    yield
    clear_drawings_index_cache()


class TestParsePresentDrawings:
    def test_missing_tag_returns_empty_selection(self):
        text = "Answer about bibliography.\n\n### References\n- GB/T 70.3"
        clean, selected = parse_present_drawings(text)
        assert selected == []
        assert clean == text

    def test_empty_tag(self):
        clean, selected = parse_present_drawings(
            "Some answer.\n<present_drawings></present_drawings>"
        )
        assert selected == []
        assert "<present_drawings>" not in clean
        assert "Some answer." in clean

    def test_parses_comma_separated_ids(self):
        text = (
            "Dimension summary.\n"
            f"<present_drawings>{_IM_0001},{_IM_0003}</present_drawings>"
        )
        clean, selected = parse_present_drawings(text)
        assert selected == [_IM_0001, _IM_0003]
        assert "<present_drawings>" not in clean
        assert "Dimension summary." in clean

    def test_drops_invalid_tokens(self):
        text = (
            f"<present_drawings>{_IM_0001},not-an-id,{_IM_FAKE}</present_drawings>"
        )
        _, selected = parse_present_drawings(text)
        assert selected == [_IM_0001, _IM_FAKE]

    def test_case_insensitive_tag(self):
        _, selected = parse_present_drawings(
            f"<PRESENT_DRAWINGS>{_IM_0001}</PRESENT_DRAWINGS>"
        )
        assert selected == [_IM_0001]


class TestFilterImIdsByWhitelist:
    def test_preserves_order_and_dedupes(self):
        allowed = {_IM_0001, _IM_0003}
        result = filter_im_ids_by_whitelist(
            [_IM_0003, _IM_0001, _IM_0003, _IM_FAKE],
            allowed,
        )
        assert result == [_IM_0003, _IM_0001]

    def test_empty_when_no_overlap(self):
        assert filter_im_ids_by_whitelist([_IM_FAKE], {_IM_0001}) == []


class TestFormatDrawingMenuForPrompt:
    def test_empty_candidates(self):
        menu = format_drawing_menu_for_prompt([])
        assert "Optional figures" in menu
        assert "<present_drawings></present_drawings>" in menu

    def test_lists_id_and_title(self):
        menu = format_drawing_menu_for_prompt(
            [
                {"im_id": _IM_0001, "title": "Figure A"},
                {"im_id": _IM_0003, "title": "Figure B"},
            ]
        )
        assert f"- {_IM_0001} | Figure A" in menu
        assert f"- {_IM_0003} | Figure B" in menu
        assert "<present_drawings>" in menu


class TestCollectImIdsOrdered:
    def test_chunk_order_preserved(self):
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


@pytest.mark.offline
class TestBuildDrawingCandidates:
    @pytest.mark.asyncio
    async def test_golden_candidate_metadata(self, gb_t_sidecar_uri):
        chunk_id = f"{GB_T_DOC_ID}-chunk-017"
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": chunk_id,
                        "content": f'<drawing id="{GB_T_IM_ID_0002}"/>',
                    }
                ],
            }
        }
        candidates, whitelist = await build_drawing_candidates(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
        )
        assert GB_T_IM_ID_0002 in whitelist
        golden = next(c for c in candidates if c["im_id"] == GB_T_IM_ID_0002)
        assert golden["doc_id"] == GB_T_DOC_ID
        assert golden["title"] == GB_T_IM_0002_TITLE

    @pytest.mark.asyncio
    async def test_top_k_truncates(self, gb_t_sidecar_uri):
        raw = {
            "data": {
                "chunks": [
                    {"content": f'<drawing id="{_IM_0001}"/>'},
                    {"content": f'<drawing id="{_IM_0003}"/>'},
                    {"content": f'<drawing id="{GB_T_IM_ID_0002}"/>'},
                ],
            }
        }
        candidates, whitelist = await build_drawing_candidates(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
            top_k=2,
        )
        assert len(candidates) <= 2
        assert len(whitelist) <= 2


@pytest.mark.offline
class TestEnrichSubset:
    @pytest.mark.asyncio
    async def test_include_im_ids_subset(self, gb_t_sidecar_uri):
        raw = {
            "data": {
                "chunks": [
                    {"content": f'<drawing id="{_IM_0001}"/>'},
                    {"content": f'<drawing id="{GB_T_IM_ID_0002}"/>'},
                ],
            }
        }
        full = await enrich_raw_data_attachments(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
        )
        assert len(full["data"]["attachments"]) >= 2

        subset = await enrich_raw_data_attachments(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
            include_im_ids={GB_T_IM_ID_0002},
        )
        attachments = subset["data"]["attachments"]
        assert len(attachments) == 1
        assert attachments[0]["im_id"] == GB_T_IM_ID_0002
        assert_valid_attachment(attachments[0])

    @pytest.mark.asyncio
    async def test_include_im_ids_empty_set(self, gb_t_sidecar_uri):
        raw = {
            "data": {
                "chunks": [
                    {"content": f'<drawing id="{GB_T_IM_ID_0002}"/>'},
                ],
            }
        }
        result = await enrich_raw_data_attachments(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
            include_im_ids=set(),
        )
        assert result["data"]["attachments"] == []

    @pytest.mark.asyncio
    async def test_parse_then_enrich_pipeline(self, gb_t_sidecar_uri):
        llm_text = (
            "References for the standard.\n"
            f"<present_drawings>{GB_T_IM_ID_0002}</present_drawings>"
        )
        clean, selected = parse_present_drawings(llm_text)
        assert clean == "References for the standard."
        assert selected == [GB_T_IM_ID_0002]

        raw = {
            "data": {
                "chunks": [
                    {"content": f'<drawing id="{GB_T_IM_ID_0002}"/>'},
                    {"content": f'<drawing id="{_IM_0001}"/>'},
                ],
            }
        }
        candidates, whitelist = await build_drawing_candidates(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
        )
        include = set(filter_im_ids_by_whitelist(selected, whitelist))

        result = await enrich_raw_data_attachments(
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
            include_im_ids=include,
        )
        attachments = result["data"]["attachments"]
        assert len(attachments) == 1
        assert attachments[0]["im_id"] == GB_T_IM_ID_0002


class TestPresentModeHelpers:
    def test_default_present_mode_off(self, monkeypatch):
        monkeypatch.delenv("ATTACHMENT_PRESENT_MODE", raising=False)
        assert get_attachment_present_mode() == "off"
        assert not is_llm_select_present_mode()

    def test_llm_select_via_env(self, monkeypatch):
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "llm_select")
        assert is_llm_select_present_mode()

    @pytest.mark.asyncio
    async def test_append_drawing_menu_when_llm_select(self, gb_t_sidecar_uri, monkeypatch):
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "llm_select")
        raw = {
            "data": {
                "chunks": [
                    {"content": f'<drawing id="{GB_T_IM_ID_0002}"/>'},
                ],
            }
        }
        sys_prompt = "base prompt"
        updated = await append_drawing_menu_to_sys_prompt(
            sys_prompt,
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
            {},
        )
        assert "Optional figures" in updated
        assert GB_T_IM_ID_0002 in updated
        assert GB_T_IM_ID_0002 in raw["metadata"]["drawing_candidate_whitelist"]

    @pytest.mark.asyncio
    async def test_append_drawing_menu_skipped_when_off(self, gb_t_sidecar_uri, monkeypatch):
        monkeypatch.setenv("ATTACHMENT_PRESENT_MODE", "off")
        raw = {"data": {"chunks": [{"content": f'<drawing id="{GB_T_IM_ID_0002}"/>'}]}}
        updated = await append_drawing_menu_to_sys_prompt(
            "base",
            raw,
            None,
            FakeFullDocs(gb_t_sidecar_uri),
            {},
        )
        assert updated == "base"

    def test_resolve_include_im_ids_off_mode(self):
        raw = {"metadata": {"present_drawings": [GB_T_IM_ID_0002]}}
        assert resolve_include_im_ids_for_enrich(raw, {"attachment_present_mode": "off"}) is None

    def test_resolve_include_im_ids_streaming_unparsed(self):
        raw = {"metadata": {"drawing_candidate_whitelist": [GB_T_IM_ID_0002]}}
        include = resolve_include_im_ids_for_enrich(
            raw, {"attachment_present_mode": "llm_select"}
        )
        assert include == set()

    def test_resolve_include_im_ids_after_parse(self):
        raw = {
            "metadata": {
                "drawing_candidate_whitelist": [GB_T_IM_ID_0002, _IM_0001],
                "present_drawings": [GB_T_IM_ID_0002],
            }
        }
        include = resolve_include_im_ids_for_enrich(
            raw, {"attachment_present_mode": "llm_select"}
        )
        assert include == {GB_T_IM_ID_0002}

    @pytest.mark.asyncio
    async def test_apply_present_stores_metadata(self, gb_t_sidecar_uri):
        raw = {"data": {"chunks": []}, "metadata": {}}
        _, whitelist = await build_drawing_candidates(
            {
                "data": {
                    "chunks": [{"content": f'<drawing id="{GB_T_IM_ID_0002}"/>'}],
                }
            },
            None,
            FakeFullDocs(gb_t_sidecar_uri),
        )
        raw["metadata"]["drawing_candidate_whitelist"] = sorted(whitelist)
        clean = apply_present_drawings_to_raw_data(
            raw,
            f"Answer text\n<present_drawings>{GB_T_IM_ID_0002}</present_drawings>",
            whitelist=whitelist,
        )
        assert clean == "Answer text"
        assert raw["metadata"]["present_drawings"] == [GB_T_IM_ID_0002]


class TestPresentDrawingsStreamWrapper:
    @pytest.mark.asyncio
    async def test_strips_tag_from_stream_chunks(self):
        raw = {
            "data": {},
            "metadata": {"drawing_candidate_whitelist": [GB_T_IM_ID_0002]},
        }

        async def source():
            yield "Answer "
            yield f"text<present_drawings>{GB_T_IM_ID_0002}</present_drawings>"

        wrapper = wrap_present_drawings_stream(
            source(),
            raw_data=raw,
            whitelist={GB_T_IM_ID_0002},
        )
        chunks = [chunk async for chunk in wrapper]
        assert "".join(chunks) == "Answer text"
        assert "<present_drawings>" not in "".join(chunks)

    @pytest.mark.asyncio
    async def test_tag_split_across_chunks(self):
        raw = {
            "data": {},
            "metadata": {"drawing_candidate_whitelist": [GB_T_IM_ID_0002]},
        }

        async def source():
            yield "Answer text"
            yield "<present_draw"
            yield f"ings>{GB_T_IM_ID_0002}</present_drawings>"

        wrapper = wrap_present_drawings_stream(
            source(),
            raw_data=raw,
            whitelist={GB_T_IM_ID_0002},
        )
        chunks = [chunk async for chunk in wrapper]
        assert "".join(chunks) == "Answer text"

    @pytest.mark.asyncio
    async def test_finalize_attachments_resolves_subset(self, gb_t_sidecar_uri):
        raw = {
            "data": {
                "chunks": [
                    {
                        "chunk_id": f"{GB_T_DOC_ID}-chunk-0",
                        "content": f'<drawing id="{GB_T_IM_ID_0002}"/>',
                    }
                ],
            },
            "metadata": {"drawing_candidate_whitelist": [GB_T_IM_ID_0002]},
        }

        async def source():
            yield f"Answer<present_drawings>{GB_T_IM_ID_0002}</present_drawings>"

        wrapper = wrap_present_drawings_stream(
            source(),
            raw_data=raw,
            whitelist={GB_T_IM_ID_0002},
        )
        async for _ in wrapper:
            pass

        enriched = await wrapper.finalize_attachments(
            None,
            FakeFullDocs(gb_t_sidecar_uri),
            {"attachment_present_mode": "llm_select"},
        )
        attachments = enriched["data"]["attachments"]
        assert len(attachments) == 1
        assert attachments[0]["im_id"] == GB_T_IM_ID_0002
        assert enriched["metadata"]["present_drawings"] == [GB_T_IM_ID_0002]
        assert enriched["metadata"]["deferred_attachment_enrich"] is False
