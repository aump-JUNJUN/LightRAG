"""Layer 4: PR-4 present_drawings parsing, candidate menus, subset enrich."""

from __future__ import annotations

import pytest

from lightrag.sidecar.query_attachments import (
    append_drawing_menu_to_sys_prompt,
    append_off_references_figures,
    apply_present_drawings_to_raw_data,
    build_drawing_candidates,
    clear_drawings_index_cache,
    collect_im_ids_ordered,
    enrich_raw_data_attachments,
    filter_im_ids_by_whitelist,
    format_drawing_menu_for_prompt,
    patch_sys_prompt_for_llm_select_figures,
    get_attachment_present_mode,
    is_llm_select_present_mode,
    parse_present_drawings,
    resolve_include_im_ids_for_enrich,
    wrap_present_drawings_stream,
    OFF_REFERENCES_APPEND_MARKER,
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
        clean, selected, _labels = parse_present_drawings(text)
        assert selected == []
        assert clean == text

    def test_empty_tag(self):
        clean, selected, _labels = parse_present_drawings(
            "Some answer.\n<present_drawings></present_drawings>"
        )
        assert selected == []
        assert "<present_drawings>" not in clean
        assert "Some answer." in clean

    def test_parses_multiline_figure_rows(self):
        text = (
            "Dimension summary.\n"
            "<present_drawings>\n"
            f"- [a] {_IM_0001} | Figure A\n"
            f"- [b] {_IM_0003}\n"
            "</present_drawings>"
        )
        clean, selected, _labels = parse_present_drawings(text)
        assert selected == [_IM_0001, _IM_0003]
        assert "<present_drawings>" not in clean
        assert f"- [a] {_IM_0001} | Figure A" in clean
        assert f"- [b] {_IM_0003}" in clean

    def test_drops_invalid_lines(self):
        text = (
            "<present_drawings>\n"
            f"- [a] {_IM_0001} | ok\n"
            "not-an-id\n"
            f"- [b] {_IM_FAKE}\n"
            "</present_drawings>"
        )
        _, selected, _labels = parse_present_drawings(text)
        assert selected == [_IM_0001, _IM_FAKE]

    def test_case_insensitive_tag(self):
        _, selected, _labels = parse_present_drawings(
            f"<PRESENT_DRAWINGS>\n- [a] {_IM_0001}\n</PRESENT_DRAWINGS>"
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
        assert "Required response order" in menu
        assert "never skip step 3" in menu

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
        assert "Required response order" in menu


class TestPatchSysPromptForLlmSelectFigures:
    def test_replaces_conflicting_references_rules(self):
        stock = (
            "Generate references.\n"
            "Do not generate anything after the reference section.\n"
            "Do not generate footnotes section or any comment, summary, "
            "or explanation after the references."
        )
        patched = patch_sys_prompt_for_llm_select_figures(stock)
        assert "Do not generate anything after the reference section." not in patched
        assert "<present_drawings>" in patched
        assert "Do not add footnotes or commentary after the <present_drawings> tag." in patched

    def test_no_op_when_stock_lines_absent(self):
        custom = "Answer then stop."
        assert patch_sys_prompt_for_llm_select_figures(custom) == custom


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
        assert isinstance(golden["title"], str) and golden["title"].strip()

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
            "<present_drawings>\n"
            f"- [a] {GB_T_IM_ID_0002} | {GB_T_IM_0002_TITLE}\n"
            "</present_drawings>"
        )
        clean, selected, _labels = parse_present_drawings(llm_text)
        assert f"- [a] {GB_T_IM_ID_0002}" in clean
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
        sys_prompt = (
            "base prompt\nDo not generate anything after the reference section."
        )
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
        assert "Do not generate anything after the reference section." not in updated
        assert "Required response order" in updated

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
            (
                "Answer text\n<present_drawings>\n"
                f"- [a] {GB_T_IM_ID_0002} | title\n"
                "</present_drawings>"
            ),
            whitelist=whitelist,
        )
        assert f"- [a] {GB_T_IM_ID_0002}" in clean
        assert raw["metadata"]["present_drawings"] == [GB_T_IM_ID_0002]


class TestAppendOffReferencesFigures:
    def test_appends_after_last_citation(self):
        text = "### References\n\n- [1] doc.pdf\n"
        lines = [f"- [a] {_IM_0001} | Fig"]
        new_text, delta = append_off_references_figures(text, lines)
        assert OFF_REFERENCES_APPEND_MARKER in new_text
        assert f"- [a] {_IM_0001}" in new_text
        assert f"- [1] doc.pdf\n\n{OFF_REFERENCES_APPEND_MARKER}" in new_text
        assert delta.startswith("\n\n" + OFF_REFERENCES_APPEND_MARKER)

    def test_stream_delta_blank_line_after_citation_without_trailing_newline(self):
        """Decision 24: delta keeps blank line when citation has no trailing newline."""
        citation = "### References\n\n- [1] MinerU_doc.md"
        lines = [f"- [a] {_IM_0001}"]
        _, delta = append_off_references_figures(citation + "\n", lines)
        joined = citation + delta
        assert f"- [1] MinerU_doc.md\n\n{OFF_REFERENCES_APPEND_MARKER}\n" in joined
        assert f"- [1] MinerU_doc.md {OFF_REFERENCES_APPEND_MARKER}" not in joined

    def test_no_references_section_no_append(self):
        text = "Answer without references."
        new_text, delta = append_off_references_figures(
            text, [f"- [a] {_IM_0001}"]
        )
        assert new_text == text
        assert delta == ""


class TestPresentDrawingsStreamWrapper:
    @pytest.mark.asyncio
    async def test_strips_tag_from_stream_chunks(self):
        raw = {
            "data": {},
            "metadata": {"drawing_candidate_whitelist": [GB_T_IM_ID_0002]},
        }

        async def source():
            yield "Answer "
            yield (
                "text<present_drawings>\n"
                f"- [a] {GB_T_IM_ID_0002}\n"
                "</present_drawings>"
            )

        wrapper = wrap_present_drawings_stream(
            source(),
            raw_data=raw,
            whitelist={GB_T_IM_ID_0002},
        )
        chunks = [chunk async for chunk in wrapper]
        joined = "".join(chunks)
        assert "Answer text" in joined
        assert f"- [a] {GB_T_IM_ID_0002}" in joined
        assert "<present_drawings>" not in joined

    @pytest.mark.asyncio
    async def test_tag_split_across_chunks(self):
        raw = {
            "data": {},
            "metadata": {"drawing_candidate_whitelist": [GB_T_IM_ID_0002]},
        }

        async def source():
            yield "Answer text"
            yield "<present_draw"
            yield (
                f"ings>\n- [a] {GB_T_IM_ID_0002}\n</present_drawings>"
            )

        wrapper = wrap_present_drawings_stream(
            source(),
            raw_data=raw,
            whitelist={GB_T_IM_ID_0002},
        )
        chunks = [chunk async for chunk in wrapper]
        joined = "".join(chunks)
        assert "Answer text" in joined
        assert f"- [a] {GB_T_IM_ID_0002}" in joined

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
            yield (
                "Answer<present_drawings>\n"
                f"- [a] {GB_T_IM_ID_0002}\n"
                "</present_drawings>"
            )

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
