"""Collect attribution helpers + ordered collect for the abc Index path.

Layers:

- **Layer A** — control-variable checks on the three low-level helpers
  (content tags / KG entity names / sidecar). These helpers still exist;
  the live Index path does **not** use the entity helper.
- **Layer B** — ``collect_im_ids_ordered``: walk chunks in **retrieval list
  order**; within each chunk, **figure_chunk (sidecar) → text_chunk
  (content ``<drawing>`` tags)**; dedupe; **no KG-entity pass**.
- **Layer C** — ``build_drawing_candidates`` follows ordered collect +
  ``top_k`` / ``drawings.json`` title resolution.

Offline repro (no WebUI / no server)::

    pytest tests/sidecar/test_collect_pass_attribution.py -v

Helper names (historical Pass 1/2/3; Layer A only):

- **Pass 1 / text_chunk**: ``collect_im_ids_from_chunk_content`` —
  ``<drawing id="im-…">`` in chunk text.
- **Pass 2 / entity**: ``collect_im_ids_from_entities`` — KG
  ``entity_name`` is an ``im-…`` id (not used by ordered Index collect).
- **Pass 3 / figure_chunk**: ``collect_im_ids_from_sidecar_records`` —
  persisted chunk ``sidecar`` drawing refs / primary id.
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


# GB/T 70.3 doc hash — shared with conftest / dickens-part1 fixtures
_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"
_IM_0002 = GB_T_IM_ID_0002
_IM_0003 = f"im-{_DOC_HASH}-0003"
_IM_0008 = f"im-{_DOC_HASH}-0008"  # common pure Route A example (e.g. gauge)


# Chunk-id shapes: prose (weak / text tags) vs mm-drawing (strong / sidecar)
_CHUNK_PROSE = f"{GB_T_DOC_ID}-chunk-017"
_CHUNK_MM = f"{GB_T_DOC_ID}-mm-drawing-000"


# Block sidecar: type=block — figure_chunk helper must not yield drawing ids
_BLOCK_SIDECAR = {
    "type": "block",
    "id": "block-1",
    "refs": [{"type": "block", "id": "block-1"}],
}


# Typical Route A body: has [Image Name], no im-id string after render
_ROUTE_A_CONTENT = (
    "[Image Name]内六角沉头螺钉尺寸示意图\n"
    "[Image Type]Illustration\n\n"
    "VLM description without im-id in rendered text."
)


def _sidecar_records(raw: dict, records: dict[str, dict]) -> list[dict | None]:
    """Map fake KV records onto chunks in ``raw_data`` order (Pass 3 input)."""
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
    """Run Pass 1/2/3 helpers separately (unmerged attribution)."""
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
    """Layer A: one helper contributes; the other two stay empty."""

    def test_pass1_only_from_chunk_drawing_tags(self):
        """Pass 1 only: prose ``<drawing id=``; no im entity; block sidecar."""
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
        """Pass 2 only: Route A body (no tag); entity name is im-id; block sidecar."""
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
        """Pass 3 only: no content tag, no im entity; sidecar.type=drawing."""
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
        """Route A: Pass 2 + Pass 3 hit; Pass 1 empty (not weak-route-only)."""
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
    """Layer B: retrieval chunk order × per-chunk figure_chunk→text_chunk (no entity)."""

    def test_entity_pass2_not_collected(self):
        """KG entity im-ids are omitted from ``collect_im_ids_ordered``."""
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
        """Within one chunk: figure_chunk (sidecar) ids before text_chunk tags."""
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
        """Across chunks: tag order follows the retrieval ``chunks`` list order."""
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
        """``collect_im_ids`` (set union, still includes entities) has no order."""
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
    """Layer C: menu candidates follow ordered collect, top_k, and drawings.json titles."""

    @pytest.mark.asyncio
    async def test_candidates_follow_collect_im_ids_ordered(self, gb_t_sidecar_uri):
        """Candidate order matches ``collect_im_ids_ordered`` (entity ids ignored)."""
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
        """``top_k`` keeps the first k ids from the ordered candidate list."""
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
        """Content-tag id resolves ``[Image Name]`` title from ``drawings.json``."""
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
