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

_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"



@pytest.mark.offline
class TestImIdHelpers:
    #判断im_id是否有效
    def test_is_im_id_valid(self):
        assert is_im_id(_IM_0001)
        assert is_im_id(GB_T_IM_ID_0002)
    
    #判断im_id是否无效
    def test_is_im_id_rejects_garbage(self):
        assert not is_im_id("")
        assert not is_im_id("图1")
        assert not is_im_id("doc-abc-chunk-1")

    #根据im_id获取doc_id
    def test_doc_id_from_im_id(self):
        assert doc_id_from_im_id(_IM_0001) == GB_T_DOC_ID

    #根据chunk_id获取doc_id
    def test_doc_id_from_chunk_id(self):
        assert (
            doc_id_from_chunk_id(f"{GB_T_DOC_ID}-chunk-017") == GB_T_DOC_ID
        )
        assert (
            doc_id_from_chunk_id(f"{GB_T_DOC_ID}-mm-drawing-000")
            == GB_T_DOC_ID
        )



@pytest.mark.offline
class TestCollectImIds:
    def test_entity_name_im_id(self):
        entities = [{"entity_name": _IM_0001}]
        assert collect_im_ids_from_entities(entities) == {_IM_0001}

    def test_chunk_content_drawing_tags(self):
        content = (
            f'<drawing id="{_IM_0001}" format="jpg"/> '
            f'<drawing id="{GB_T_IM_ID_0002}" format="jpg"/>'
        )
        chunks = [{"content": content}]
        found = collect_im_ids_from_chunk_content(chunks)
        assert found == {_IM_0001, GB_T_IM_ID_0002}

    def test_chunk_content_no_drawing(self):
        assert collect_im_ids_from_chunk_content([{"content": "plain text"}]) == set()

    def test_sidecar_id_on_mm_chunk(self):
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
        im_ids = {_IM_0001, GB_T_IM_ID_0002}
        mapping = build_im_to_doc_map(im_ids)
        assert mapping[_IM_0001] == GB_T_DOC_ID
        assert mapping[GB_T_IM_ID_0002] == GB_T_DOC_ID
