"""Golden /query integration tests for PR-4 llm_select attachments."""

from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"
_IM_0003 = f"im-{_DOC_HASH}-0003"


@pytest.fixture
def query_client():
    original_argv = sys.argv.copy()
    sys.argv = ["lightrag-server"]
    from lightrag.api.config import parse_args
    from lightrag.api.lightrag_server import create_app

    args = parse_args()
    mock_rag = MagicMock()

    async def _fake_aquery(*a, **kw):
        query = a[0] if a else kw.get("query", "")
        if "参考文献" in query:
            attachments = []
            response = "参考文献包括 GB/T 3098.1 等。"
        else:
            attachments = [
                {
                    "im_id": _IM_0001,
                    "doc_id": f"doc-{_DOC_HASH}",
                    "type": "drawing",
                    "format": "jpg",
                    "path": "a.blocks.assets/x1.jpg",
                    "title": "Figure 1",
                },
                {
                    "im_id": _IM_0003,
                    "doc_id": f"doc-{_DOC_HASH}",
                    "type": "drawing",
                    "format": "jpg",
                    "path": "a.blocks.assets/x3.jpg",
                    "title": "Figure 3",
                },
            ]
            response = "部分螺纹螺钉的型式应按图 1～图 4 规定。"

        return {
            "llm_response": {
                "is_streaming": False,
                "content": response,
            },
            "data": {
                "references": [{"reference_id": "1", "file_path": "/doc.pdf"}],
                "attachments": attachments,
            },
            "metadata": {"present_drawings": [a["im_id"] for a in attachments]},
        }

    mock_rag.aquery_llm = MagicMock(side_effect=_fake_aquery)
    with patch("lightrag.api.lightrag_server.LightRAG", return_value=mock_rag):
        client = TestClient(create_app(args))
    try:
        yield client
    finally:
        sys.argv = original_argv


class TestQueryGoldenAttachments:
    def test_dimensions_query_returns_subset_attachments(self, query_client):
        response = query_client.post(
            "/query",
            json={
                "query": "部分螺纹螺钉的型式尺寸如何规定？",
                "mode": "hybrid",
                "include_references": True,
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["response"].startswith("部分螺纹螺钉")
        attachments = payload["attachments"]
        assert len(attachments) == 2
        assert {item["im_id"] for item in attachments} == {_IM_0001, _IM_0003}

    def test_bibliography_query_returns_zero_attachments(self, query_client):
        response = query_client.post(
            "/query",
            json={
                "query": "内六角沉头螺钉的参考文献有哪些？",
                "mode": "hybrid",
                "include_references": True,
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert "参考文献" in payload["response"]
        assert payload["attachments"] == []
