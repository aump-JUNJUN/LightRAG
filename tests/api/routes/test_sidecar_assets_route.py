"""PR-2 HTTP tests for ``GET /documents/sidecar/assets`` sidecar image download.

Division of responsibility:
- PR-1 ``enrich_raw_data_attachments`` adds ``attachments`` metadata to ``/query``
  responses (``im_id``, ``doc_id``, relative ``path``) without embedding image bytes.
- PR-2 exposes this route so clients perform a second authenticated GET with
  ``?doc_id=&im_id=`` and receive on-disk jpg/png bytes via ``FileResponse``.

What these tests cover (no real LLM / vector store):
- Full FastAPI stack through ``document_routes.get_sidecar_asset``
- ``MagicMock`` LightRAG with injected ``FakeFullDocs`` for GB/T sidecar resolution
- Golden 200 + ``image/*``, unknown im-id 404, OpenAPI declaration, missing sidecar 404

Dependencies:
- ``tests/sidecar/conftest_query_attachments.py`` GB/T parsed sidecar fixture
- ``@pytest.mark.offline`` — no network or external LLM

Run::

    python -m pytest tests/api/routes/test_sidecar_assets_route.py -v
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from tests.sidecar.conftest_query_attachments import (
    FakeFullDocs,
    GB_T_DOC_ID,
    GB_T_IM_ID_0002,
    GB_T_PARSED_DIR,
)

# Same env isolation pattern as test_query_stream_routes (avoids 401 from import order).
_ENV_VARS_TO_ISOLATE = (
    "LLM_BINDING",
    "EMBEDDING_BINDING",
    "AUTH_ACCOUNTS",
    "TOKEN_SECRET",
    "LIGHTRAG_API_KEY",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Put the API in open-access mode with minimal bindings for each test case.

    ``create_app`` reads env at import time; if auth was configured earlier in the
    process, TestClient requests may return 401 unless we reset those flags.
    """
    for var in _ENV_VARS_TO_ISOLATE:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_BINDING", "ollama")
    monkeypatch.setenv("EMBEDDING_BINDING", "ollama")
    monkeypatch.setenv("AUTH_ACCOUNTS", "")
    monkeypatch.setenv("TOKEN_SECRET", "")
    monkeypatch.setenv("LIGHTRAG_API_KEY", "")

    auth_module = sys.modules.get("lightrag.api.auth")
    if auth_module is not None:
        monkeypatch.setattr(auth_module.auth_handler, "accounts", {}, raising=False)
    utils_api_module = sys.modules.get("lightrag.api.utils_api")
    if utils_api_module is not None:
        monkeypatch.setattr(utils_api_module, "auth_configured", False, raising=False)


def _build_client(sidecar_uri: str) -> TestClient:
    """Build a TestClient whose LightRAG mock exposes only ``full_docs``.

    Args:
        sidecar_uri: ``sidecar_location`` stored in ``FakeFullDocs``, shared with PR-1 tests.

    Returns:
        TestClient ready to call ``GET /documents/sidecar/assets``.

    Note:
        Patches ``LightRAG`` so ``create_app`` skips real storage initialization; only
        ``full_docs`` is consulted by ``resolve_drawing_asset_file``.
    """
    original_argv = sys.argv.copy()
    try:
        sys.argv = ["lightrag-server"]
        from lightrag.api.config import parse_args
        from lightrag.api.lightrag_server import create_app

        args = parse_args()
        mock_rag = MagicMock()
        mock_rag.full_docs = FakeFullDocs(sidecar_uri)

        with patch("lightrag.api.lightrag_server.LightRAG", return_value=mock_rag):
            return TestClient(create_app(args))
    finally:
        sys.argv = original_argv


@pytest.mark.offline
class TestSidecarAssetsRoute:
    """Behavioral checks for ``GET /documents/sidecar/assets`` (PR-2)."""

    def test_serves_golden_jpg(self, gb_t_sidecar_uri):
        """Happy path: known (doc_id, im_id) returns real jpg bytes from the GB/T fixture.

        Uses ``GB_T_IM_ID_0002`` (``image-ffda008de9ce.jpg``). Asserts HTTP 200,
        ``Content-Type`` starts with ``image/``, and body length > 100 bytes.
        """
        client = _build_client(gb_t_sidecar_uri)
        response = client.get(
            "/documents/sidecar/assets",
            params={"doc_id": GB_T_DOC_ID, "im_id": GB_T_IM_ID_0002},
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("image/")
        assert len(response.content) > 100

    def test_missing_asset_returns_404(self, gb_t_sidecar_uri):
        """Unknown im-id with a valid doc_id returns 404 (resolve yields None)."""
        client = _build_client(gb_t_sidecar_uri)
        response = client.get(
            "/documents/sidecar/assets",
            params={
                "doc_id": GB_T_DOC_ID,
                "im_id": "im-deadbeefdeadbeefdeadbeefdeadbeef-9999",
            },
        )
        assert response.status_code == 404

    def test_openapi_declares_route(self, gb_t_sidecar_uri):
        """OpenAPI spec must list ``/documents/sidecar/assets`` for client discovery."""
        client = _build_client(gb_t_sidecar_uri)
        spec = client.get("/openapi.json").json()
        assert "/documents/sidecar/assets" in spec.get("paths", {})

    def test_skips_when_fixture_missing(self):
        """When sidecar_location is invalid, the route returns 404 instead of 500.

        Skips if the GB/T disk fixture is present (this case targets the no-sidecar path).
        Uses ``file:///nonexistent/path/`` as ``sidecar_location``.
        """
        if GB_T_PARSED_DIR.is_dir():
            pytest.skip("GB/T fixture present")
        client = _build_client("file:///nonexistent/path/")
        response = client.get(
            "/documents/sidecar/assets",
            params={"doc_id": GB_T_DOC_ID, "im_id": GB_T_IM_ID_0002},
        )
        assert response.status_code == 404
