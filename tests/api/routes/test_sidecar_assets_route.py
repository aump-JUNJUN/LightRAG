"""PR-2 HTTP 单测：``GET /documents/sidecar/assets`` 原图路由。

背景（与 PR-1 / query_routes 的分工）：
- PR-1 ``enrich_raw_data_attachments`` 在 ``/query`` 响应里写入 ``attachments`` **元数据**
  （``im_id``、``doc_id``、sidecar 内相对 ``path`` 等），**不含**图片字节。
- PR-2 本路由供浏览器 / WebUI 在拿到 metadata 后，用
  ``?doc_id=&im_id=`` **二次 GET**，服务端读磁盘 jpg/png 并以 ``FileResponse`` 返回。

本文件测什么（不启动真实 LLM / 向量库）：
- 用 ``TestClient(create_app())`` 走完整 FastAPI 栈（``document_routes.get_sidecar_asset``）。
- 用 ``MagicMock`` 替换 ``LightRAG`` 实例，仅注入 ``full_docs``（``FakeFullDocs``），
  使 ``resolve_drawing_asset_file`` 能解析 GB/T 70.3 真 sidecar 路径。
- 覆盖：golden 200 + ``image/*``、不存在 im-id 404、OpenAPI 声明、无 fixture 时 404。

依赖：
- ``tests/sidecar/conftest_query_attachments.py`` 的 GB/T parsed sidecar fixture
  （``contributor/inputs/__parsed__/...GB_T_70.3....parsed/``）。
- 标记 ``@pytest.mark.offline``：无网络、无外部 LLM。

运行::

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

# 与 test_query_stream_routes 等同族：隔离 auth / binding，避免 import 顺序导致 401。
_ENV_VARS_TO_ISOLATE = (
    "LLM_BINDING",
    "EMBEDDING_BINDING",
    "AUTH_ACCOUNTS",
    "TOKEN_SECRET",
    "LIGHTRAG_API_KEY",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """每个用例前把 API 置于「开放访问 + 最小 binding」环境。

    ``create_app`` 会读 env；若其它测试先 import 了 ``auth`` 模块，
    需把 ``auth_configured`` 置 False，否则 TestClient 请求可能 401。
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
    """构造带 mock ``LightRAG`` 的 FastAPI TestClient。

    Args:
        sidecar_uri: 写入 ``FakeFullDocs`` 的 ``sidecar_location``，
            与 PR-1 resolve/enrich 测试使用同一 GB/T URI。

    Returns:
        可对 ``/documents/sidecar/assets`` 发 GET 的 ``TestClient``。

    Note:
        ``patch LightRAG`` 避免 ``create_app`` 初始化真实存储；仅 ``full_docs``
        被 ``get_sidecar_asset`` 使用（``resolve_drawing_asset_file`` 查 doc 记录）。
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
    """``GET /documents/sidecar/assets`` 行为验收（PR-2 document_routes 段）。"""

    def test_serves_golden_jpg(self, gb_t_sidecar_uri):
        """Happy path：已知存在的 (doc_id, im_id) 返回真 jpg 字节。

        使用 GB/T fixture 中 ``GB_T_IM_ID_0002``（``image-ffda008de9ce.jpg`` 对应文件）。
        断言：
        - HTTP 200
        - ``Content-Type`` 以 ``image/`` 开头（``media_type_for_drawing_format``）
        - body 长度 > 100（确认真读盘，而非空响应）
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
        """负例：im_id 在 drawings.json 中不存在 → 404。

        doc_id 仍合法，仅 im_id 为伪造序列号 ``...-9999``，
        ``resolve_drawing_asset_file`` 应返回 ``None``，路由抛 ``HTTPException(404)``。
        """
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
        """契约：OpenAPI spec 必须暴露 ``/documents/sidecar/assets``。

        PR-2 提交后 ``/openapi.json`` 应含该 path，便于 Swagger / 前端代码生成发现拉图 API。
        """
        client = _build_client(gb_t_sidecar_uri)
        spec = client.get("/openapi.json").json()
        assert "/documents/sidecar/assets" in spec.get("paths", {})

    def test_skips_when_fixture_missing(self):
        """无 GB/T 磁盘 fixture 时的降级行为：sidecar 不可解析 → 404。

        若 ``GB_T_PARSED_DIR`` 存在则 ``skip``（该用例专测「无 sidecar」环境）。
        使用 ``file:///nonexistent/path/`` 作为 ``sidecar_location``，
        验证路由不会 500，而是干净 404。
        """
        if GB_T_PARSED_DIR.is_dir():
            pytest.skip("GB/T fixture present")
        client = _build_client("file:///nonexistent/path/")
        response = client.get(
            "/documents/sidecar/assets",
            params={"doc_id": GB_T_DOC_ID, "im_id": GB_T_IM_ID_0002},
        )
        assert response.status_code == 404
