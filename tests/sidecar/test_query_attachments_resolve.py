"""Layer 2: sidecar / drawings.json resolution (uses GB/T fixture on disk).

PR-1 的 L2 层单测：在 L1 已得到 im-id 之后，通过 sidecar URI 读取
``*.drawings.json``，把 im-id 解析成可访问的图片路径和 attachment 字段。

覆盖范围：
- ``load_drawings_index`` — 从 sidecar 目录加载 im-id → 元数据 索引
- ``resolve_asset_path`` — 把 drawings.json 里的相对 path 拼成磁盘绝对路径
- ``resolve_single_drawing`` — 单张图 → 完整 attachment 字典（含 title/heading）
- ``resolve_drawing_asset_file`` — 经 ``full_docs`` 查 sidecar_location 的异步入口

依赖 GB/T 70.3 parsed sidecar fixture（``gb_t_sidecar_uri``）；缺失时相关用例会 skip。
Golden 目标图：``GB_T_IM_ID_0002``（内六角沉头螺钉头部尺寸标注图）。
"""

from __future__ import annotations

import json

import pytest

from lightrag.sidecar.query_attachments import (
    clear_drawings_index_cache,
    load_drawings_index,
    resolve_asset_path,
    resolve_single_drawing,
)
from tests.sidecar.conftest_query_attachments import (
    FakeFullDocs,
    GB_T_DOC_ID,
    GB_T_IM_ID_0002,
    GB_T_IM_0002_TITLE,
    GB_T_JPG_SUFFIX,
    GB_T_PARSED_DIR,
)

# 与 collect / conftest 共用 doc hash；_IM_0001 在 GB/T drawings.json 里也存在
_DOC_HASH = "116da71bde652ed78cf28934d0712aa6"
_IM_0001 = f"im-{_DOC_HASH}-0001"


@pytest.fixture(autouse=True)
def _clear_drawings_cache():
    """每个用例前后清空 drawings.json 进程内缓存，避免测试间互相污染。"""
    clear_drawings_index_cache()
    yield
    clear_drawings_index_cache()


@pytest.mark.offline
class TestDrawingsResolve:
    """sidecar 读盘解析：drawings.json 索引 → 相对路径 → attachment 结构。"""

    def test_load_drawings_index(self, gb_t_sidecar_uri):
        """``load_drawings_index`` 应返回以 im-id 为 key 的字典，且 golden 图 path 含 jpg 后缀。"""
        index = load_drawings_index(gb_t_sidecar_uri)
        assert _IM_0001 in index
        assert GB_T_IM_ID_0002 in index
        assert GB_T_JPG_SUFFIX in index[GB_T_IM_ID_0002]["path"]

    def test_resolve_path_ffda008de9ce(self, gb_t_sidecar_uri):
        """``resolve_asset_path`` 把 index 里的相对 path 解析为真实存在的本地文件。"""
        index = load_drawings_index(gb_t_sidecar_uri)
        rel = index[GB_T_IM_ID_0002]["path"]
        asset = resolve_asset_path(gb_t_sidecar_uri, rel)
        assert asset is not None
        assert asset.name == GB_T_JPG_SUFFIX
        assert asset.is_file()

    def test_resolve_single_drawing_golden(self, gb_t_sidecar_uri):
        """Golden：``resolve_single_drawing`` 对 im-0002 产出完整 attachment（含 title/heading）。"""
        index = load_drawings_index(gb_t_sidecar_uri)
        item = resolve_single_drawing(
            im_id=GB_T_IM_ID_0002,
            doc_id=GB_T_DOC_ID,
            sidecar_uri=gb_t_sidecar_uri,
            drawings_index=index,
        )
        assert item is not None
        assert item["im_id"] == GB_T_IM_ID_0002
        assert item["doc_id"] == GB_T_DOC_ID
        assert item["type"] == "drawing"
        assert GB_T_JPG_SUFFIX in item["path"]
        assert item["title"] == GB_T_IM_0002_TITLE
        assert item["heading"] == "4.1 型式尺寸"

    @pytest.mark.asyncio
    async def test_resolve_drawing_asset_file_golden(self, gb_t_sidecar_uri):
        """异步入口：经 ``FakeFullDocs`` 查 doc → sidecar_uri，再返回 (Path, media_type)。"""
        from lightrag.sidecar.query_attachments import resolve_drawing_asset_file

        resolved = await resolve_drawing_asset_file(
            GB_T_DOC_ID,
            GB_T_IM_ID_0002,
            FakeFullDocs(gb_t_sidecar_uri),
        )
        assert resolved is not None
        asset_path, media_type = resolved
        assert asset_path.name == GB_T_JPG_SUFFIX
        assert media_type == "image/jpeg"

    def test_missing_im_id_skipped(self, gb_t_sidecar_uri):
        """边界：drawings.json 中不存在的 im-id 应返回 None，不抛异常。"""
        index = load_drawings_index(gb_t_sidecar_uri)
        assert (
            resolve_single_drawing(
                im_id="im-deadbeefdeadbeefdeadbeefdeadbeef-9999",
                doc_id=GB_T_DOC_ID,
                sidecar_uri=gb_t_sidecar_uri,
                drawings_index=index,
            )
            is None
        )

    def test_missing_sidecar_returns_empty_index(self):
        """边界：sidecar_uri 为 None 或不可解析的远程 URI 时，索引应为空 dict。"""
        assert load_drawings_index(None) == {}
        assert load_drawings_index("s3://bucket/x/") == {}

    def test_missing_jpg_skipped(self, gb_t_sidecar_uri, tmp_path):
        """边界：index 里有记录但磁盘上 jpg 不存在时，``verify_file=True`` 应返回 None。"""
        # 故意构造 index 指向不存在的相对 path（不依赖 tmp_path 写文件）
        index = {
            _IM_0001: {
                "id": _IM_0001,
                "format": "jpg",
                "path": "missing.blocks.assets/no-such-file.jpg",
            }
        }
        assert (
            resolve_single_drawing(
                im_id=_IM_0001,
                doc_id=GB_T_DOC_ID,
                sidecar_uri=gb_t_sidecar_uri,
                drawings_index=index,
            )
            is None
        )

    def test_drawings_json_readable(self):
        """Fixture 自检：GB/T parsed 目录下存在 ``*.drawings.json`` 且含 ``drawings`` 键。"""
        if not GB_T_PARSED_DIR.is_dir():
            pytest.skip("GB/T fixture missing")
        drawings_files = list(GB_T_PARSED_DIR.glob("*.drawings.json"))
        assert drawings_files
        payload = json.loads(drawings_files[0].read_text(encoding="utf-8"))
        assert "drawings" in payload
