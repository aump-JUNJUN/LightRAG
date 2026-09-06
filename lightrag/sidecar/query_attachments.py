"""Query-time sidecar join: collect drawing ``im-id`` values from retrieval
``raw_data`` and resolve them to on-disk asset paths via ``drawings.json``.

PR-1~3: scan retrieval ``raw_data`` and enrich ``data.attachments`` (full set).

PR-4+: ``<present_drawings>`` parsing and subset enrich via ``include_im_ids``.
Live llm_select path uses ``index_figures_on_chunks`` + ``*_llm_select`` prompts
(Figure List), not the drawing-menu helpers below.

Legacy (unused by ``operate.py`` kg/naive): ``build_drawing_candidates``,
``format_drawing_menu_for_prompt``, ``append_drawing_menu_to_sys_prompt`` —
kept for tests / local debug; cleanup can be a follow-up.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lightrag.chunk_schema import normalize_chunk_sidecar
from lightrag.utils import get_env_value, logger
from lightrag.utils_pipeline import (
    resolve_sidecar_uri,
    sidecar_assets_dir_for_uri,
    sidecar_modality_path,
)

if TYPE_CHECKING:
    from lightrag.base import BaseKVStorage

# im-{doc_hash}-{seq}, e.g. im-116da71bde652ed78cf28934d0712aa6-0002
IM_ID_RE = re.compile(r"^im-(?P<doc_hash>[a-f0-9]+)-(?P<seq>\d+)$")
DRAWING_TAG_RE = re.compile(
    r'<drawing\b[^>]*\bid="(im-[^"]+)"',
    flags=re.IGNORECASE,
)
PRESENT_DRAWINGS_TAG_RE = re.compile(
    r"<present_drawings>\s*([^<]*?)\s*</present_drawings>",
    flags=re.IGNORECASE | re.DOTALL,
)

AttachmentDict = dict[str, Any]
DrawingCandidateDict = dict[str, Any]

DEFAULT_ATTACHMENT_CANDIDATE_TOP_K = 8

PRESENT_DRAWINGS_METADATA_KEY = "present_drawings"
DRAWING_CANDIDATE_WHITELIST_KEY = "drawing_candidate_whitelist"
FIGURE_LABEL_INDEX_KEY = "figure_label_index"
DEFERRED_ATTACHMENT_ENRICH_KEY = "deferred_attachment_enrich"
OFF_REFERENCES_APPEND_MARKER = "模型未声明，检索图如下所示："
NO_FIGURES_LIST_PLACEHOLDER = "(No figures in this retrieval.)"

PRESENT_DRAWINGS_FIGURE_LINE_RE = re.compile(
    r"^\-\s*\[([a-z]+)\]\s+(im-[^\s|]+)(?:\s*\|\s*(.+))?$",
    flags=re.MULTILINE,
)

_PRESENT_DRAWINGS_OPEN = "<present_drawings>"
_STREAM_HOLDBACK_CHARS = len(_PRESENT_DRAWINGS_OPEN) + 40

# Per-sidecar-uri cache for drawings.json payloads (process-local, read-only).
_drawings_index_cache: dict[str, dict[str, Any]] = {}


def is_im_id(value: str | None) -> bool:
    """Return True when *value* matches the canonical drawing id form."""
    if not value or not isinstance(value, str):
        return False
    return IM_ID_RE.match(value.strip()) is not None


def doc_id_from_im_id(im_id: str) -> str | None:
    """Derive ``doc-{hash}`` from ``im-{hash}-{seq}``."""
    match = IM_ID_RE.match(im_id.strip())
    if not match:
        return None
    return f"doc-{match.group('doc_hash')}"


def doc_id_from_chunk_id(chunk_id: str | None) -> str | None:
    """Parse ``doc-{hash}-…`` prefix from a chunk id."""
    if not chunk_id or not isinstance(chunk_id, str):
        return None
    if chunk_id.startswith("doc-"):
        rest = chunk_id[4:]
        dash = rest.find("-")
        if dash == -1:
            return chunk_id
        return f"doc-{rest[:dash]}"
    return None


def collect_im_ids_from_entities(entities: list[dict[str, Any]]) -> set[str]:
    """Collect drawing ids from KG entity names."""
    found: set[str] = set()
    for entity in entities:
        name = entity.get("entity_name") or entity.get("entity") or ""
        if is_im_id(name):
            found.add(name.strip())
    return found


def collect_im_ids_from_chunk_content(chunks: list[dict[str, Any]]) -> set[str]:
    """Collect drawing ids embedded in chunk ``content`` as ``<drawing …/>`` tags."""
    found: set[str] = set()
    for chunk in chunks:
        content = chunk.get("content") or ""
        if not content:
            continue
        for match in DRAWING_TAG_RE.finditer(content):
            im_id = match.group(1).strip()
            if is_im_id(im_id):
                found.add(im_id)
    return found


def collect_im_ids_from_sidecar_records(
    chunk_records: list[dict[str, Any] | None],
) -> set[str]:
    """Collect drawing ids from persisted chunk ``sidecar`` metadata."""
    found: set[str] = set()
    for record in chunk_records:
        if not record:
            continue
        sidecar = normalize_chunk_sidecar(record)
        if not sidecar:
            continue
        for ref in sidecar.get("refs") or []:
            if ref.get("type") == "drawing" and is_im_id(ref.get("id")):
                found.add(ref["id"])
        if sidecar.get("type") == "drawing" and is_im_id(sidecar.get("id")):
            found.add(sidecar["id"])
    return found


def collect_im_ids(
    raw_data: dict[str, Any],
    chunk_records_by_id: dict[str, dict[str, Any] | None] | None = None,
) -> set[str]:
    """Gather all drawing im-ids referenced by the current retrieval ``raw_data``."""
    data = raw_data.get("data") or {}
    entities = data.get("entities") or []
    chunks = data.get("chunks") or []

    found = collect_im_ids_from_entities(entities)
    found.update(collect_im_ids_from_chunk_content(chunks))

    if chunk_records_by_id:
        records = [
            chunk_records_by_id.get(chunk.get("chunk_id") or "")
            for chunk in chunks
            if chunk.get("chunk_id")
        ]
        found.update(collect_im_ids_from_sidecar_records(records))

    return found


def collect_im_ids_ordered(
    raw_data: dict[str, Any],
    chunk_records_by_id: dict[str, dict[str, Any] | None] | None = None,
) -> list[str]:
    """Gather drawing im-ids in chunk retrieval order (P3→P1 per chunk, deduped)."""
    data = raw_data.get("data") or {}
    chunks = data.get("chunks") or []
    ordered: list[str] = []
    seen: set[str] = set()

    def _append(im_id: str) -> None:
        im_id = im_id.strip()
        if is_im_id(im_id) and im_id not in seen:
            seen.add(im_id)
            ordered.append(im_id)

    for chunk in chunks:
        record = None
        if chunk_records_by_id:
            record = chunk_records_by_id.get(chunk.get("chunk_id") or "")
        for im_id in collect_im_ids_from_chunk_p3_then_p1(chunk, record):
            _append(im_id)

    return ordered


@dataclass
class IndexFiguresResult:
    """Output of chunk-centric figure indexing (abc scheme)."""

    chunks: list[dict[str, Any]]
    figure_label_index: dict[str, str] = field(default_factory=dict)
    figure_list_str: str = NO_FIGURES_LIST_PLACEHOLDER
    figure_reference_lines: list[str] = field(default_factory=list)
    whitelist: set[str] = field(default_factory=set)
    im_id_to_title: dict[str, str | None] = field(default_factory=dict)


def _figure_label_for_index(index: int) -> str:
    """Map 0-based index to a, b, …, z, aa, ab, …"""
    n = index + 1
    chars: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("a") + rem))
    return "".join(reversed(chars))


def collect_im_ids_from_chunk_p3_then_p1(
    chunk: dict[str, Any],
    chunk_record: dict[str, Any] | None,
) -> list[str]:
    """
    Collect drawing im-ids for one chunk (deduped, order preserved).
    Output
    ------
    A list of canonical im-ids, e.g.::
        ["im-<doc_hash>-0001", "im-<doc_hash>-0002"]
    Empty list when the chunk has no resolvable drawing refs/tags.
    Each id appears at most once; first-seen order wins.
    Collection order (this PR)
    --------------------------
    1. **figure_chunk** (sidecar): ``chunk_record["sidecar"]`` —
       ``refs`` with ``type=="drawing"``, then primary id if the chunk itself
       is a drawing.
    2. **text_chunk** (content): ``<drawing id="im-…">`` tags in
       ``chunk["content"]``.
    Compared to the earlier multi-pass collect
    (text_chunk → KG entity → figure_chunk), this path **drops the KG/entity
    pass** and uses **figure_chunk → text_chunk** only.
    """
    ordered: list[str] = []
    seen: set[str] = set()

    def _append(im_id: str | None) -> None:
        if not im_id or not is_im_id(im_id):
            return
        im_id = im_id.strip()
        if im_id not in seen:
            seen.add(im_id)
            ordered.append(im_id)

    if chunk_record:
        sidecar = normalize_chunk_sidecar(chunk_record)
        if sidecar:
            for ref in sidecar.get("refs") or []:
                if ref.get("type") == "drawing":
                    _append(ref.get("id"))
            if sidecar.get("type") == "drawing":
                _append(sidecar.get("id"))

    content = chunk.get("content") or ""
    for match in DRAWING_TAG_RE.finditer(content):
        _append(match.group(1))

    return ordered


def _drawing_title_from_entry(entry: dict[str, Any]) -> str | None:
    analysis = entry.get("llm_analyze_result")
    if isinstance(analysis, dict):
        name = analysis.get("name")
        if name:
            return str(name).strip() or None
    return None


def format_figure_list_str(
    figure_label_index: dict[str, str],
    im_id_to_title: dict[str, str | None],
) -> str:
    if not figure_label_index:
        return NO_FIGURES_LIST_PLACEHOLDER
    lines: list[str] = []
    for label in sorted(figure_label_index.keys(), key=_figure_label_sort_key):
        im_id = figure_label_index[label]
        title = im_id_to_title.get(im_id)
        if title:
            lines.append(f"[{label}] {im_id} | {title}")
        else:
            lines.append(f"[{label}] {im_id}")
    return "\n".join(lines)


def format_figure_reference_lines(
    figure_label_index: dict[str, str],
    im_id_to_title: dict[str, str | None],
) -> list[str]:
    lines: list[str] = []
    for label in sorted(figure_label_index.keys(), key=_figure_label_sort_key):
        im_id = figure_label_index[label]
        title = im_id_to_title.get(im_id)
        if title:
            lines.append(f"- [{label}] {im_id} | {title}")
        else:
            lines.append(f"- [{label}] {im_id}")
    return lines


def _figure_label_sort_key(label: str) -> tuple[int, str]:
    return (len(label), label)


async def _resolve_indexable_im_id(
    im_id: str,
    im_to_doc: dict[str, str],
    full_docs_db: BaseKVStorage,
    drawings_cache: dict[str, dict[str, Any]],
) -> tuple[bool, str | None]:
    """Return (indexable, title) for one im-id using drawings.json metadata only."""
    doc_id = im_to_doc.get(im_id) or doc_id_from_im_id(im_id)
    if not doc_id:
        return False, None
    doc_record = await full_docs_db.get_by_id(doc_id)
    if not doc_record:
        return False, None
    sidecar_uri = doc_record.get("sidecar_location")
    if not sidecar_uri:
        return False, None
    if sidecar_uri not in drawings_cache:
        drawings_cache[sidecar_uri] = load_drawings_index(sidecar_uri)
    entry = drawings_cache[sidecar_uri].get(im_id)
    if not isinstance(entry, dict):
        return False, None
    if not str(entry.get("path") or "").strip():
        return False, None
    return True, _drawing_title_from_entry(entry)


async def index_figures_on_chunks(
    truncated_chunks: list[dict[str, Any]],
    text_chunks_db: BaseKVStorage | None,
    full_docs_db: BaseKVStorage | None,
) -> IndexFiguresResult:
    """
    Index retrievable figures on truncated chunks and assign letter labels.
    Output (``IndexFiguresResult``)
    -------------------------------
    - ``chunks``: same chunks with ``figure_ids`` set to letter labels
      (e.g. ``["a", "b"]``); empty list when no indexable figures.
    - ``figure_label_index``: ``{"a": "im-…", "b": "im-…", …}``
    - ``figure_list_str``: Figure List text for the LLM Context
      (``[a] im-… | name`` lines, or a no-figures placeholder).
    - ``figure_reference_lines``: Markdown lines for off-mode References
      (``- [a] im-… | name``).
    - ``whitelist``: set of indexable im-ids (declare / enrich gate).
    - ``im_id_to_title``: optional VLM/name titles from ``drawings.json``.
    Steps
    -----
    1. Load ``text_chunks`` records for the truncated chunk ids.
    2. Per chunk, collect im-ids in strong→weak order: sidecar drawing refs
       first, then ``<drawing id="…">`` tags in content (dedupe, keep order).
    3. Build ``im_id → doc_id`` for sidecar lookup.
    4. Walk im-ids in first-seen order; keep only those with a resolvable
       ``drawings.json`` entry and non-empty ``path``; assign ``a``, ``b``, …
    5. Write letter ``figure_ids`` onto each chunk and format list / reference
       lines / whitelist for downstream prompt and off append.
    """

    if not truncated_chunks:
        return IndexFiguresResult(chunks=[])

    chunk_ids = [c.get("chunk_id") for c in truncated_chunks if c.get("chunk_id")]
    chunk_records_by_id = await _fetch_chunk_records(text_chunks_db, chunk_ids)

    all_im_ids: set[str] = set()
    per_chunk_im_ids: list[list[str]] = []
    for chunk in truncated_chunks:
        record = chunk_records_by_id.get(chunk.get("chunk_id") or "")
        chunk_im_ids = collect_im_ids_from_chunk_p3_then_p1(chunk, record)
        per_chunk_im_ids.append(chunk_im_ids)
        all_im_ids.update(chunk_im_ids)

    im_to_doc = build_im_to_doc_map(all_im_ids, chunk_records_by_id, truncated_chunks)

    figure_label_index: dict[str, str] = {}
    im_id_to_label: dict[str, str] = {}
    im_id_to_title: dict[str, str | None] = {}
    whitelist: set[str] = set()
    label_count = 0
    drawings_cache: dict[str, dict[str, Any]] = {}

    if full_docs_db is not None:
        global_ordered: list[str] = []
        seen_global: set[str] = set()
        for chunk_im_ids in per_chunk_im_ids:
            for im_id in chunk_im_ids:
                if im_id in seen_global:
                    continue
                seen_global.add(im_id)
                global_ordered.append(im_id)

        for im_id in global_ordered:
            indexable, title = await _resolve_indexable_im_id(
                im_id, im_to_doc, full_docs_db, drawings_cache
            )
            if not indexable:
                continue
            label = _figure_label_for_index(label_count)
            label_count += 1
            figure_label_index[label] = im_id
            im_id_to_label[im_id] = label
            im_id_to_title[im_id] = title
            whitelist.add(im_id)

    updated_chunks: list[dict[str, Any]] = []
    for chunk, chunk_im_ids in zip(truncated_chunks, per_chunk_im_ids, strict=True):
        chunk_copy = dict(chunk)
        labels = [
            im_id_to_label[im_id]
            for im_id in chunk_im_ids
            if im_id in im_id_to_label
        ]
        chunk_copy["figure_ids"] = labels
        updated_chunks.append(chunk_copy)

    figure_list_str = format_figure_list_str(figure_label_index, im_id_to_title)
    figure_reference_lines = format_figure_reference_lines(
        figure_label_index, im_id_to_title
    )

    return IndexFiguresResult(
        chunks=updated_chunks,
        figure_label_index=figure_label_index,
        figure_list_str=figure_list_str,
        figure_reference_lines=figure_reference_lines,
        whitelist=whitelist,
        im_id_to_title=im_id_to_title,
    )


def apply_index_figures_to_raw_data(
    raw_data: dict[str, Any],
    index_result: IndexFiguresResult,
    *,
    llm_select: bool,
) -> None:
    """Write index metadata and reindexed chunks onto ``raw_data``."""
    data = raw_data.get("data")
    if not isinstance(data, dict):
        data = {}
        raw_data["data"] = data

    chunks_out: list[dict[str, Any]] = []
    for chunk in index_result.chunks:
        chunk_copy = dict(chunk)
        if not llm_select:
            chunk_copy.pop("figure_ids", None)
        chunks_out.append(chunk_copy)
    data["chunks"] = chunks_out

    metadata = raw_data.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        raw_data["metadata"] = metadata
    metadata[FIGURE_LABEL_INDEX_KEY] = dict(index_result.figure_label_index)
    metadata[DRAWING_CANDIDATE_WHITELIST_KEY] = sorted(index_result.whitelist)
    metadata["figure_reference_lines"] = list(index_result.figure_reference_lines)
    metadata["figure_list_str"] = index_result.figure_list_str


async def audit_after_index_figures(
    raw_data: dict[str, Any],
    text_chunks_db: BaseKVStorage | None,
    index_result: IndexFiguresResult,
    *,
    query: str | None = None,
) -> None:
    """Write collect audit JSONL after figure indexing (replaces menu-triggered audit)."""
    from lightrag.sidecar.attachment_audit import audit_index_figures_collect

    await audit_index_figures_collect(
        raw_data,
        text_chunks_db,
        whitelist=index_result.whitelist,
        figure_label_index=index_result.figure_label_index,
        query=query,
    )


def parse_present_drawings(text: str) -> tuple[str, list[str], list[str]]:
    """Parse the model's ``<present_drawings>…</present_drawings>`` block.

    Goals
    ------
    Turn the LLM's figure-declaration tag into (1) user-visible Markdown with
    the tag stripped but figure lines kept, and (2) structured selection data
    for whitelist filtering and attachment enrich.

    Expected inner format (one figure per line)::

    - [a] im-<doc_hash>-0001 | Optional name

    Bare ``im-…`` lines are still accepted for compatibility. Invalid lines are
    skipped. Missing or empty tags yield empty selections.

    Returns
    ------
    - ``clean_markdown``: Full assistant text after removing only the
      ``<present_drawings>`` / ``</present_drawings>`` wrappers
      (strip-retain). Inner ``- [a] im-…`` lines remain under References.

    - ``selected_im_ids``: Declared drawing ids in first-seen order (deduped). Used for
      whitelist filter → ``metadata.present_drawings`` → Related figures.

    - ``declared_labels``: Letter labels from figure rows (e.g. ``"a"``, ``"b"``), same order as
      rows that had ``[a]``. Bare im-id lines contribute no label.
    
    """
    if not text:
        return "", [], []

    match = PRESENT_DRAWINGS_TAG_RE.search(text)
    if not match:
        return text.strip(), [], []

    inner = match.group(1)
    selected: list[str] = []
    declared_labels: list[str] = []
    seen: set[str] = set()
    if inner.strip():
        for line in inner.splitlines():
            line = line.strip()
            if not line:
                continue
            fig_match = PRESENT_DRAWINGS_FIGURE_LINE_RE.match(line)
            if fig_match:
                label = fig_match.group(1).strip()
                im_id = fig_match.group(2).strip()
            elif is_im_id(line):
                im_id = line
                label = ""
            else:
                continue
            if is_im_id(im_id) and im_id not in seen:
                seen.add(im_id)
                selected.append(im_id)
                if label:
                    declared_labels.append(label)

    clean = _strip_present_drawings_tags_retain_inner(text).strip()
    return clean, selected, declared_labels


def _strip_present_drawings_tags_retain_inner(text: str) -> str:
    """Remove ``<present_drawings>`` wrappers; keep inner figure lines."""

    def _replacer(match: re.Match[str]) -> str:
        inner = match.group(1)
        stripped = inner.strip()
        if not stripped:
            return ""
        return "\n" + stripped + "\n"

    return PRESENT_DRAWINGS_TAG_RE.sub(_replacer, text)


def filter_im_ids_by_whitelist(
    selected: list[str],
    allowed: set[str],
) -> list[str]:
    """Keep *selected* im-ids that appear in *allowed*, preserving order."""
    if not selected or not allowed:
        return []
    seen: set[str] = set()
    filtered: list[str] = []
    for im_id in selected:
        if im_id in allowed and im_id not in seen:
            seen.add(im_id)
            filtered.append(im_id)
    return filtered


_LLM_SELECT_REFERENCES_STOP_OLD = "Do not generate anything after the reference section."
_LLM_SELECT_REFERENCES_STOP_NEW = (
    "After the ### References section, you MUST append exactly one "
    "<present_drawings>...</present_drawings> line (see Optional figures below). "
    "Nothing else after that tag."
)
_LLM_SELECT_NO_FOOTNOTES_OLD = (
    "Do not generate footnotes section or any comment, summary, or explanation "
    "after the references."
)
_LLM_SELECT_NO_FOOTNOTES_NEW = (
    "Do not add footnotes or commentary after the <present_drawings> tag."
)


def patch_sys_prompt_for_llm_select_figures(sys_prompt: str) -> str:
    """Reconcile stock RAG References rules with PR-4 ``<present_drawings>`` output.

    ``rag_response`` / ``naive_rag_response`` tell the model to stop at References;
    llm_select requires a figure tag immediately after. Only applied in llm_select path.
    """
    if not sys_prompt:
        return sys_prompt
    patched = sys_prompt.replace(
        _LLM_SELECT_REFERENCES_STOP_OLD,
        _LLM_SELECT_REFERENCES_STOP_NEW,
    )
    return patched.replace(_LLM_SELECT_NO_FOOTNOTES_OLD, _LLM_SELECT_NO_FOOTNOTES_NEW)


def _llm_select_mandatory_response_order_lines() -> list[str]:
    return [
        "",
        "## Required response order (mandatory — overrides any earlier stop-at-References rule)",
        "1. Answer body (Markdown)",
        "2. ### References (document citations only; do not put im-ids here)",
        "3. <present_drawings>...</present_drawings> (REQUIRED last line; never skip step 3)",
        "",
        "- Figures to show: <present_drawings>im-…,im-…</present_drawings> "
        "(comma-separated ids from Optional figures only)",
        "- No figures to show: <present_drawings></present_drawings>",
    ]


def format_drawing_menu_for_prompt(
    candidates: list[DrawingCandidateDict],
) -> str:
    """Format a lean drawing menu appendix for the query LLM prompt.

    Deprecated on the query path: ``operate.py`` no longer appends this menu.
    Live llm_select uses Figure List from ``index_figures_on_chunks``. Kept for
    tests / local debug only.
    """
    lines = [
        "## Optional figures (select only from the ids below; do not invent ids)",
        "",
    ]
    if not candidates:
        lines.append("(No drawing candidates in this retrieval result.)")
    else:
        for item in candidates:
            im_id = item.get("im_id") or ""
            title = str(item.get("title") or im_id).strip()
            lines.append(f"- {im_id} | {title}")

    lines.extend(_llm_select_mandatory_response_order_lines())
    return "\n".join(lines)


def _candidate_from_drawing_entry(
    im_id: str,
    doc_id: str,
    entry: dict[str, Any],
) -> DrawingCandidateDict:
    candidate: DrawingCandidateDict = {"im_id": im_id, "doc_id": doc_id}
    heading = entry.get("heading")
    if heading:
        candidate["heading"] = str(heading)
    analysis = entry.get("llm_analyze_result")
    if isinstance(analysis, dict):
        title = analysis.get("name")
        if title:
            candidate["title"] = str(title)
    if "title" not in candidate:
        candidate["title"] = im_id
    return candidate


async def build_drawing_candidates(
    raw_data: dict[str, Any],
    text_chunks_db: BaseKVStorage | None,
    full_docs_db: BaseKVStorage | None,
    *,
    top_k: int = DEFAULT_ATTACHMENT_CANDIDATE_TOP_K,
) -> tuple[list[DrawingCandidateDict], set[str]]:
    """Build ordered drawing candidates (metadata only) for PR-4 prompt menus.

    Deprecated on the query path: ``operate.py`` no longer calls this for live
    queries. Figure candidates now come from ``index_figures_on_chunks`` +
    ``*_llm_select`` prompts (Figure List). Kept for tests / local debug only.

    Returns ``(candidates, whitelist)`` where *whitelist* is the set of im-ids
    that may be selected for presentation. Uses ``verify_file=False`` so
    missing assets still appear in the menu (Channel B skips them later).
    """
    if not raw_data or full_docs_db is None:
        return [], set()

    if "data" not in raw_data or not isinstance(raw_data["data"], dict):
        return [], set()

    data = raw_data["data"]
    chunks = data.get("chunks") or []
    chunk_ids = [c.get("chunk_id") for c in chunks if c.get("chunk_id")]
    chunk_records_by_id = await _fetch_chunk_records(text_chunks_db, chunk_ids)

    ordered_ids = collect_im_ids_ordered(raw_data, chunk_records_by_id)
    if not ordered_ids:
        return [], set()

    if top_k > 0:
        ordered_ids = ordered_ids[:top_k]

    im_to_doc = build_im_to_doc_map(set(ordered_ids), chunk_records_by_id, chunks)

    by_doc: dict[str, list[str]] = {}
    for im_id in ordered_ids:
        doc_id = im_to_doc.get(im_id) or doc_id_from_im_id(im_id)
        if not doc_id:
            continue
        by_doc.setdefault(doc_id, []).append(im_id)

    candidates: list[DrawingCandidateDict] = []
    whitelist: set[str] = set()

    for doc_id in sorted(by_doc.keys()):
        doc_record = await full_docs_db.get_by_id(doc_id)
        if not doc_record:
            continue
        sidecar_uri = doc_record.get("sidecar_location")
        drawings_index = load_drawings_index(sidecar_uri)
        if not drawings_index:
            continue
        for im_id in by_doc[doc_id]:
            entry = drawings_index.get(im_id)
            if not isinstance(entry, dict):
                continue
            # Metadata-only: do not require jpg on disk for the menu.
            if not str(entry.get("path") or "").strip():
                continue
            candidate = _candidate_from_drawing_entry(im_id, doc_id, entry)
            candidates.append(candidate)
            whitelist.add(im_id)

    # Preserve chunk order among resolved candidates.
    order_index = {im_id: idx for idx, im_id in enumerate(ordered_ids)}
    candidates.sort(key=lambda c: order_index.get(c["im_id"], len(order_index)))
    return candidates, whitelist


def get_attachment_present_mode(global_config: dict[str, Any] | None = None) -> str:
    """Return ``llm_select`` or ``off`` (PR-4 presentation mode)."""
    if global_config is not None:
        mode = global_config.get("attachment_present_mode")
        if mode is not None:
            return str(mode).lower()
    return get_env_value("ATTACHMENT_PRESENT_MODE", "off", str).lower()


def get_attachment_candidate_top_k(global_config: dict[str, Any] | None = None) -> int:
    if global_config is not None:
        top_k = global_config.get("attachment_candidate_top_k")
        if top_k is not None:
            return int(top_k)
    return get_env_value(
        "ATTACHMENT_CANDIDATE_TOP_K",
        DEFAULT_ATTACHMENT_CANDIDATE_TOP_K,
        int,
    )


def is_llm_select_present_mode(global_config: dict[str, Any] | None = None) -> bool:
    return get_attachment_present_mode(global_config) == "llm_select"


def drawing_candidate_whitelist_from_raw_data(raw_data: dict[str, Any]) -> set[str]:
    metadata = raw_data.get("metadata")
    if not isinstance(metadata, dict):
        return set()
    raw_list = metadata.get(DRAWING_CANDIDATE_WHITELIST_KEY) or []
    if not isinstance(raw_list, list):
        return set()
    return {im_id for im_id in raw_list if is_im_id(str(im_id))}


async def append_drawing_menu_to_sys_prompt(
    sys_prompt: str,
    raw_data: dict[str, Any],
    text_chunks_db: BaseKVStorage | None,
    full_docs_db: BaseKVStorage | None,
    global_config: dict[str, Any] | None,
) -> str:
    """Append the PR-4 lean drawing menu when ``llm_select`` mode is active.

    Deprecated on the query path: kg/naive in ``operate.py`` no longer call this.
    Figure candidates now come from ``index_figures_on_chunks`` +
    ``*_llm_select`` prompts (Figure List). Kept for tests / local debug only;
    cleanup can be a follow-up.
    """
    if not is_llm_select_present_mode(global_config):
        return sys_prompt

    top_k = get_attachment_candidate_top_k(global_config)
    candidates, whitelist = await build_drawing_candidates(
        raw_data,
        text_chunks_db,
        full_docs_db,
        top_k=top_k,
    )
    metadata = raw_data.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        raw_data["metadata"] = metadata
    metadata[DRAWING_CANDIDATE_WHITELIST_KEY] = sorted(whitelist)
    sys_prompt = patch_sys_prompt_for_llm_select_figures(sys_prompt)
    menu = format_drawing_menu_for_prompt(candidates)

    return f"{sys_prompt}\n\n{menu}"


def apply_present_drawings_to_raw_data(
    raw_data: dict[str, Any],
    llm_text: str,
    *,
    whitelist: set[str] | None = None,
) -> str:
    """Parse ``<present_drawings>``, store selection in metadata, return clean text."""
    allowed = whitelist if whitelist is not None else drawing_candidate_whitelist_from_raw_data(
        raw_data
    )
    clean, selected, declared_labels = parse_present_drawings(llm_text)
    filtered = filter_im_ids_by_whitelist(selected, allowed)
    metadata = raw_data.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        raw_data["metadata"] = metadata
    metadata[PRESENT_DRAWINGS_METADATA_KEY] = filtered

    from lightrag.sidecar.attachment_audit import audit_declare_present_drawings

    audit_declare_present_drawings(
        raw_data,
        llm_text,
        declared_parsed=selected,
        declared_filtered=filtered,
        declared_labels=declared_labels,
        candidate_n=len(allowed),
    )

    # Tags are stripped above; return the fully cleaned assistant text for callers.
    return clean


def append_off_references_figures(
    llm_text: str,
    figure_reference_lines: list[str],
) -> tuple[str, str]:
    """Append undeclared retrieval figures under References in off mode.

    Output
    ------
    
    ``(full_text, append_delta)``:

    - ``full_text``: complete assistant Markdown after inserting a blank line,
    the undeclared marker
    (``模型未声明，检索图如下所示：``), and ``figure_reference_lines``
    (``- [a] im-…``) after the last document citation in the References
    section. Unchanged when the insert is skipped.
    - ``append_delta``: streaming-only suffix to emit after the model stream
    ends; starts with ``\\n\\n`` then marker + figure lines. Empty string
    when skipped.

    Steps
    -----
    1. Skip if text/lines empty, marker already present, or any
    ``- [a] im-`` line already exists in the text.
    2. Find the last ``##``–``#### References`` heading; skip if missing.
    3. Bound that References section (until a heading of equal/higher level).
    4. Locate the last ``- [n]`` document citation in the section (or the
    heading itself if none).
    5. Insert blank line + marker + figure lines after that point; build
    ``append_delta`` for the stream path.

    """

    if not llm_text or not figure_reference_lines:
        return llm_text, ""
    if OFF_REFERENCES_APPEND_MARKER in llm_text:
        return llm_text, ""
    if re.search(r"^[\-\*]\s+\[[a-z]+\]\s+im-", llm_text, flags=re.MULTILINE):
        return llm_text, ""

    lines = llm_text.splitlines()
    ref_heading_idx: int | None = None
    ref_level: int | None = None
    for i in range(len(lines) - 1, -1, -1):
        heading_match = re.match(r"^(#{2,4})\s+References\s*$", lines[i], re.IGNORECASE)
        if heading_match:
            ref_heading_idx = i
            ref_level = len(heading_match.group(1))
            break
    if ref_heading_idx is None or ref_level is None:
        return llm_text, ""

    section_end = len(lines)
    for j in range(ref_heading_idx + 1, len(lines)):
        heading_match = re.match(r"^(#+)\s", lines[j])
        if heading_match and len(heading_match.group(1)) <= ref_level:
            section_end = j
            break

    last_citation_idx = ref_heading_idx
    citation_re = re.compile(r"^[\-\*]\s+\[\d+\]")
    for j in range(ref_heading_idx + 1, section_end):
        if citation_re.match(lines[j].strip()):
            last_citation_idx = j

    insert_block = ["", OFF_REFERENCES_APPEND_MARKER, *figure_reference_lines]
    insert_at = last_citation_idx + 1
    new_lines = lines[:insert_at] + insert_block + lines[insert_at:]
    new_text = "\n".join(new_lines)
    if llm_text.endswith("\n"):
        new_text += "\n"
    # Stream delta must start with \n\n so a citation chunk without trailing
    # newline still yields a blank line before the marker (decision ㉔).
    append_delta = (
        "\n\n"
        + OFF_REFERENCES_APPEND_MARKER
        + "\n"
        + "\n".join(figure_reference_lines)
    )
    return new_text, append_delta


def apply_off_references_append_to_response(
    response: str,
    raw_data: dict[str, Any],
    global_config: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Apply off append using ``metadata.figure_reference_lines``."""
    if is_llm_select_present_mode(global_config):
        return response, ""
    metadata = raw_data.get("metadata")
    if not isinstance(metadata, dict):
        return response, ""
    figure_lines = metadata.get("figure_reference_lines") or []
    if not isinstance(figure_lines, list):
        return response, ""
    new_text, delta = append_off_references_figures(response, figure_lines)
    if delta:
        metadata["off_references_append_delta"] = delta
    return new_text, delta


def resolve_include_im_ids_for_enrich(
    raw_data: dict[str, Any],
    global_config: dict[str, Any] | None,
) -> set[str] | None:
    """Return ``None`` for v1.0 full enrich, or a (possibly empty) subset for PR-4."""
    if not is_llm_select_present_mode(global_config):
        return None

    metadata = raw_data.get("metadata")
    if not isinstance(metadata, dict):
        return set()

    if PRESENT_DRAWINGS_METADATA_KEY not in metadata:
        # Streaming: LLM output not finalized yet.
        return set()

    selected = metadata.get(PRESENT_DRAWINGS_METADATA_KEY) or []
    if not isinstance(selected, list):
        return set()

    whitelist = drawing_candidate_whitelist_from_raw_data(raw_data)
    return set(filter_im_ids_by_whitelist([str(x) for x in selected], whitelist))


class PresentDrawingsStreamWrapper:
    """Wrap a streaming LLM iterator and strip trailing ``<present_drawings>`` tags.

    After the stream completes, call :meth:`finalize_attachments` to parse the
    full text, update ``raw_data`` metadata, and resolve sidecar attachments.
    """

    def __init__(
        self,
        source: AsyncIterator[str],
        *,
        raw_data: dict[str, Any],
        whitelist: set[str],
    ) -> None:
        self._source = source
        self._raw_data = raw_data
        self._whitelist = whitelist
        self._full_text = ""

    def __aiter__(self) -> AsyncIterator[str]:
        return self._stream_chunks()

    async def _stream_chunks(self) -> AsyncIterator[str]:
        pending = ""
        open_tag = _PRESENT_DRAWINGS_OPEN.lower()
        async for chunk in self._source:
            if not chunk:
                continue
            self._full_text += chunk
            pending += chunk
            tag_idx = pending.lower().find(open_tag)
            if tag_idx >= 0:
                emit = pending[:tag_idx]
                pending = pending[tag_idx:]
                if emit:
                    yield emit
            elif len(pending) > _STREAM_HOLDBACK_CHARS:
                emit = pending[:-_STREAM_HOLDBACK_CHARS]
                pending = pending[-_STREAM_HOLDBACK_CHARS:]
                if emit:
                    yield emit
        clean_tail, _, _ = parse_present_drawings(pending)
        if clean_tail:
            # Flush the final holdback buffer after stripping any trailing present_drawings tag.
            yield clean_tail

    async def finalize_attachments(
        self,
        text_chunks_db: BaseKVStorage | None,
        full_docs_db: BaseKVStorage | None,
        global_config: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Parse the accumulated stream and enrich ``raw_data`` attachments."""
        apply_present_drawings_to_raw_data(
            self._raw_data,
            self._full_text,
            whitelist=self._whitelist,
        )
        metadata = self._raw_data.get("metadata")
        if isinstance(metadata, dict):
            metadata[DEFERRED_ATTACHMENT_ENRICH_KEY] = False

        include_im_ids = resolve_include_im_ids_for_enrich(
            self._raw_data, global_config
        )
        return await enrich_raw_data_attachments(
            self._raw_data,
            text_chunks_db,
            full_docs_db,
            include_im_ids=include_im_ids,
        )


def wrap_present_drawings_stream(
    source: AsyncIterator[str],
    *,
    raw_data: dict[str, Any],
    whitelist: set[str],
) -> PresentDrawingsStreamWrapper:
    """Return a stream wrapper for PR-4 deferred attachment resolution."""
    return PresentDrawingsStreamWrapper(
        source,
        raw_data=raw_data,
        whitelist=whitelist,
    )


def is_present_drawings_stream_wrapper(
    value: object,
) -> bool:
    return isinstance(value, PresentDrawingsStreamWrapper)


class OffReferencesStreamWrapper:
    """Pass-through stream that accumulates text for off-mode References append."""

    def __init__(
        self,
        source: AsyncIterator[str],
        *,
        raw_data: dict[str, Any],
    ) -> None:
        self._source = source
        self._raw_data = raw_data
        self._full_text = ""

    def __aiter__(self) -> AsyncIterator[str]:
        return self._stream_chunks()

    async def _stream_chunks(self) -> AsyncIterator[str]:
        async for chunk in self._source:
            if chunk:
                self._full_text += chunk
                yield chunk

    def finalize_off_append(
        self,
        global_config: dict[str, Any] | None,
    ) -> str:
        """Apply off References append; return delta to emit (may be empty)."""
        _, delta = apply_off_references_append_to_response(
            self._full_text,
            self._raw_data,
            global_config,
        )
        metadata = self._raw_data.get("metadata")
        if isinstance(metadata, dict):
            metadata["deferred_off_references_append"] = False
        return delta


def wrap_off_references_stream(
    source: AsyncIterator[str],
    *,
    raw_data: dict[str, Any],
) -> OffReferencesStreamWrapper:
    return OffReferencesStreamWrapper(source, raw_data=raw_data)


def is_off_references_stream_wrapper(value: object) -> bool:
    return isinstance(value, OffReferencesStreamWrapper)


def build_im_to_doc_map(
    im_ids: set[str],
    chunk_records_by_id: dict[str, dict[str, Any] | None] | None = None,
    raw_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Map each im-id to a ``doc_id`` for sidecar lookup."""
    mapping: dict[str, str] = {}

    for im_id in im_ids:
        doc_id = doc_id_from_im_id(im_id)
        if doc_id:
            mapping.setdefault(im_id, doc_id)

    if chunk_records_by_id and raw_chunks:
        for chunk in raw_chunks:
            chunk_id = chunk.get("chunk_id") or ""
            record = chunk_records_by_id.get(chunk_id)
            doc_id = None
            if record:
                doc_id = record.get("full_doc_id") or doc_id_from_chunk_id(chunk_id)
            else:
                doc_id = doc_id_from_chunk_id(chunk_id)
            if not doc_id:
                continue
            content = chunk.get("content") or ""
            for match in DRAWING_TAG_RE.finditer(content):
                im_id = match.group(1).strip()
                if is_im_id(im_id):
                    mapping.setdefault(im_id, doc_id)
            sidecar = normalize_chunk_sidecar(record) if record else None
            if sidecar and sidecar.get("type") == "drawing" and is_im_id(sidecar.get("id")):
                mapping.setdefault(sidecar["id"], doc_id)

    return mapping


def load_drawings_index(sidecar_uri: str | None) -> dict[str, Any]:
    """Load ``drawings.json`` for a sidecar URI (cached per URI string)."""
    if not sidecar_uri:
        return {}
    cached = _drawings_index_cache.get(sidecar_uri)
    if cached is not None:
        return cached

    drawings_path = sidecar_modality_path(sidecar_uri, "drawings")
    if not drawings_path:
        _drawings_index_cache[sidecar_uri] = {}
        return {}

    path = Path(drawings_path)
    if not path.is_file():
        logger.debug("[query_attachments] drawings.json missing: %s", drawings_path)
        _drawings_index_cache[sidecar_uri] = {}
        return {}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "[query_attachments] Failed to read drawings index %s: %s",
            drawings_path,
            exc,
        )
        _drawings_index_cache[sidecar_uri] = {}
        return {}

    drawings = payload.get("drawings") if isinstance(payload, dict) else None
    index = drawings if isinstance(drawings, dict) else {}
    _drawings_index_cache[sidecar_uri] = index
    return index


def clear_drawings_index_cache() -> None:
    """Clear the process-local drawings index cache (for tests)."""
    _drawings_index_cache.clear()


def _path_within_root(candidate: Path, root: Path) -> bool:
    """Return True when *candidate* resolves under *root* (no path escape)."""
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def resolve_asset_path(sidecar_uri: str | None, relative_path: str) -> Path | None:
    """Resolve a drawings.json ``path`` field to an on-disk file."""
    root = resolve_sidecar_uri(sidecar_uri)
    if root is None or not relative_path:
        return None
    root_resolved = root.resolve()
    candidate = (root / relative_path).resolve()
    if candidate.is_file() and _path_within_root(candidate, root_resolved):
        return candidate
    assets_dir = sidecar_assets_dir_for_uri(sidecar_uri)
    if assets_dir is not None:
        nested = (assets_dir / Path(relative_path).name).resolve()
        if nested.is_file() and _path_within_root(nested, root_resolved):
            return nested
    return None


_DRAWING_MEDIA_TYPES: dict[str, str] = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "gif": "image/gif",
    "webp": "image/webp",
    "svg": "image/svg+xml",
}


def media_type_for_drawing_format(fmt: str | None) -> str:
    """Map a sidecar drawing ``format`` field to an HTTP media type."""
    if not fmt:
        return "image/jpeg"
    return _DRAWING_MEDIA_TYPES.get(str(fmt).lower(), "application/octet-stream")


async def resolve_drawing_asset_file(
    doc_id: str,
    im_id: str,
    full_docs_db: BaseKVStorage,
) -> tuple[Path, str] | None:
    """Resolve ``(doc_id, im_id)`` to an on-disk asset path and media type."""
    if not is_im_id(im_id) or not doc_id:
        return None

    doc_record = await full_docs_db.get_by_id(doc_id)
    if not doc_record:
        return None

    sidecar_uri = doc_record.get("sidecar_location")
    drawings_index = load_drawings_index(sidecar_uri)
    if not drawings_index:
        return None

    attachment = resolve_single_drawing(
        im_id=im_id,
        doc_id=doc_id,
        sidecar_uri=sidecar_uri,
        drawings_index=drawings_index,
        verify_file=True,
    )
    if not attachment:
        return None

    asset_path = resolve_asset_path(sidecar_uri, str(attachment.get("path") or ""))
    if asset_path is None:
        return None

    return asset_path, media_type_for_drawing_format(attachment.get("format"))


def resolve_single_drawing(
    *,
    im_id: str,
    doc_id: str,
    sidecar_uri: str | None,
    drawings_index: dict[str, Any],
    verify_file: bool = True,
) -> AttachmentDict | None:
    """Resolve one ``(doc_id, im_id)`` pair to an attachment dict."""
    entry = drawings_index.get(im_id)
    if not isinstance(entry, dict):
        logger.debug(
            "[query_attachments] im-id %s not found in drawings index for %s",
            im_id,
            doc_id,
        )
        return None

    relative_path = str(entry.get("path") or "").strip()
    if not relative_path:
        return None

    if verify_file:
        asset_path = resolve_asset_path(sidecar_uri, relative_path)
        if asset_path is None:
            logger.debug(
                "[query_attachments] asset missing for %s: %s",
                im_id,
                relative_path,
            )
            return None

    attachment: AttachmentDict = {
        "im_id": im_id,
        "doc_id": doc_id,
        "type": "drawing",
        "format": str(entry.get("format") or "jpg"),
        "path": relative_path,
    }
    heading = entry.get("heading")
    if heading:
        attachment["heading"] = str(heading)
    analysis = entry.get("llm_analyze_result")
    if isinstance(analysis, dict):
        title = analysis.get("name")
        if title:
            attachment["title"] = str(title)
    return attachment


async def _fetch_chunk_records(
    text_chunks_db: BaseKVStorage | None,
    chunk_ids: list[str],
) -> dict[str, dict[str, Any] | None]:
    """Batch-load text chunk records keyed by chunk id."""
    if not text_chunks_db or not chunk_ids:
        return {}
    unique_ids = list(dict.fromkeys(chunk_ids))
    records = await text_chunks_db.get_by_ids(unique_ids)
    by_id: dict[str, dict[str, Any] | None] = {cid: None for cid in unique_ids}
    for record in records:
        if not record:
            continue
        cid = record.get("chunk_id") or record.get("_id") or record.get("id")
        if cid:
            by_id[str(cid)] = record
    return by_id


async def resolve_drawing_attachments(
    im_ids: set[str],
    im_to_doc: dict[str, str],
    full_docs_db: BaseKVStorage,
    *,
    verify_file: bool = True,
) -> list[AttachmentDict]:
    """Resolve im-ids to attachment metadata via ``full_docs`` sidecar locations."""
    if not im_ids or not im_to_doc:
        return []

    # Group im-ids by doc_id so we load each sidecar once.
    by_doc: dict[str, list[str]] = {}
    for im_id in sorted(im_ids):
        doc_id = im_to_doc.get(im_id) or doc_id_from_im_id(im_id)
        if not doc_id:
            continue
        by_doc.setdefault(doc_id, []).append(im_id)

    attachments: list[AttachmentDict] = []
    for doc_id in sorted(by_doc.keys()):
        doc_record = await full_docs_db.get_by_id(doc_id)
        if not doc_record:
            logger.debug("[query_attachments] full_doc missing: %s", doc_id)
            continue
        sidecar_uri = doc_record.get("sidecar_location")
        drawings_index = load_drawings_index(sidecar_uri)
        if not drawings_index:
            continue
        for im_id in by_doc[doc_id]:
            item = resolve_single_drawing(
                im_id=im_id,
                doc_id=doc_id,
                sidecar_uri=sidecar_uri,
                drawings_index=drawings_index,
                verify_file=verify_file,
            )
            if item:
                attachments.append(item)

    return attachments


async def enrich_raw_data_attachments(
    raw_data: dict[str, Any],
    text_chunks_db: BaseKVStorage | None,
    full_docs_db: BaseKVStorage | None,
    *,
    verify_file: bool = True,
    include_im_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Enrich ``raw_data['data']['attachments']`` from the current retrieval result.

    When *include_im_ids* is ``None`` (default), resolve every im-id found in the
    retrieval result (PR-1~3 behaviour). When set, only those ids are resolved
    (PR-4: after ``<present_drawings>`` parsing). An empty set yields no
    attachments.

    Never raises — failures degrade to an empty attachment list so query paths
    remain unaffected.
    """
    if not raw_data:
        return raw_data
    if "data" not in raw_data or not isinstance(raw_data["data"], dict):
        raw_data["data"] = {}

    data = raw_data["data"]
    chunks = data.get("chunks") or []
    chunk_ids = [c.get("chunk_id") for c in chunks if c.get("chunk_id")]

    chunk_records_by_id = await _fetch_chunk_records(text_chunks_db, chunk_ids)
    collected_ids = collect_im_ids(raw_data, chunk_records_by_id)

    # Opt-in audit: off-mode collect (full retrieval set) + attach after enrich.
    from lightrag.sidecar.attachment_audit import (
        audit_attach_enrich,
        audit_off_collect_retrieval,
    )

    await audit_off_collect_retrieval(
        raw_data,
        chunk_records_by_id,
        collected_ids=collected_ids,
    )

    im_ids = set(collected_ids)
    if include_im_ids is not None:
        im_ids = {im_id for im_id in include_im_ids if is_im_id(im_id)}

    input_im_ids_sorted = sorted(im_ids)

    if not im_ids:
        data["attachments"] = []
        audit_attach_enrich(
            raw_data,
            input_im_ids=input_im_ids_sorted,
            attachments=[],
        )
        return raw_data

    if full_docs_db is None:
        data["attachments"] = []
        audit_attach_enrich(
            raw_data,
            input_im_ids=input_im_ids_sorted,
            attachments=[],
        )
        return raw_data

    im_to_doc = build_im_to_doc_map(im_ids, chunk_records_by_id, chunks)
    data["attachments"] = await resolve_drawing_attachments(
        im_ids,
        im_to_doc,
        full_docs_db,
        verify_file=verify_file,
    )
    audit_attach_enrich(
        raw_data,
        input_im_ids=input_im_ids_sorted,
        attachments=data["attachments"],
    )
    return raw_data
