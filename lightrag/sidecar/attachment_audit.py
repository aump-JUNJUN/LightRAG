"""Opt-in JSONL audit trail for the figure attachment pipeline (PR-4 + T3).

Each query may append lines to up to four JSONL files (see env keys below).
Rows that belong to the same query share ``correlation_id`` (created on the
first audit event for that query), plus ``run_label`` and ``query``.

Events:

- **collect** (``llm_select`` only) — after Index: ``collected_im_ids`` / ``candidate_*`` /
  ``figure_label_index`` plus source attribution ``figure_chunk`` / ``text_chunk`` /
  ``figure_attribution`` (decision ㉕). Skipped when ``present_mode`` is ``off``
  so the llm_select collect JSONL is not polluted by off-mode queries.
- **declare** (``llm_select`` only) — ``declared_labels`` / ``declared_parsed`` / ``declared_filtered`` / ``candidate_n``.
- **collect** (``off``) — full retrieval im-id set before enrich (same source-attribution keys).
- **attach** (``off`` + ``llm_select``) — enrich input ids vs resolved attachments.

All public audit entry points are best-effort: failures are logged and never
raised to the query path.

Configuration (all opt-in):

- ``ATTACHMENT_AUDIT_ENABLED=true`` — master switch; when false, no files are written.
- ``ATTACHMENT_AUDIT_COLLECT_LOG`` — ``llm_select`` collect JSONL path.
- ``ATTACHMENT_AUDIT_DECLARE_LOG`` — ``llm_select`` declare JSONL path.
- ``ATTACHMENT_AUDIT_OFF_COLLECT_LOG`` — ``off`` collect JSONL path.
- ``ATTACHMENT_AUDIT_ATTACH_LOG`` — shared attach/enrich JSONL path.

When enabled but a path env is unset, defaults live under ``{WORKING_DIR}/audit/``.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lightrag.utils import get_env_value, logger

from lightrag.sidecar.query_attachments import (
    PRESENT_DRAWINGS_TAG_RE,
    collect_im_ids_from_chunk_content,
    collect_im_ids_from_sidecar_records,
    collect_im_ids_ordered,
    get_attachment_present_mode,
    is_im_id,
)

if TYPE_CHECKING:
    from lightrag.base import BaseKVStorage

AUDIT_SUBDIR = "audit"
AUDIT_COLLECT_FILENAME = "llm_select_figure_collect.jsonl"
AUDIT_DECLARE_FILENAME = "llm_select_figure_declare.jsonl"
AUDIT_OFF_COLLECT_FILENAME = "off_figure_collect.jsonl"
AUDIT_ATTACH_FILENAME = "figure_attach.jsonl"

# Stored on raw_data.metadata so collect + declare audit rows can be joined across files.
ATTACHMENT_AUDIT_CORRELATION_KEY = "attachment_audit_correlation_id"


def is_attachment_audit_enabled() -> bool:
    """Return whether attachment audit logging is turned on."""
    return get_env_value("ATTACHMENT_AUDIT_ENABLED", False, bool)


def _default_audit_dir() -> Path:
    """Default audit directory: ``{WORKING_DIR}/audit``."""
    working_dir = get_env_value("WORKING_DIR", "./rag_storage", str).strip()
    if not working_dir:
        working_dir = "./rag_storage"
    return Path(working_dir) / AUDIT_SUBDIR


def resolve_attachment_audit_collect_log_path() -> Path | None:
    """Return the collect JSONL path when audit is enabled, else ``None``."""
    if not is_attachment_audit_enabled():
        return None

    explicit = get_env_value("ATTACHMENT_AUDIT_COLLECT_LOG", "", str).strip()
    if explicit:
        return Path(explicit)

    return _default_audit_dir() / AUDIT_COLLECT_FILENAME


def resolve_attachment_audit_declare_log_path() -> Path | None:
    """Return the declare JSONL path when audit is enabled, else ``None``."""
    if not is_attachment_audit_enabled():
        return None

    explicit = get_env_value("ATTACHMENT_AUDIT_DECLARE_LOG", "", str).strip()
    if explicit:
        return Path(explicit)

    return _default_audit_dir() / AUDIT_DECLARE_FILENAME


def resolve_attachment_audit_off_collect_log_path() -> Path | None:
    """Return the ``off`` mode collect JSONL path when audit is enabled, else ``None``."""
    if not is_attachment_audit_enabled():
        return None

    explicit = get_env_value("ATTACHMENT_AUDIT_OFF_COLLECT_LOG", "", str).strip()
    if explicit:
        return Path(explicit)

    return _default_audit_dir() / AUDIT_OFF_COLLECT_FILENAME


def resolve_attachment_audit_attach_log_path() -> Path | None:
    """Return the shared attach/enrich JSONL path when audit is enabled, else ``None``."""
    if not is_attachment_audit_enabled():
        return None

    explicit = get_env_value("ATTACHMENT_AUDIT_ATTACH_LOG", "", str).strip()
    if explicit:
        return Path(explicit)

    return _default_audit_dir() / AUDIT_ATTACH_FILENAME


def classify_present_drawings_tag(
    llm_text: str,
) -> tuple[bool, str, str | None]:
    """Classify ``<present_drawings>`` in raw LLM output.

    Returns ``(tag_present, tag_status, tag_raw_inner)`` where *tag_status* is
    one of ``missing``, ``empty``, or ``declared``.
    """
    match = PRESENT_DRAWINGS_TAG_RE.search(llm_text or "")
    if not match:
        return False, "missing", None

    raw_inner = match.group(1)
    if not raw_inner.strip():
        return True, "empty", ""

    return True, "declared", raw_inner


def _sidecar_records_for_raw_data(
    raw_data: dict[str, Any],
    chunk_records_by_id: dict[str, dict[str, Any] | None],
) -> list[dict[str, Any] | None]:
    """Map retrieval chunks to KV records in chunk order (Pass 3 input)."""
    chunks = (raw_data.get("data") or {}).get("chunks") or []
    return [
        chunk_records_by_id.get(chunk.get("chunk_id") or "")
        for chunk in chunks
        if chunk.get("chunk_id")
    ]


# Source tags written into ``figure_attribution`` (and list field names below).
# Aligned with ordered collect (figure_chunk / sidecar first, then text_chunk tags);
# entity / old Pass 2 is intentionally not attributed.
FIGURE_CHUNK_SOURCE = "figure_chunk"
TEXT_CHUNK_SOURCE = "text_chunk"


def collect_figure_source_attribution(
    raw_data: dict[str, Any],
    chunk_records_by_id: dict[str, dict[str, Any] | None] | None,
) -> tuple[set[str], set[str], dict[str, list[str]]]:
    """Attribute each collected im-id to figure-chunk vs text-chunk sources.

    Sources (abc / decision ㉕) — independent sets, may overlap:

    - **figure_chunk** (legacy Pass 3): drawing ids from chunk ``sidecar``
      (dedicated figure chunks / drawing refs).
    - **text_chunk** (legacy Pass 1): ``<drawing id=…>`` tags in chunk ``content``.

    Entity names (legacy Pass 2) are **not** included — same rule as
    ``collect_im_ids_ordered``.

    This does **not** change ordered-collect ranking; it only labels *where*
    each id was seen. Overlaps are allowed (same id in sidecar and content).

    Returns:
        ``(figure_chunk_ids, text_chunk_ids, figure_attribution)`` where
        attribution maps ``im-id → ["figure_chunk"]`` and/or ``["text_chunk"]``.
    """
    data = raw_data.get("data") or {}
    chunks = data.get("chunks") or []

    # Text-side: prose / mixed chunks with embedded drawing tags.
    text_chunk_ids = collect_im_ids_from_chunk_content(chunks)

    # Figure-side: sidecar metadata on retrieved chunks.
    figure_chunk_ids: set[str] = set()
    if chunk_records_by_id:
        records = _sidecar_records_for_raw_data(raw_data, chunk_records_by_id)
        figure_chunk_ids = collect_im_ids_from_sidecar_records(records)

    union = figure_chunk_ids | text_chunk_ids
    figure_attribution: dict[str, list[str]] = {}
    for im_id in sorted(union):
        tags: list[str] = []
        # Stable tag order: figure_chunk then text_chunk (matches collect priority).
        if im_id in figure_chunk_ids:
            tags.append(FIGURE_CHUNK_SOURCE)
        if im_id in text_chunk_ids:
            tags.append(TEXT_CHUNK_SOURCE)
        figure_attribution[im_id] = tags

    return figure_chunk_ids, text_chunk_ids, figure_attribution


def collect_pass_attribution(
    raw_data: dict[str, Any],
    chunk_records_by_id: dict[str, dict[str, Any] | None] | None,
) -> tuple[set[str], set[str], set[str], dict[str, list[str]]]:
    """Deprecated alias kept for older call sites / scripts.

    Prefer :func:`collect_figure_source_attribution`. Returns
    ``(text_chunk, empty_pass2, figure_chunk, attribution_with_legacy_P_tags)``
    so historical tests that still expect P1/P2/P3 labels keep working until
    migrated.
    """
    figure_chunk_ids, text_chunk_ids, figure_attribution = (
        collect_figure_source_attribution(raw_data, chunk_records_by_id)
    )
    # Map new tags back to legacy P1/P3 for deprecated callers only.
    legacy_attr: dict[str, list[str]] = {}
    for im_id, tags in figure_attribution.items():
        legacy: list[str] = []
        if TEXT_CHUNK_SOURCE in tags:
            legacy.append("P1")
        if FIGURE_CHUNK_SOURCE in tags:
            legacy.append("P3")
        legacy_attr[im_id] = legacy
    return text_chunk_ids, set(), figure_chunk_ids, legacy_attr


def _resolve_query_model_name() -> str:
    for env_key in ("QUERY_LLM_MODEL", "LLM_MODEL"):
        value = get_env_value(env_key, "", str).strip()
        if value:
            return value
    return "unknown"


def _resolve_audit_run_label() -> str:
    return get_env_value("ATTACHMENT_AUDIT_RUN_LABEL", "", str).strip()


def _resolve_llm_tail(llm_text: str) -> str | None:
    tail_len = get_env_value("ATTACHMENT_AUDIT_LLM_TAIL", 400, int)
    if tail_len <= 0 or not llm_text:
        return None
    if len(llm_text) <= tail_len:
        return llm_text
    return llm_text[-tail_len:]


def _audit_common_fields(metadata: dict[str, Any], *, event: str) -> dict[str, Any]:
    """Shared header fields for collect and parse audit rows."""
    return {
        "event": event,
        "ts": datetime.now(timezone.utc).isoformat(),
        "correlation_id": _ensure_correlation_id(metadata),
        "run_label": _resolve_audit_run_label(),
        "query_model": _resolve_query_model_name(),
        "present_mode": get_attachment_present_mode(),
        "query": metadata.get("query") if isinstance(metadata.get("query"), str) else None,
    }


def _ensure_correlation_id(metadata: dict[str, Any]) -> str:
    """Create or reuse the per-query audit correlation id on metadata."""
    existing = metadata.get(ATTACHMENT_AUDIT_CORRELATION_KEY)
    if isinstance(existing, str) and existing.strip():
        return existing.strip()

    correlation_id = str(uuid.uuid4())
    metadata[ATTACHMENT_AUDIT_CORRELATION_KEY] = correlation_id
    return correlation_id


def _append_audit_line(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON object as a line to *path*, creating parent dirs as needed."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with path.open("a", encoding="utf-8") as audit_file:
            audit_file.write(line)
    except OSError as exc:
        logger.warning(
            "Failed to append attachment audit record to %s: %s",
            path,
            exc,
        )


async def audit_index_figures_collect(
    raw_data: dict[str, Any],
    text_chunks_db: BaseKVStorage | None,
    *,
    whitelist: set[str],
    figure_label_index: dict[str, str],
    query: str | None = None,
) -> None:
    """Record collect-stage audit after ``index_figures_on_chunks`` (abc scheme).

    Only runs when ``present_mode`` is ``llm_select``. Off-mode queries use
    :func:`audit_off_collect_retrieval` instead and must not write this file.

    Writes ``collected_im_ids`` (ordered collect, no index filter),
    ``candidate_im_ids`` / ``candidate_n``, ``figure_label_index``, plus source
    attribution ``figure_chunk`` / ``text_chunk`` / ``figure_attribution``
    (decision ㉕). Does not alter ``collect_im_ids_ordered`` ranking.

    Never raises — storage / serialization failures are logged only.
    """
    try:
        if get_attachment_present_mode() != "llm_select":
            return

        collect_path = resolve_attachment_audit_collect_log_path()
        if collect_path is None:
            return

        metadata = raw_data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            raw_data["metadata"] = metadata

        if isinstance(query, str) and query.strip():
            metadata["query"] = query.strip()

        from lightrag.sidecar.query_attachments import _fetch_chunk_records

        chunks = (raw_data.get("data") or {}).get("chunks") or []
        chunk_ids = [c.get("chunk_id") for c in chunks if c.get("chunk_id")]
        chunk_records_by_id = await _fetch_chunk_records(text_chunks_db, chunk_ids)

        collected_im_ids = collect_im_ids_ordered(raw_data, chunk_records_by_id)
        candidate_im_ids = sorted(whitelist)
        figure_chunk_ids, text_chunk_ids, figure_attribution = (
            collect_figure_source_attribution(raw_data, chunk_records_by_id)
        )

        record = _audit_common_fields(metadata, event="collect")
        if isinstance(query, str) and query.strip():
            record["query"] = query.strip()

        record.update(
            {
                "collected_im_ids": collected_im_ids,
                "candidate_im_ids": candidate_im_ids,
                "candidate_n": len(candidate_im_ids),
                "figure_label_index": dict(figure_label_index),
                # Source attribution (sorted lists; empty list when none).
                "figure_chunk": sorted(figure_chunk_ids),
                "text_chunk": sorted(text_chunk_ids),
                "figure_attribution": figure_attribution,
            }
        )

        _append_audit_line(collect_path, record)
    except Exception as exc:
        logger.warning("Attachment audit (index collect) failed: %s", exc)


def audit_declare_present_drawings(
    raw_data: dict[str, Any],
    llm_text: str,
    *,
    declared_parsed: list[str],
    declared_filtered: list[str],
    declared_labels: list[str],
    candidate_n: int,
) -> None:
    """Record declare-stage audit: ``<present_drawings>`` tag from LLM output.

    Never raises — failures are logged only.
    """
    try:
        declare_path = resolve_attachment_audit_declare_log_path()
        if declare_path is None:
            return

        metadata = raw_data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            raw_data["metadata"] = metadata

        tag_present, tag_status, tag_raw_inner = classify_present_drawings_tag(llm_text)

        record = _audit_common_fields(metadata, event="declare")
        record.update(
            {
                "tag_present": tag_present,
                "tag_status": tag_status,
                "tag_raw_inner": tag_raw_inner,
                "declared_labels": list(declared_labels),
                "declared_parsed": declared_parsed,
                "declared_filtered": declared_filtered,
                "candidate_n": candidate_n,
            }
        )

        llm_tail = _resolve_llm_tail(llm_text)
        if llm_tail is not None:
            record["llm_tail"] = llm_tail

        _append_audit_line(declare_path, record)
    except Exception as exc:
        logger.warning("Attachment audit (declare) failed: %s", exc)


def _build_off_collect_record(
    metadata: dict[str, Any],
    raw_data: dict[str, Any],
    chunk_records_by_id: dict[str, dict[str, Any] | None],
    *,
    collected_ids: set[str],
) -> dict[str, Any]:
    """Build a collect audit row for ``ATTACHMENT_PRESENT_MODE=off``.

    Uses the same source-attribution field names as llm_select collect
    (``figure_chunk`` / ``text_chunk`` / ``figure_attribution``).
    """
    figure_chunk_ids, text_chunk_ids, figure_attribution = (
        collect_figure_source_attribution(raw_data, chunk_records_by_id)
    )
    collected_sorted = sorted(collected_ids)
    record = _audit_common_fields(metadata, event="collect")
    record.update(
        {
            "figure_chunk": sorted(figure_chunk_ids),
            "text_chunk": sorted(text_chunk_ids),
            "figure_attribution": figure_attribution,
            "collected_ids": collected_sorted,
            "collected_n": len(collected_sorted),
        }
    )
    return record


async def audit_off_collect_retrieval(
    raw_data: dict[str, Any],
    chunk_records_by_id: dict[str, dict[str, Any] | None],
    *,
    collected_ids: set[str],
) -> None:
    """Record off-mode collect audit after ``collect_im_ids`` (enrich entry, no LLM menu).

    Only runs when ``present_mode`` is ``off`` and ``ATTACHMENT_AUDIT_OFF_COLLECT_LOG``
    resolves. Creates ``correlation_id`` on metadata when this is the first audit row
    for the query.

    Never raises — failures are logged only.
    """
    try:
        if get_attachment_present_mode() != "off":
            return

        off_collect_path = resolve_attachment_audit_off_collect_log_path()
        if off_collect_path is None:
            return

        metadata = raw_data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            raw_data["metadata"] = metadata

        record = _build_off_collect_record(
            metadata,
            raw_data,
            chunk_records_by_id,
            collected_ids=collected_ids,
        )
        _append_audit_line(off_collect_path, record)
    except Exception as exc:
        logger.warning("Attachment audit (off collect) failed: %s", exc)


def audit_attach_enrich(
    raw_data: dict[str, Any],
    *,
    input_im_ids: list[str],
    attachments: list[dict[str, Any]],
) -> None:
    """Record post-enrich attachments for T3 (``off`` and ``llm_select``).

    *input_im_ids* is the im-id set passed into ``resolve_drawing_attachments``
    (full retrieval set for ``off``, declared subset for ``llm_select``).
    *attachments* is the resolved list written to ``data.attachments``.

    Never raises — failures are logged only.
    """
    try:
        attach_path = resolve_attachment_audit_attach_log_path()
        if attach_path is None:
            return

        metadata = raw_data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            raw_data["metadata"] = metadata

        attachment_im_ids = sorted(
            str(item["im_id"])
            for item in attachments
            if isinstance(item, dict) and is_im_id(str(item.get("im_id")))
        )
        input_sorted = sorted(input_im_ids)
        input_set = set(input_sorted)
        attachment_set = set(attachment_im_ids)
        dropped_ids = sorted(input_set - attachment_set)

        record = _audit_common_fields(metadata, event="attach")
        record.update(
            {
                "input_im_ids": input_sorted,
                "input_n": len(input_sorted),
                "attachment_im_ids": attachment_im_ids,
                "attachment_n": len(attachment_im_ids),
                "dropped_ids": dropped_ids,
                "dropped_n": len(dropped_ids),
            }
        )
        _append_audit_line(attach_path, record)
    except Exception as exc:
        logger.warning("Attachment audit (attach) failed: %s", exc)
