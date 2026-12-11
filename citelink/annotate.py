"""Keyboard-first tool for hand-confirming zh-thesis citations.

v2: one state model (last row per case wins, ``label: null`` clears),
op_id-idempotent saves, and a startup refusal to serve a torn log.
"""

from __future__ import annotations

import difflib
import hashlib
import html
import http.server
import json
import math
import os
import re
import secrets
import unicodedata
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

from . import __version__
from .ndltd import IndexUnavailable, NdltdIndex, NdltdRecord

DEFAULT_DATA_ROOT = Path("./data")
_ERROR_LABEL_RE = re.compile(r"^genuine_with_error\((title|author|year|venue)\)$")
_FIXED_LABELS = frozenset(
    {
        "genuine",
        "genuine:venue_variant",
        "unresolvable",
        "unresolvable_timeout",
        "foreign_institution",
        "not_a_thesis",
    }
)
_BOTH_MANUAL_CHANNELS = frozenset({"ndltd_web", "ncl_primo"})
LOG_FIELDS = (
    "op_id",
    "doc_id",
    "citation_idx",
    "label",
    "linker_had_candidate",
    "search_channels",
    "search_queries",
    "record_id",
    "minutes",
    "notes",
    "case_id",
    "decided_at",
    "tool_version",
)


def _data_root() -> Path:
    return Path(os.environ.get("CITELINK_DATA", str(DEFAULT_DATA_ROOT)))


def _snapshot_root() -> Path:
    configured = os.environ.get("CITELINK_SNAPSHOTS")
    if configured:
        return Path(configured)
    return _data_root() / "snapshots"


def compute_run_id(queue_path: Path, labels_path: Path) -> str:
    """Return a stable id for one (queue, labels) pairing.

    Used to namespace the browser's per-case clock storage so time from a
    different queue/labels run (e.g. a practice session) can never leak
    into a certificate run that happens to share a case id.
    """

    material = f"{Path(queue_path).resolve()}\n{Path(labels_path).resolve()}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _reject_non_finite(token: str) -> None:
    """``json.loads`` parse_constant hook: refuse NaN/Infinity/-Infinity."""

    raise ValueError(f"non-finite JSON constant is not allowed: {token}")


# --------------------------------------------------------------------------
# Queue building
# --------------------------------------------------------------------------


def _cid_for(doc_id: str, idx: object) -> str:
    return f"{doc_id}#{int(idx):03d}"


def _load_refs_by_cid(refs_path: Path) -> dict[str, dict]:
    by_cid: dict[str, dict] = {}
    with Path(refs_path).open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_cid[_cid_for(row["doc_id"], row["idx"])] = row
    return by_cid


def top_candidate_id(support_row: dict) -> str | None:
    """Pick the linker's top candidate id without touching its verdict.

    First the linker's witness record (``full_tuple.record_ids[0]``); else
    the record backed by the most per-element ``records`` entries, ties
    broken by the lowest record id; ``None`` when nothing is attested.
    """

    record_ids = support_row.get("full_tuple", {}).get("record_ids") or []
    if record_ids:
        return record_ids[0]
    counts: dict[str, int] = {}
    for support in support_row.get("elements", {}).values():
        for hit in support.get("records") or []:
            record_id = hit.get("record_id")
            if record_id:
                counts[record_id] = counts.get(record_id, 0) + 1
    if not counts:
        return None
    return min(counts, key=lambda rid: (-counts[rid], rid))


def citation_fields(support_row: dict) -> tuple[str | None, list[str], int | None, str | None]:
    """Read the citation's own parsed fields already used by the linker.

    ``support.jsonl`` holds the corrected linker input: each element's ``value`` is exactly
    the field the linker queried with, so this reuses it verbatim instead of
    re-parsing the raw string (which can disagree with a hand-corrected
    input, e.g. an OCR bracket typo the raw parser rejects but the corrected
    run already fixed upstream). ``value`` is citation input, never a
    verdict/score/status field.
    """

    elements = support_row.get("elements", {})
    title = elements.get("title", {}).get("value")
    year = elements.get("year", {}).get("value")
    venue = elements.get("venue", {}).get("value")
    author_value = elements.get("author", {}).get("value")
    if isinstance(author_value, str):
        authors = [author_value]
    elif isinstance(author_value, list):
        authors = [item for item in author_value if isinstance(item, str)]
    else:
        authors = []
    return title, authors, year, venue


class CandidateResolutionError(ValueError):
    """A chosen linker candidate id could not be resolved to metadata."""


def _ndltd_candidate(record: NdltdRecord) -> dict:
    years = record.ad_years()
    return {
        "record_id": record.record_id,
        "source": "ndltd",
        "title": record.title_zh or record.title_en,
        "authors": [record.author] if record.author else [],
        "year": years[0] if years else None,
        "venue": (f"{record.school or ''}{record.dept or ''}") or None,
        "url": record.url,
    }


def _ncl_candidate(item: dict) -> dict:
    return {
        "record_id": item["record_id"],
        "source": "ncl",
        "title": item.get("title"),
        "authors": [a for a in (item.get("authors") or []) if isinstance(a, str)],
        "year": item.get("year"),
        "venue": item.get("venue"),
        "url": item.get("url"),
    }


def _ncl_record_from_snapshot(snapshot_root: Path, record_id: str) -> dict | None:
    """Look up one NCL record by id from cached search snapshots.

    Reads the already-recorded snapshot payloads on disk; never re-searches
    (a re-search can miss the exact query rung that originally surfaced the
    id, silently turning a real candidate into ``null``).
    """

    ncl_dir = Path(snapshot_root) / "ncl"
    if not ncl_dir.is_dir():
        return None
    for path in sorted(ncl_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        for item in payload.get("records") or []:
            if isinstance(item, dict) and item.get("record_id") == record_id:
                return item
    return None


def resolve_candidate(
    record_id: str | None,
    ndltd_index: NdltdIndex | None,
    snapshot_root: Path,
) -> dict | None:
    """Resolve one chosen candidate id to its full metadata (no verdict fields).

    Returns ``None`` only when there was no chosen id at all. A chosen id
    that fails to resolve is a data problem, not a display state: it raises
    ``CandidateResolutionError`` rather than silently becoming ``candidate:
    null`` (which would wrongly send a real linker hit down the manual
    unresolvable path).
    """

    if record_id is None:
        return None
    if record_id.startswith("ndltd:"):
        record = ndltd_index.get(record_id) if ndltd_index is not None else None
        if record is None:
            raise CandidateResolutionError(
                f"NDLTD candidate {record_id!r} did not resolve to a record"
            )
        return _ndltd_candidate(record)
    if record_id.startswith("ncl:"):
        item = _ncl_record_from_snapshot(snapshot_root, record_id)
        if item is None:
            raise CandidateResolutionError(
                f"NCL candidate {record_id!r} was not found in the snapshot store"
            )
        return _ncl_candidate(item)
    raise CandidateResolutionError(f"unrecognized candidate id source: {record_id!r}")


def build_queue(support_path: Path, refs_path: Path) -> list[dict]:
    """Build one queue row per linker output line (no verdict/score/status)."""

    refs_by_cid = _load_refs_by_cid(refs_path)
    try:
        ndltd_index: NdltdIndex | None = NdltdIndex()
    except IndexUnavailable:
        ndltd_index = None
    snapshot_root = _snapshot_root()

    rows: list[dict] = []
    with Path(support_path).open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            support_row = json.loads(line)
            cid = support_row["cid"]
            refs_row = refs_by_cid.get(cid)
            if refs_row is None:
                raise ValueError(f"no refs row for case {cid}")
            doc_id, idx_text = cid.rsplit("#", 1)
            title, authors, year, venue = citation_fields(support_row)
            candidate_id = top_candidate_id(support_row)
            try:
                candidate = resolve_candidate(candidate_id, ndltd_index, snapshot_root)
            except CandidateResolutionError as exc:
                raise CandidateResolutionError(f"case {cid}: {exc}") from exc
            rows.append(
                {
                    "case_id": cid,
                    "doc_id": doc_id,
                    "idx": int(idx_text),
                    "raw": refs_row.get("raw", ""),
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "venue": venue,
                    "candidate": candidate,
                }
            )
    return rows


def write_queue(rows: list[dict], out_path: Path) -> None:
    with Path(out_path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_queue(path: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_queue_command(support: Path, refs: Path, out: Path) -> int:
    rows = build_queue(support, refs)
    write_queue(rows, out)
    return len(rows)


# --------------------------------------------------------------------------
# Labels: one append-only log, one reducer, no row_id/undo_of
# --------------------------------------------------------------------------


def is_valid_label(label: object) -> bool:
    return isinstance(label, str) and (
        label in _FIXED_LABELS or bool(_ERROR_LABEL_RE.match(label))
    )


def _is_genuine_family(label: str) -> bool:
    return (
        label == "genuine"
        or label == "genuine:venue_variant"
        or label.startswith("genuine_with_error(")
    )


def _now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def _channels_text(channels: object) -> str:
    if isinstance(channels, (list, tuple)):
        return ",".join(str(item) for item in channels)
    return str(channels or "")


def _clean_search_queries(value: object) -> list[dict]:
    if not isinstance(value, list):
        return []
    cleaned: list[dict] = []
    for item in value:
        if isinstance(item, dict) and "channel" in item:
            cleaned.append(
                {"channel": str(item.get("channel", "")), "query": str(item.get("query", ""))}
            )
    return cleaned


def build_decision_row(payload: dict, tool_version: str = __version__) -> dict:
    """Build one append-only decision row. ``label: None`` means "clear".

    ``doc_id``/``citation_idx``/``linker_had_candidate`` must already be the
    server's own queue-row values, never client-supplied ones — the caller
    (``AnnotateHandler``) is responsible for that substitution. ``op_id``
    must already be the client's own idempotency key.
    """

    return {
        "op_id": str(payload["op_id"]),
        "doc_id": str(payload["doc_id"]),
        "citation_idx": int(payload["citation_idx"]),
        "label": payload.get("label"),
        "linker_had_candidate": bool(payload["linker_had_candidate"]),
        "search_channels": _channels_text(payload.get("search_channels")),
        "search_queries": _clean_search_queries(payload.get("search_queries")),
        "record_id": str(payload.get("record_id") or "none"),
        "minutes": round(float(payload.get("minutes", 0.0)), 3),
        "notes": str(payload.get("notes", "")),
        "case_id": str(payload.get("case_id", "")),
        "decided_at": _now_iso(),
        "tool_version": tool_version,
    }


def final_labels(rows: list[dict], known_case_ids: object = None) -> dict[str, dict]:
    """Reduce the append-only log: last row per ``case_id`` wins.

    ``label: None`` clears the case (it becomes absent from the result).
    This is the one state model — the page, ``/final.json``, and any other
    consumer all read through this single function. It validates as it
    goes and raises ``ValueError`` on a duplicate ``op_id``, a ``case_id``
    outside ``known_case_ids`` (when given), or a non-null label that is
    not one of the manual's labels — malformed log data must never be
    silently reinterpreted.
    """

    seen_op_ids: set[str] = set()
    final: dict[str, dict] = {}
    for row in rows:
        op_id = row.get("op_id")
        if not op_id or not isinstance(op_id, str):
            raise ValueError(f"row is missing a usable op_id: {row!r}")
        if op_id in seen_op_ids:
            raise ValueError(f"duplicate op_id: {op_id}")
        seen_op_ids.add(op_id)

        case_id = row.get("case_id")
        if known_case_ids is not None and case_id not in known_case_ids:
            raise ValueError(f"unknown case_id: {case_id!r}")

        label = row.get("label")
        if label is None:
            final.pop(case_id, None)
            continue
        if not is_valid_label(label):
            raise ValueError(f"row {op_id!r} has a label outside the manual set: {label!r}")
        final[case_id] = row
    return final


# --------------------------------------------------------------------------
# Durable, torn-log-refusing append-only file
# --------------------------------------------------------------------------


class TornLogError(Exception):
    """The labels file's tail is unreadable (a torn write); pass --repair."""


def load_and_validate_labels(labels_path: Path) -> list[dict]:
    """Read the whole append-only log; raise on any corruption.

    A missing trailing newline, or a final line that is not valid UTF-8
    JSON, is a ``TornLogError`` (recoverable with ``--repair``: it is what a
    process killed mid-write leaves behind). Anything else — a broken or
    blank line that is *not* the last one — is real corruption and always
    raises ``ValueError``; that case is never auto-repaired. ``NaN``/
    ``Infinity``/``-Infinity`` JSON constants are refused wherever they
    appear.
    """

    path = Path(labels_path)
    if not path.is_file():
        return []
    data = path.read_bytes()
    if not data:
        return []
    if not data.endswith(b"\n"):
        raise TornLogError(f"{path}: file does not end with a newline (a torn tail)")

    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()  # the single artifact of splitting on a trailing "\n"
    last_index = len(lines) - 1
    rows: list[dict] = []
    for index, line_bytes in enumerate(lines):
        if not line_bytes.strip():
            problem = ValueError(f"{path}: line {index + 1} is blank")
            if index == last_index:
                raise TornLogError(str(problem)) from problem
            raise problem
        try:
            row = json.loads(line_bytes.decode("utf-8"), parse_constant=_reject_non_finite)
            if not isinstance(row, dict):
                raise ValueError("line is not a JSON object")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            if index == last_index:
                raise TornLogError(f"{path}: last line is unreadable ({exc})") from exc
            raise ValueError(f"{path}: line {index + 1} is corrupt (not the last line): {exc}") from exc
        rows.append(row)
    return rows


def _split_off_last_line(data: bytes) -> tuple[bytes, bytes]:
    """Split torn ``data`` into (clean prefix ending in ``\\n``, damaged tail)."""

    if data.endswith(b"\n"):
        body = data[:-1]
        newline_index = body.rfind(b"\n")
    else:
        newline_index = data.rfind(b"\n")
    if newline_index == -1:
        return b"", data
    return data[: newline_index + 1], data[newline_index + 1 :]


def _write_all(fd: int, data: bytes) -> None:
    """Write every byte of ``data`` to ``fd``; a short write is fatal, not silent."""

    view = memoryview(data)
    written = 0
    while written < len(data):
        count = os.write(fd, view[written:])
        if count <= 0:
            raise OSError("os.write made no progress")
        written += count


def _fsync_dir(directory: Path) -> None:
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_replace(path: Path, content: bytes) -> None:
    """Durably replace ``path`` with ``content`` (write, fsync, then rename)."""

    temporary = path.with_name(path.name + ".repair-tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        _write_all(fd, content)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)


def _create_archive_file(path: Path) -> tuple[int, Path]:
    """Exclusively create a fresh, collision-proof ``<path>.torn-*`` file.

    Timestamp resolution alone (one second) is not enough to avoid
    clobbering a previous archive within the same run; this adds a random
    suffix and retries under ``O_EXCL`` until a genuinely new name wins.
    """

    while True:
        timestamp = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%dT%H%M%S")
        suffix = secrets.token_hex(4)
        candidate = path.with_name(f"{path.name}.torn-{timestamp}-{suffix}")
        try:
            fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            continue
        return fd, candidate


def _describe_quarantined_tail(tail: bytes) -> str | None:
    """If the archived tail is a complete-but-unterminated JSON row, name it."""

    try:
        row = json.loads(tail.rstrip(b"\n").decode("utf-8"), parse_constant=_reject_non_finite)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(row, dict):
        return None
    return f"op_id={row.get('op_id')!r} case_id={row.get('case_id')!r}"


def repair_labels_file(labels_path: Path) -> Path | None:
    """Archive a torn tail and truncate to the last good line.

    Returns the archive path, or ``None`` if the file was already clean.
    A non-tail corruption (``ValueError`` from ``load_and_validate_labels``)
    is never repaired here — it propagates so the operator investigates it.
    The archive is created exclusively (never overwrites an existing file),
    fsynced, and the truncated main file plus its directory are fsynced too.
    """

    path = Path(labels_path)
    if not path.is_file():
        return None
    try:
        load_and_validate_labels(path)
    except TornLogError:
        pass
    else:
        return None

    data = path.read_bytes()
    prefix, tail = _split_off_last_line(data)

    fd, archive_path = _create_archive_file(path)
    try:
        _write_all(fd, tail)
        os.fsync(fd)
    finally:
        os.close(fd)

    _atomic_replace(path, prefix)
    _fsync_dir(path.parent)

    quarantined = _describe_quarantined_tail(tail)
    if quarantined is not None:
        print(f"repair: quarantined a syntactically complete row ({quarantined}); reconcile it manually")
    return archive_path


def append_label(labels_path: Path, row: dict) -> None:
    """Append one line durably: write every byte, then ``fsync``.

    Loops on ``os.write`` until the whole encoded line is written (a short
    write is not silently accepted), then ``fsync``s the file. On first
    creation, also ``fsync``s the parent directory so the new directory
    entry itself survives a crash. ``allow_nan=False`` refuses to write a
    non-finite ``minutes`` value as a non-standard JSON token.
    """

    path = Path(labels_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    encoded = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        _write_all(fd, encoded)
        os.fsync(fd)
    finally:
        os.close(fd)
    if is_new:
        _fsync_dir(path.parent)


def _check_label_rules(label: str, payload: dict, queue_row: dict) -> str | None:
    """Enforce the manual's hard constraints server-side; return an error code or None."""

    if label == "unresolvable_timeout":
        minutes = payload.get("minutes")
        if (
            not isinstance(minutes, (int, float))
            or isinstance(minutes, bool)
            or not math.isfinite(minutes)
            or minutes < 5
        ):
            return "unresolvable_timeout_requires_five_minutes"
    if label == "unresolvable":
        channels = payload.get("search_channels")
        channel_set = set(channels) if isinstance(channels, list) else set()
        if not _BOTH_MANUAL_CHANNELS <= channel_set:
            return "unresolvable_requires_both_manual_search_channels"
    if _is_genuine_family(label) and queue_row["candidate"] is None:
        record_id = payload.get("record_id")
        if not record_id or record_id == "none":
            return "genuine_without_a_candidate_requires_a_typed_record_id"
    return None


# --------------------------------------------------------------------------
# Display-only diff highlighting (difflib; never changes logged values)
# --------------------------------------------------------------------------

_TAI_EQUIV = str.maketrans({"臺": "台"})


def _diff_char(ch: str) -> str:
    normalized = unicodedata.normalize("NFKC", ch)
    if len(normalized) != 1:
        normalized = ch
    return normalized.translate(_TAI_EQUIV)


def _diff_key(value: str) -> str:
    return "".join(_diff_char(ch) for ch in value)


def highlight_pair(a: str | None, b: str | None) -> tuple[str, str]:
    """Return escaped HTML for *a*/*b* with mismatched runs marked.

    Equivalence is judged after normalizing full/half width and 台/臺 for
    matching only; the text shown is always the original, unmodified value.
    """

    a_text = a or ""
    b_text = b or ""
    matcher = difflib.SequenceMatcher(
        None, _diff_key(a_text), _diff_key(b_text), autojunk=False
    )
    a_parts: list[str] = []
    b_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        a_chunk = html.escape(a_text[i1:i2])
        b_chunk = html.escape(b_text[j1:j2])
        if tag == "equal":
            a_parts.append(a_chunk)
            b_parts.append(b_chunk)
        else:
            if a_chunk:
                a_parts.append(f'<mark class="diffmark">{a_chunk}</mark>')
            if b_chunk:
                b_parts.append(f'<mark class="diffmark">{b_chunk}</mark>')
    return "".join(a_parts) or "—", "".join(b_parts) or "—"


def year_delta_text(citation_year: int | None, candidate_year: int | None) -> str:
    """Return a bare numeric year difference; never a match/found word."""

    if citation_year is None or candidate_year is None:
        return "?"
    delta = citation_year - candidate_year
    return f"{'+' if delta >= 0 else ''}{delta}y"


def primo_url(title: str | None) -> str:
    query = quote(title or "", safe="")
    return (
        "https://ncltw.primo.exlibrisgroup.com/discovery/search"
        f"?query=any,contains,{query}&tab=Everything&search_scope=MyInst_and_CI"
        "&vid=886NCL_INST:LIB&offset=0"
    )


# --------------------------------------------------------------------------
# HTML rendering (stdlib only; one inline page)
# --------------------------------------------------------------------------

_CSS = """
:root { color-scheme: light; }
body { font-family: -apple-system, "Noto Sans TC", sans-serif; margin: 0; background: #f6f6f4; color: #1a1a1a; }
header#progress-bar { position: sticky; top: 0; z-index: 10; background: #1a1a1a; color: #fff; padding: 8px 14px; display: flex; justify-content: space-between; align-items: center; font-size: 14px; }
header#progress-bar a { color: #9fd3ff; }
#armed-badge { display: none; background: #2563eb; color: #fff; border-radius: 4px; padding: 1px 6px; margin-left: 8px; font-size: 12px; }
main { max-width: 900px; margin: 0 auto; padding: 12px; }
.banner { background: #fdecea; border: 1px solid #f5b0a8; color: #7a271a; padding: 8px 10px; border-radius: 6px; margin-bottom: 10px; font-size: 13px; }
h2 { font-size: 15px; color: #555; margin: 18px 0 8px; }
article.case { background: #fff; border: 1px solid #ddd; border-radius: 6px; margin-bottom: 10px; padding: 10px 12px; }
article.case.focused { outline: 3px solid #2563eb; }
article.case.done { opacity: 0.75; }
.raw { font-size: 13px; color: #444; margin-bottom: 6px; }
table.compare { width: 100%; border-collapse: collapse; font-size: 14px; margin-bottom: 6px; }
table.compare th { text-align: left; width: 60px; color: #777; font-weight: 600; vertical-align: top; padding: 2px 6px 2px 0; }
table.compare thead th { color: #999; font-weight: 500; font-size: 11px; text-transform: uppercase; }
table.compare td { padding: 2px 8px; vertical-align: top; }
table.compare td.cand { border-left: 1px solid #eee; }
mark.diffmark { background: #ffe1a8; padding: 0 1px; }
.field { font-size: 14px; margin: 2px 0; }
.status { font-size: 12px; color: #2563eb; min-height: 14px; }
.status.saving { color: #2563eb; font-style: italic; }
.status.retry { color: #b45309; }
.status.rejected { color: #c0392b; }
.candmeta { font-size: 12px; color: #777; margin-bottom: 6px; }
.detail { display: none; margin-top: 8px; border-top: 1px dashed #ccc; padding-top: 8px; }
article.case.open .detail { display: block; }
.searchlinks a, .searchlinks button { margin-right: 8px; font-size: 13px; }
.timer { font-family: monospace; font-size: 16px; margin: 6px 0; }
.timer.overtime { color: #c0392b; font-weight: bold; }
.labelbuttons button { margin: 2px 4px 2px 0; font-size: 12px; padding: 4px 6px; }
label { display: block; font-size: 12px; color: #555; margin-top: 6px; }
input[type=text], textarea { width: 100%; box-sizing: border-box; font-size: 13px; padding: 4px; }
"""

_JS = """
(function () {
  const INITIAL = Object.assign({}, INITIAL_STATE);
  const RUN = (typeof RUN_ID === 'string' && RUN_ID) ? RUN_ID : 'no-run-id';
  const allCases = Array.from(document.querySelectorAll('article.case'));
  const totalCases = allCases.length;
  const CLOCK_PREFIX = 'citelink-clock:' + RUN + ':';
  const DRAFT_PREFIX = 'citelink-draft:' + RUN + ':';
  const memoryClock = {};
  let storageOk = true;
  let activeCardEl = null;

  function isTypingTarget(el) {
    return !!el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA');
  }

  function newOpId() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    return 'op-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
  }

  function setNamedBanner(id, text) {
    const main = document.querySelector('main');
    if (!main) return;
    let el = document.getElementById(id);
    if (!el) {
      el = document.createElement('div');
      el.id = id;
      el.className = 'banner';
      main.insertBefore(el, main.firstChild);
    }
    el.textContent = text;
  }

  function clearNamedBanner(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
  }

  function showBanner(text) {
    setNamedBanner('storage-banner', text);
  }

  // -- per-case clock: accumulated active milliseconds, run-scoped ----------

  function loadAccumulated(caseId) {
    try {
      const raw = localStorage.getItem(CLOCK_PREFIX + caseId);
      return raw ? (parseInt(raw, 10) || 0) : 0;
    } catch (e) {
      storageOk = false;
      return memoryClock[caseId] || 0;
    }
  }

  function saveAccumulated(caseId, ms) {
    try {
      localStorage.setItem(CLOCK_PREFIX + caseId, String(ms));
    } catch (e) {
      storageOk = false;
      memoryClock[caseId] = ms;
    }
  }

  function pauseCard(article) {
    if (!article || !article._resumedAt) return;
    const elapsed = Date.now() - article._resumedAt;
    saveAccumulated(article.dataset.caseId, loadAccumulated(article.dataset.caseId) + elapsed);
    article._resumedAt = Date.now();
  }

  function resumeCard(article) {
    if (!article) return;
    article._resumedAt = Date.now();
  }

  function accumulatedMs(article) {
    const base = loadAccumulated(article.dataset.caseId);
    return article._resumedAt ? base + (Date.now() - article._resumedAt) : base;
  }

  // Periodically write the active card's elapsed time to storage so a
  // reload, tab hide, or page unload never loses it (pauseCard now also
  // resets _resumedAt to "now", so this is a flush, not a real pause).
  function flushActiveClock() {
    if (activeCardEl && activeCardEl._resumedAt) pauseCard(activeCardEl);
  }
  setInterval(flushActiveClock, 5000);
  document.addEventListener('visibilitychange', () => { if (document.hidden) flushActiveClock(); });
  window.addEventListener('pagehide', flushActiveClock);

  function scrollIntoViewSafe(el) {
    try { el.scrollIntoView({ block: 'center', behavior: 'smooth' }); } catch (e) { /* headless/older browsers */ }
  }

  function updateTimerDisplay(article) {
    const ms = accumulatedMs(article);
    const timerEl = article.querySelector('[data-role="timer"]');
    const timeoutBtn = article.querySelector('[data-role="timeout-btn"]');
    const totalSeconds = Math.floor(ms / 1000);
    if (timerEl) {
      const m = String(Math.floor(totalSeconds / 60)).padStart(2, '0');
      const s = String(totalSeconds % 60).padStart(2, '0');
      timerEl.textContent = m + ':' + s;
      timerEl.classList.toggle('overtime', totalSeconds >= 300);
    }
    if (timeoutBtn) timeoutBtn.disabled = !(ms >= 300000) || article.classList.contains('done');
  }

  setInterval(() => {
    if (activeCardEl) updateTimerDisplay(activeCardEl);
  }, 1000);

  function setActive(article) {
    if (!article) return;
    if (article !== activeCardEl) {
      if (activeCardEl) pauseCard(activeCardEl);
      activeCardEl = article;
      resumeCard(article);
      allCases.forEach((c) => c.classList.toggle('focused', c === article));
    }
    scrollIntoViewSafe(article);
    updateTimerDisplay(article);
  }

  function updateProgress() {
    const done = allCases.filter((c) => c.classList.contains('done')).length;
    document.getElementById('progress-summary').textContent = done + '/' + totalCases + ' done';
    // The banner reflects the current done/total on every render, so
    // clearing a case (or reopening one for correction) that drops done
    // below total immediately removes it, and it reappears once every
    // case has a current label again.
    if (totalCases > 0 && done === totalCases) {
      setNamedBanner('all-done-banner', 'All done — every case has a current label.');
    } else {
      clearNamedBanner('all-done-banner');
    }
  }

  function showAllDone() {
    if (activeCardEl) pauseCard(activeCardEl);
    activeCardEl = null;
    allCases.forEach((c) => c.classList.remove('focused'));
  }

  function setStatus(article, text, cls) {
    const el = article.querySelector('[data-role="status"]');
    if (!el) return;
    el.textContent = text;
    el.classList.remove('saving', 'retry', 'rejected');
    if (cls) el.classList.add(cls);
  }

  function renderCardState(article, currentRow) {
    if (currentRow && currentRow.label) {
      setStatus(article, 'current: ' + currentRow.label);
      article.classList.add('done');
    } else {
      setStatus(article, '');
      article.classList.remove('done');
    }
  }

  function nextUndoneFrom(article) {
    const start = allCases.indexOf(article);
    const from = start === -1 ? 0 : start;
    for (let step = 1; step <= allCases.length; step++) {
      const candidate = allCases[(from + step) % allCases.length];
      if (!candidate.classList.contains('done')) return candidate;
    }
    return null;
  }

  function advanceToNextUndone(fromArticle) {
    const next = nextUndoneFrom(fromArticle);
    if (next) setActive(next);
    else { updateProgress(); showAllDone(); }
  }

  // -- in-progress evidence (search channels/queries, record id, notes) ----
  // run-scoped so it never mixes across a practice vs. certificate run.

  function draftKey(caseId) {
    return DRAFT_PREFIX + caseId;
  }

  function loadDraft(article) {
    try {
      const raw = localStorage.getItem(draftKey(article.dataset.caseId));
      return raw ? JSON.parse(raw) : null;
    } catch (e) {
      storageOk = false;
      return null;
    }
  }

  function saveDraft(article) {
    const recordIdInput = article.querySelector('[data-role="record-id"]');
    const notesInput = article.querySelector('[data-role="notes"]');
    const draft = {
      channels: article._channels || [],
      queries: article._queries || [],
      recordId: recordIdInput ? recordIdInput.value : '',
      notes: notesInput ? notesInput.value : '',
    };
    try {
      localStorage.setItem(draftKey(article.dataset.caseId), JSON.stringify(draft));
    } catch (e) {
      storageOk = false;
    }
  }

  function clearDraft(article) {
    try { localStorage.removeItem(draftKey(article.dataset.caseId)); } catch (e) { /* ignore */ }
  }

  function restoreDraft(article) {
    const draft = loadDraft(article);
    if (!draft) return;
    article._channels = Array.isArray(draft.channels) ? draft.channels : [];
    article._queries = Array.isArray(draft.queries) ? draft.queries : [];
    const recordIdInput = article.querySelector('[data-role="record-id"]');
    const notesInput = article.querySelector('[data-role="notes"]');
    if (recordIdInput && draft.recordId) recordIdInput.value = draft.recordId;
    if (notesInput && draft.notes) notesInput.value = draft.notes;
  }

  function trackQuery(article, channel, query) {
    if (!article) return;
    article._channels = article._channels || [];
    if (article._channels.indexOf(channel) === -1) article._channels.push(channel);
    article._queries = article._queries || [];
    article._queries.push({ channel: channel, query: query || '' });
    saveDraft(article);
  }

  function toggleOpen(article) {
    article.classList.toggle('open');
  }

  // -- saving: fresh op_id per new action; a failed save freezes exactly
  // the object that failed so 'r' can resend it verbatim ------------------

  const ERROR_TEXT = {
    invalid_json: 'invalid request',
    invalid_payload: 'invalid request',
    missing_op_id: 'invalid request',
    unknown_case: 'unknown case',
    invalid_label: 'invalid label',
    unresolvable_timeout_requires_five_minutes: 'timeout needs 5 minutes active',
    unresolvable_requires_both_manual_search_channels: 'needs both search channels',
    genuine_without_a_candidate_requires_a_typed_record_id: 'needs a typed record id',
    labels_file_corrupt: 'labels file error — tell the operator',
    append_failed: 'save failed — tell the operator',
    reducer_error: 'labels file error — tell the operator',
  };

  function describeError(code) {
    return ERROR_TEXT[code] || ('not saved: ' + (code || 'unknown error'));
  }

  function buildPayload(article, label, opId) {
    const hasCandidate = article.dataset.hasCandidate === '1';
    const isGenuineFamily = label !== null && (
      label === 'genuine' || label === 'genuine:venue_variant' || label.indexOf('genuine_with_error') === 0
    );
    const recordIdInput = article.querySelector('[data-role="record-id"]');
    const notesInput = article.querySelector('[data-role="notes"]');
    const typedRecordId = recordIdInput ? recordIdInput.value.trim() : '';
    const recordId = typedRecordId ||
      (isGenuineFamily && hasCandidate ? article.dataset.candidateId : '') || 'none';
    const channels = new Set(hasCandidate ? ['linker'] : []);
    (article._channels || []).forEach((c) => channels.add(c));
    const minutes = accumulatedMs(article) / 60000;
    return {
      op_id: opId,
      case_id: article.dataset.caseId,
      label: label,
      search_channels: Array.from(channels),
      search_queries: article._queries || [],
      record_id: recordId,
      minutes: Math.round(minutes * 100) / 100,
      notes: notesInput ? notesInput.value : '',
    };
  }

  function sendDecision(article, label, retryState) {
    if (!article) return;
    if (article._saving) { setStatus(article, 'saving, wait', 'saving'); return; }
    article._saving = true;
    setStatus(article, 'saving…', 'saving');

    let opId, bodyText;
    if (retryState) {
      // Resend the exact bytes sent before: a live object (e.g.
      // article._queries) could have changed since, so the frozen retry
      // holds an already-serialized string, never a reference into it.
      opId = retryState.opId;
      bodyText = retryState.body;
    } else {
      // Any action that is not an explicit retry supersedes whatever
      // retry was pending: fresh id, fresh payload, old one discarded.
      article._retry = null;
      opId = newOpId();
      bodyText = JSON.stringify(buildPayload(article, label, opId));
    }

    const hasAbort = 'AbortController' in window;
    const controller = hasAbort ? new AbortController() : null;
    const timeoutHandle = controller ? setTimeout(() => controller.abort(), 10000) : null;

    fetch('/label', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: bodyText,
      signal: controller ? controller.signal : undefined,
    })
      .then((response) => response.json().then((data) => ({ status: response.status, ok: response.ok, data: data })))
      .then((result) => {
        if (timeoutHandle) clearTimeout(timeoutHandle);
        if (!result.ok) {
          if (result.status >= 500) {
            // The server's own failure (e.g. a durability error): whether
            // the row actually landed is ambiguous, so keep the frozen
            // bytes retryable instead of discarding the pending action.
            article._retry = { opId: opId, body: bodyText };
            setStatus(article, describeError(result.data && result.data.error) + ' — press r to retry', 'retry');
          } else {
            // A definitive 4xx rule/input rejection: resending those
            // bytes unchanged would just fail again identically.
            article._retry = null;
            setStatus(article, describeError(result.data && result.data.error), 'rejected');
          }
          return;
        }
        article._retry = null;
        clearDraft(article);
        renderCardState(article, result.data.current);
        updateProgress();
        if (activeCardEl === article) advanceToNextUndone(article);
      })
      .catch(() => {
        if (timeoutHandle) clearTimeout(timeoutHandle);
        // Network failure or our own 10s abort: the request's outcome is
        // unknown, so freeze it exactly for a byte-identical retry.
        article._retry = { opId: opId, body: bodyText };
        setStatus(article, 'not saved — press r to retry', 'retry');
      })
      .finally(() => { article._saving = false; });
  }

  function retryActive() {
    const article = activeCardEl;
    if (!article || !article._retry) return;
    sendDecision(article, null, article._retry);
  }

  document.querySelectorAll('[data-label]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const article = btn.closest('article.case');
      setActive(article);
      sendDecision(article, btn.dataset.label);
    });
  });
  document.querySelectorAll('[data-role="copy-title"]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const article = btn.closest('article.case');
      if (navigator.clipboard) navigator.clipboard.writeText(btn.dataset.title || '').catch(() => {});
      trackQuery(article, btn.dataset.channel, btn.dataset.query);
    });
  });
  document.querySelectorAll('a[data-channel]').forEach((el) => {
    el.addEventListener('click', () => trackQuery(el.closest('article.case'), el.dataset.channel, el.dataset.query));
  });
  document.querySelectorAll('[data-role="record-id"], [data-role="notes"]').forEach((input) => {
    input.addEventListener('input', () => saveDraft(input.closest('article.case')));
  });
  document.addEventListener('click', (event) => {
    const article = event.target.closest('article.case');
    if (article) setActive(article);
  });
  let pendingThree = false;
  function showArmed(on) {
    const badge = document.getElementById('armed-badge');
    if (badge) badge.style.display = on ? 'inline' : 'none';
  }
  function clearPending() {
    pendingThree = false;
    showArmed(false);
  }
  document.addEventListener('focusin', (event) => {
    if (isTypingTarget(event.target)) clearPending();
    const article = event.target.closest && event.target.closest('article.case');
    if (article) setActive(article);
  });

  document.addEventListener('keydown', (event) => {
    if (isTypingTarget(event.target)) return;
    if (event.repeat || event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;
    const key = event.key.toLowerCase();
    if (key === 'j' || key === 'k') {
      clearPending();
      const idx = allCases.indexOf(activeCardEl);
      const nextIdx = key === 'j'
        ? Math.min((idx === -1 ? -1 : idx) + 1, allCases.length - 1)
        : Math.max((idx === -1 ? 1 : idx) - 1, 0);
      setActive(allCases[nextIdx]);
      event.preventDefault();
      return;
    }
    const article = activeCardEl;
    if (pendingThree) {
      clearPending();
      const map = { t: 'title', a: 'author', y: 'year', v: 'venue' };
      if (article && map[key]) {
        sendDecision(article, 'genuine_with_error(' + map[key] + ')');
        event.preventDefault();
      }
      return;
    }
    switch (key) {
      case '1':
        if (article) sendDecision(article, 'genuine');
        break;
      case '2':
        if (article) sendDecision(article, 'genuine:venue_variant');
        break;
      case '3':
        pendingThree = true;
        showArmed(true);
        break;
      case '0':
        if (article) sendDecision(article, 'unresolvable');
        break;
      case 'f':
        if (article) sendDecision(article, 'foreign_institution');
        break;
      case 'n':
        if (article) sendDecision(article, 'not_a_thesis');
        break;
      case '4':
        if (article) toggleOpen(article);
        break;
      case 'u':
        if (article) sendDecision(article, null);
        break;
      case 'r':
        retryActive();
        break;
      default:
        return;
    }
    event.preventDefault();
  });

  Object.keys(INITIAL).forEach((caseId) => {
    const article = document.querySelector('[data-case-id="' + CSS.escape(caseId) + '"]');
    if (article && INITIAL[caseId]) {
      renderCardState(article, { label: INITIAL[caseId] });
    }
  });
  allCases.forEach(restoreDraft);
  updateProgress();

  try {
    const probeKey = CLOCK_PREFIX + '__probe__';
    localStorage.setItem(probeKey, '1');
    localStorage.removeItem(probeKey);
  } catch (e) {
    storageOk = false;
  }
  if (!storageOk) {
    showBanner('This browser will not persist the per-case clock or draft evidence; a reload restarts them.');
  }

  const firstUndone = allCases.find((c) => !c.classList.contains('done'));
  if (firstUndone) setActive(firstUndone);
  else showAllDone();
})();
"""


def _render_comparison_rows(row: dict) -> str:
    candidate = row["candidate"]
    citation_values = {
        "title": row.get("title") or "",
        "author": "、".join(row.get("authors") or []),
        "year": row.get("year"),
        "venue": row.get("venue") or "",
    }
    candidate_values = {
        "title": candidate.get("title") or "",
        "author": "、".join(candidate.get("authors") or []),
        "year": candidate.get("year"),
        "venue": candidate.get("venue") or "",
    }
    labels = {"title": "Title", "author": "Author", "year": "Year", "venue": "Venue"}
    body_rows = []
    for field in ("title", "author", "year", "venue"):
        if field == "year":
            cite_html = html.escape(
                str(citation_values["year"]) if citation_values["year"] is not None else "—"
            )
            cand_number = html.escape(
                str(candidate_values["year"]) if candidate_values["year"] is not None else "—"
            )
            delta = year_delta_text(citation_values["year"], candidate_values["year"])
            cand_html = f'{cand_number} <span class="yeardelta">({html.escape(delta)})</span>'
        else:
            cite_html, cand_html = highlight_pair(citation_values[field], candidate_values[field])
        body_rows.append(
            f"<tr><th>{labels[field]}</th><td class=\"cite\">{cite_html}</td>"
            f'<td class="cand">{cand_html}</td></tr>'
        )
    header = "<thead><tr><th></th><th>Citation</th><th>Candidate record</th></tr></thead>"
    return header + "<tbody>" + "".join(body_rows) + "</tbody>"


def _render_case(row: dict) -> str:
    case_id = row["case_id"]
    dom_id = "case-" + case_id.replace("#", "-")
    candidate = row.get("candidate")
    has_candidate = candidate is not None
    raw_html = html.escape(row.get("raw", ""))

    if has_candidate:
        comparison_html = f'<table class="compare">{_render_comparison_rows(row)}</table>'
        candidate_meta = (
            '<div class="candmeta">source='
            f'{html.escape(candidate["source"])} record_id={html.escape(candidate["record_id"])} '
            f'<a href="{html.escape(candidate.get("url") or "#")}" target="_blank" rel="noopener">'
            "open record</a></div>"
        )
    else:
        fields = (
            ("Title", row.get("title")),
            ("Author", "、".join(row.get("authors") or [])),
            ("Year", row.get("year")),
            ("Venue", row.get("venue")),
        )
        comparison_html = "".join(
            f'<div class="field"><b>{html.escape(label)}</b> '
            f"{html.escape(str(value)) if value not in (None, '') else '—'}</div>"
            for label, value in fields
        )
        candidate_meta = ""

    title_for_search = row.get("title") or ""
    primo_href = primo_url(title_for_search)
    candidate_id_attr = html.escape(candidate["record_id"]) if has_candidate else ""
    query_attr = html.escape(title_for_search)

    detail_block = f"""
    <div class="detail" data-role="detail">
      {candidate_meta}
      <div class="searchlinks">
        <a href="https://ndltd.ncl.edu.tw/" target="_blank" rel="noopener" data-channel="ndltd_web" data-query="{query_attr}">Open NDLTD</a>
        <button type="button" data-role="copy-title" data-title="{query_attr}" data-channel="ndltd_web" data-query="{query_attr}">Copy title</button>
        <a href="{html.escape(primo_href)}" target="_blank" rel="noopener" data-channel="ncl_primo" data-query="{query_attr}">Open NCL Primo</a>
      </div>
      <div class="timer" data-role="timer">00:00</div>
      <label>Record ID<input type="text" data-role="record-id" placeholder="none"></label>
      <label>Notes<textarea data-role="notes" rows="2"></textarea></label>
      <div class="labelbuttons">
        <button type="button" data-label="genuine">1 genuine</button>
        <button type="button" data-label="genuine:venue_variant">2 venue variant</button>
        <button type="button" data-label="genuine_with_error(title)">3t title error</button>
        <button type="button" data-label="genuine_with_error(author)">3a author error</button>
        <button type="button" data-label="genuine_with_error(year)">3y year error</button>
        <button type="button" data-label="genuine_with_error(venue)">3v venue error</button>
        <button type="button" data-label="unresolvable">0 unresolvable</button>
        <button type="button" data-label="foreign_institution">f foreign institution</button>
        <button type="button" data-label="not_a_thesis">n not a thesis</button>
        <button type="button" data-role="timeout-btn" data-label="unresolvable_timeout" disabled>timeout (5:00+)</button>
      </div>
      <div class="clearhint">clear (undecided): u</div>
    </div>
    """

    open_class = "" if has_candidate else " open"
    candidate_attr = f' data-candidate-id="{candidate_id_attr}"' if has_candidate else ""
    return (
        f'<article class="case{open_class}" id="{dom_id}" data-case-id="{html.escape(case_id)}" '
        f'data-doc-id="{html.escape(row["doc_id"])}" data-idx="{row["idx"]}" '
        f'data-has-candidate="{"1" if has_candidate else "0"}"{candidate_attr}>'
        f'<div class="raw">{raw_html}</div>'
        f"{comparison_html}"
        '<div class="status" data-role="status"></div>'
        f"{detail_block}"
        "</article>"
    )


def _embed_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")


def render_page(rows: list[dict], labels_state: dict[str, str], run_id: str = "") -> bytes:
    quick_html = "".join(_render_case(row) for row in rows if row["candidate"] is not None)
    detail_only_html = "".join(_render_case(row) for row in rows if row["candidate"] is None)
    state_json = _embed_json(labels_state)
    run_id_json = _embed_json(run_id)
    page = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>citelink annotate</title><style>" + _CSS + "</style></head><body>"
        '<header id="progress-bar"><span>'
        '<span id="progress-summary">0/0 done</span>'
        '<span id="armed-badge">3 armed – press t/a/y/v</span>'
        "</span>"
        '<a href="/export" download="labels.jsonl">Export labels</a></header>'
        "<main>"
        '<section id="quick-list"><h2>Candidate record shown</h2>'
        + quick_html
        + "</section>"
        '<section id="no-candidate-list"><h2>No candidate record</h2>'
        + detail_only_html
        + "</section>"
        "</main>"
        "<script>const INITIAL_STATE = " + state_json + "; const RUN_ID = " + run_id_json + ";</script>"
        "<script>" + _JS + "</script>"
        "</body></html>"
    )
    return page.encode("utf-8")


# --------------------------------------------------------------------------
# HTTP server
# --------------------------------------------------------------------------


class AnnotateHandler(http.server.BaseHTTPRequestHandler):
    queue_rows: list[dict] = []
    case_by_id: dict[str, dict] = {}
    labels_path: Path = Path("labels.jsonl")
    run_id: str = ""
    tool_version: str = __version__
    server_version = "citelink-annotate/1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        pass

    def do_GET(self) -> None:  # noqa: N802 - stdlib method name
        if self.path in ("/", ""):
            self._send_index()
        elif self.path == "/final.json":
            self._send_final_json()
        elif self.path == "/export":
            self._send_export()
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802 - stdlib method name
        if self.path == "/label":
            self._handle_label()
        else:
            self.send_error(404)

    def _current_labels(self) -> tuple[list[dict], dict[str, dict]]:
        rows = load_and_validate_labels(self.labels_path)
        current = final_labels(rows, known_case_ids=set(self.case_by_id))
        return rows, current

    def _send_index(self) -> None:
        try:
            _, current = self._current_labels()
        except (TornLogError, ValueError) as exc:
            self._send_text(500, f"labels file error: {exc}")
            return
        state = {case_id: row["label"] for case_id, row in current.items()}
        body = render_page(self.queue_rows, state, self.run_id)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_final_json(self) -> None:
        try:
            _, current = self._current_labels()
        except (TornLogError, ValueError) as exc:
            self._send_json(500, {"error": str(exc)})
            return
        ordered = [current[case_id] for case_id in sorted(current)]
        self._send_json(200, ordered)

    def _send_export(self) -> None:
        path = Path(self.labels_path)
        data = path.read_bytes() if path.is_file() else b""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _handle_label(self) -> None:
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw_body = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_non_finite)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self._send_json(400, {"error": "invalid_json"})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": "invalid_payload"})
            return

        op_id = payload.get("op_id")
        if not isinstance(op_id, str) or not op_id:
            self._send_json(400, {"error": "missing_op_id"})
            return

        queue_row = self.case_by_id.get(payload.get("case_id"))
        if queue_row is None:
            self._send_json(400, {"error": "unknown_case"})
            return

        try:
            rows, current = self._current_labels()
        except (TornLogError, ValueError) as exc:
            self._send_json(500, {"error": f"labels_file_corrupt: {exc}"})
            return

        existing = next((row for row in rows if row.get("op_id") == op_id), None)
        if existing is not None:
            # Idempotent retry: never append twice for the same op_id.
            self._send_json(
                200, {"case_id": existing["case_id"], "current": current.get(existing["case_id"])}
            )
            return

        label = payload.get("label")
        if label is not None:
            if not is_valid_label(label):
                self._send_json(400, {"error": "invalid_label"})
                return
            rule_error = _check_label_rules(label, payload, queue_row)
            if rule_error is not None:
                self._send_json(400, {"error": rule_error})
                return

        merged = dict(payload)
        merged["doc_id"] = queue_row["doc_id"]
        merged["citation_idx"] = queue_row["idx"]
        merged["linker_had_candidate"] = queue_row["candidate"] is not None
        row = build_decision_row(merged, self.tool_version)

        try:
            append_label(self.labels_path, row)
        except OSError as exc:
            self._send_json(500, {"error": f"append_failed: {exc}"})
            return

        rows.append(row)
        try:
            new_current = final_labels(rows, known_case_ids=set(self.case_by_id))
        except ValueError as exc:
            self._send_json(500, {"error": f"reducer_error: {exc}"})
            return
        self._send_json(200, {"case_id": row["case_id"], "current": new_current.get(row["case_id"])})

    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: int, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def build_server(
    queue_rows: list[dict],
    queue_path: Path,
    labels_path: Path,
    host: str = "127.0.0.1",
    port: int = 3811,
) -> http.server.HTTPServer:
    handler_cls = type(
        "BoundAnnotateHandler",
        (AnnotateHandler,),
        {
            "queue_rows": queue_rows,
            "case_by_id": {row["case_id"]: row for row in queue_rows},
            "labels_path": Path(labels_path),
            "run_id": compute_run_id(queue_path, labels_path),
            "tool_version": __version__,
        },
    )
    return http.server.HTTPServer((host, port), handler_cls)


def serve(
    queue_path: Path,
    labels_path: Path,
    host: str = "127.0.0.1",
    port: int = 3811,
    repair: bool = False,
) -> None:
    queue_path = Path(queue_path)
    labels_path = Path(labels_path)
    if repair:
        archived = repair_labels_file(labels_path)
        if archived is not None:
            print(f"repaired: archived the torn tail to {archived}")
    # Refuse to serve a torn/corrupt log, syntactically or semantically; a
    # clean, reducer-valid start is a precondition, never something a live
    # request has to discover and work around after binding.
    rows_on_disk = load_and_validate_labels(labels_path)
    rows = load_queue(queue_path)
    final_labels(rows_on_disk, known_case_ids={row["case_id"] for row in rows})
    server = build_server(rows, queue_path, labels_path, host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


__all__ = [
    "AnnotateHandler",
    "CandidateResolutionError",
    "TornLogError",
    "append_label",
    "build_decision_row",
    "build_queue",
    "build_server",
    "citation_fields",
    "compute_run_id",
    "final_labels",
    "highlight_pair",
    "is_valid_label",
    "load_and_validate_labels",
    "load_queue",
    "primo_url",
    "render_page",
    "repair_labels_file",
    "resolve_candidate",
    "run_queue_command",
    "serve",
    "top_candidate_id",
    "write_queue",
    "year_delta_text",
]
