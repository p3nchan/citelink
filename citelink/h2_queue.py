"""H2 confirmation queue.

After the procedure freeze: the registered procedure (parse with ditto carry →
``Linker.link`` in replay) runs in memory over the cal and test items (registered
``cal_mode`` ``all_genuine``: the test draws only), one item at a time, in the
seeded order ``random.Random(f"{seed}:queue")``.  Per item only
the display candidate (``annotate.top_candidate_id``) and the citation's own parsed
fields (``annotate.citation_fields``) are kept; the support map is dropped before
the next item.  No score or verdict is computed.  The only files written are
``candidates.json`` and ``queue.jsonl`` under ``DATA_ROOT/h2-corpus/queue/``; the
queue digest is registered as ``h2-queue``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

from . import annotate, custody
from . import h2_procedure as hp
from .h2_collect import Item, _carried, _read_rows
from .h2_procedure import PACKAGE_ID as PROCEDURE_ID
from .h2_procedure import _citation, _jsonable
from .ndltd import NdltdIndex

QUEUE_ID = "h2-queue"
QUEUE_KINDS = frozenset({"cal", "test"})
CAL_MODES = hp.CAL_MODES
ROW_KEYS = ("case_id", "doc_id", "idx", "raw", "title", "authors", "year", "venue", "candidate")
FORBIDDEN_KEYS = frozenset({"score", "verdict", "status", "full_tuple", "channels"})
CANDIDATES_NAME = "candidates.json"
QUEUE_NAME = "queue.jsonl"


class QueueError(Exception):
    """A custody or firewall rule refuses the build."""


def case_id(item: Item) -> str:
    """The tool's case id ``doc#idx`` (no kind: the annotator does not learn cal vs test)."""
    _, doc_id, idx = item
    return f"{doc_id}#{int(idx):03d}"


def confirmation_items(splits: dict, cal_mode: str = "labeled") -> list[Item]:
    """Every cal citation and the one drawn citation per test document;
    under ``all_genuine`` cal needs no labels, so only the test draws."""
    if cal_mode not in CAL_MODES:
        raise ValueError(f"cal_mode must be one of {CAL_MODES}")
    items: list[Item] = []
    for entry in splits.get("cal", []) if cal_mode == "labeled" else ():
        for idx in entry["citations"]:
            items.append(("cal", str(entry["doc_id"]), int(idx)))
    for entry in splits.get("test", []):
        items.append(("test", str(entry["doc_id"]), int(entry["idx"])))
    _by_case(items)
    return items


def _by_case(items: Sequence[Item]) -> dict[str, Item]:
    by_case: dict[str, Item] = {}
    for kind, doc_id, idx in items:
        if kind not in QUEUE_KINDS:
            raise ValueError(f"not a confirmation item kind: {kind!r}")
        item = (str(kind), str(doc_id), int(idx))
        cid = case_id(item)
        if cid in by_case:
            raise ValueError(f"duplicate case id: {cid}")
        by_case[cid] = item
    return by_case


def ordered_ids(items: Sequence[Item], seed) -> list[str]:
    order = sorted(_by_case(items))
    random.Random(f"{seed}:queue").shuffle(order)
    return order


def _check_row(row: dict) -> dict:
    if tuple(row) != ROW_KEYS or FORBIDDEN_KEYS & set(row):
        raise QueueError("queue row keys differ from the display contract")
    return row


def queue_row(item: Item, refs_row: dict, support_map: dict, ndltd_index, snapshot_root: Path
              ) -> tuple[str | None, dict]:
    """(candidate_id, display row); an unresolvable candidate id raises, never ``null``."""
    cid = case_id(item)
    _, doc_id, idx = item
    candidate_id = annotate.top_candidate_id(support_map)
    title, authors, year, venue = annotate.citation_fields(support_map)
    try:
        candidate = annotate.resolve_candidate(candidate_id, ndltd_index, Path(snapshot_root))
    except annotate.CandidateResolutionError as exc:
        raise annotate.CandidateResolutionError(f"case {cid}: {exc}") from exc
    row = {
        "case_id": cid,
        "doc_id": doc_id,
        "idx": int(idx),
        "raw": refs_row.get("raw", ""),
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "candidate": candidate,
    }
    return candidate_id, _check_row(row)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_procedure(procedure_record: Path, registry_path: Path, linker) -> dict:
    """The record exists, its bytes are registered as ``h2-procedure``, and the tool hash
    (and linker config, when recorded) match what will run."""
    path = Path(procedure_record)
    if not path.is_file():
        raise QueueError("no queue before procedure-record.json exists")
    data = path.read_bytes()
    try:
        registered = custody._registered_digest(Path(registry_path), PROCEDURE_ID)
    except custody.CustodyError as exc:
        raise QueueError(f"procedure record is not registered: {exc}") from exc
    if _sha256_bytes(data) != registered:
        raise QueueError("procedure-record.json does not match its registered digest")
    record = json.loads(data)
    try:
        hp.check_code(record)
    except hp.ProcedureError as exc:
        raise QueueError(str(exc)) from exc
    tool_hash = custody.sha256_file(Path(annotate.__file__))
    if record.get("tool_hash") != tool_hash:
        raise QueueError("tool hash in the procedure record does not match annotate.py")
    if record.get("annotate_sha256") not in (None, tool_hash):
        raise QueueError("annotate_sha256 in the procedure record does not match annotate.py")
    if "linker_config" in record and record["linker_config"] != _jsonable(asdict(linker.config)):
        raise QueueError("linker config differs from the registered procedure")
    for adapter in (getattr(linker, name, None) for name in ("ncl", "openalex", "doiorg")):
        if getattr(getattr(adapter, "store", None), "mode", None) == "record":
            raise QueueError("the queue runs in replay only")
    return record


def _queue_rows(order, by_case, data_root, linker, ndltd_index, snapshot_root
                ) -> Iterator[tuple[str, str | None, dict]]:
    """One item at a time; the support map is dropped before the next ``link`` call."""
    cached: tuple[str, list[dict], list[dict | None]] | None = None
    for cid in order:
        item = by_case[cid]
        _, doc_id, idx = item
        if cached is None or cached[0] != doc_id:
            rows = _read_rows(data_root, doc_id)
            cached = (doc_id, rows, _carried(rows))
        _, rows, carried = cached
        position = next((p for p, row in enumerate(rows) if row.get("idx") == idx), None)
        if position is None:
            raise ValueError(f"item not found: {cid}")
        fields, refs_row = carried[position], rows[position]
        sm = {} if fields is None else linker.link(_citation(refs_row, fields, cid)).to_dict()
        candidate_id, row = queue_row(item, refs_row, sm, ndltd_index, snapshot_root)
        del sm
        yield cid, candidate_id, row


def build(
    items: Sequence[Item],
    data_root: Path,
    linker,
    procedure_record: Path,
    out_dir: Path,
    *,
    seed,
    registry_path: Path,
    ndltd_index: NdltdIndex | None = None,
    snapshot_root: Path | None = None,
) -> int:
    """Write ``out_dir/candidates.json`` and ``out_dir/queue.jsonl``; register the queue digest.

    ``out_dir`` must be ``DATA_ROOT/h2-corpus/queue``; ``snapshot_root`` defaults to
    ``DATA_ROOT/h2-corpus/snapshots``; ``ndltd_index`` defaults to ``NdltdIndex``.
    """
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    if out_dir.resolve() != (data_root / "h2-corpus" / "queue").resolve():
        raise QueueError("the queue is written only into DATA_ROOT/h2-corpus/queue/")
    record = check_procedure(procedure_record, registry_path, linker)
    try:
        cal_mode = hp.registered_cal_mode(record)
    except ValueError as exc:
        raise QueueError(str(exc)) from exc
    by_case = _by_case(items)
    if cal_mode == "all_genuine" and any(kind == "cal" for kind, _, _ in by_case.values()):
        raise QueueError("cal_mode 'all_genuine': the queue holds test draws only")
    candidates_path, queue_path = out_dir / CANDIDATES_NAME, out_dir / QUEUE_NAME
    if candidates_path.exists() or queue_path.exists():
        raise QueueError("the queue is built once; output files already exist")
    if ndltd_index is None:
        ndltd_index = NdltdIndex()
    if snapshot_root is None:
        snapshot_root = data_root / "h2-corpus" / "snapshots"
    candidates: dict[str, str | None] = {}
    rows: list[dict] = []
    for cid, candidate_id, row in _queue_rows(ordered_ids(items, seed), by_case, data_root,
                                              linker, ndltd_index, Path(snapshot_root)):
        candidates[cid] = candidate_id
        rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    with candidates_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(candidates, ensure_ascii=False, indent=1) + "\n")
    annotate.write_queue(rows, queue_path)
    custody.register(Path(registry_path), QUEUE_ID, custody.sha256_file(queue_path))
    return len(rows)
