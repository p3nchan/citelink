"""Blind H2 evidence collection.

Issues the frozen query set for every enumerated item through the existing
adapters in ``record`` mode and writes an allowed-evidence manifest of keys,
status codes and counts only.  No linker call, no scoring, no support status.

Firewall: nothing in this module prints, logs or writes a citation string, a
parsed field, a CQL string or a record outside the snapshot store.  The
manifest, the logs, the night record and the residual list carry item ids,
``SnapshotStore.key`` values, statuses and counts only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .adapters import (
    AdapterResult,
    ConfigError,
    DoiOrgAdapter,
    NclAdapter,
    OpenAlexAdapter,
    SnapshotStore,
)
from .adapters.ncl import _normalize_cql
from .linker import ParsedCitation, family_name
from .parse import parse_citation


MIN_INTERVAL_S = 2.0
MAX_LIVE_ATTEMPTS = 4          # first attempt plus three retries, per key
MAX_LIVE_PER_NIGHT = 2         # forces the four attempts onto at least two nights
Item = tuple[str, str, int]    # (kind in {"dev","cal","test","endoi"}, doc_id, idx)

KINDS = ("dev", "cal", "test", "endoi")
HOLDOUT_KINDS = {"cal", "test", "endoi"}
_TZ = ZoneInfo("Asia/Taipei")
_DITTO = re.compile(r"^(?:─{2,3}|—)$")
_ADAPTER_STATUSES = {"hit", "no_match", "error", "rate_limited"}
_FAILED = {"error", "rate_limited"}
_RESIDUAL = {"error", "rate_limited", "retries_exhausted", "deferred"}
MANIFEST_NAME = "evidence-manifest.jsonl"
RESIDUAL_NAME = "residual-errors.jsonl"
CORPUS_DIGEST_NAME = "CORPUS.sha256"
NIGHTS_NAME = "nights.json"


class CollectError(Exception):
    """A protocol rule refuses the run."""


class SecretLeak(CollectError):
    """A value about to be written contains an API key; nothing was written."""


def _refuse_secret(text: str, secrets, what: str) -> None:
    if any(secret in text for secret in secrets):
        raise SecretLeak(f"refusing to write {what}: it contains the API key; run aborted")


def _now() -> datetime:
    return datetime.now(_TZ)


# --------------------------------------------------------------------------
# Items and fields


def _refs_path(data_root: Path, doc_id: str) -> Path:
    if Path(doc_id).name != doc_id or doc_id in {"", ".", ".."}:
        raise ValueError("invalid doc_id")
    return Path(data_root) / "extracted" / f"{doc_id}.refs.jsonl"


def _read_rows(data_root: Path, doc_id: str) -> list[dict]:
    rows: list[dict] = []
    with open(_refs_path(data_root, doc_id), "r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("refs row is not a JSON object")
                rows.append(value)
    return rows


def _carried(refs_rows: list[dict]) -> list[dict | None]:
    """parse_jsonl semantics over a whole document: fields or None per row."""

    out: list[dict | None] = []
    previous_doc: object = object()
    previous_authors: list[str] | None = None
    for row in refs_rows:
        parsed = parse_citation(row)
        doc_id = row.get("doc_id")
        fields: dict | None = parsed.to_dict() if parsed.parse_ok else None
        if fields is not None and fields["authors"] and all(
            _DITTO.fullmatch(author) for author in fields["authors"]
        ):
            if doc_id == previous_doc and previous_authors:
                fields["authors"] = list(previous_authors)
            else:
                fields = None
        out.append(fields)
        previous_doc = doc_id
        previous_authors = list(fields["authors"]) if fields is not None else None
    return out


def parsed_fields(refs_rows: list[dict], idx: int) -> dict | None:
    """Parsed fields of the row with ``idx``; a ditto-author row takes the
    previous row's authors within the same document; None when parsing fails
    or the row does not exist."""

    for position, row in enumerate(refs_rows):
        if row.get("idx") == idx:
            return _carried(refs_rows[: position + 1])[-1]
    return None


def _is_dev_eligible(row: dict, fields: dict | None) -> bool:
    return (
        row.get("class") == "zh_thesis"
        and row.get("doi") in (None, "")
        and fields is not None
    )


def load_items(splits: dict, data_root: Path, kinds: set[str]) -> list[Item]:
    unknown = set(kinds) - set(KINDS)
    if unknown:
        raise ValueError(f"unknown kinds: {sorted(unknown)}")
    items: list[Item] = []
    if "dev" in kinds:
        for entry in splits.get("dev", []):
            doc_id = str(entry["doc_id"])
            rows = _read_rows(data_root, doc_id)
            for row, fields in zip(rows, _carried(rows)):
                if _is_dev_eligible(row, fields):
                    items.append(("dev", doc_id, int(row["idx"])))
    if "cal" in kinds:
        for entry in splits.get("cal", []):
            for idx in entry["citations"]:
                items.append(("cal", str(entry["doc_id"]), int(idx)))
    if "test" in kinds:
        for entry in splits.get("test", []):
            items.append(("test", str(entry["doc_id"]), int(entry["idx"])))
    if "endoi" in kinds:
        for entry in splits.get("test", []):
            doc_id = str(entry["doc_id"])
            for row in _read_rows(data_root, doc_id):
                if row.get("class") == "en_doi" and row.get("doi"):
                    items.append(("endoi", doc_id, int(row["idx"])))
    return items


# --------------------------------------------------------------------------
# Query sets (copied from Linker.link routes)


def thesis_queries(fields: dict) -> list[tuple[str, str, dict]]:
    cit = ParsedCitation.from_dict(fields)
    a0 = cit.authors[0] if cit.authors else None
    queries: list[tuple[str, str, dict]] = []
    if cit.title:
        queries.append(("ncl", "search", {"title": cit.title, "author": a0, "year": cit.year}))
    if a0 is not None:
        queries.append(("ncl", "search", {"author": a0, "year": cit.year}))
    return queries


def endoi_queries(row: dict, fields: dict | None) -> list[tuple[str, str, dict]]:
    doi = row["doi"]
    queries: list[tuple[str, str, dict]] = [
        ("doiorg", "resolve", {"doi": doi}),
        ("openalex", "by_doi", {"doi": doi}),
    ]
    if fields is not None:
        cit = ParsedCitation.from_dict(fields)
        if cit.title:
            queries.append(("openalex", "search", {"title": cit.title, "per_page": 10}))
        if cit.authors and cit.year is not None:
            queries.append(
                (
                    "openalex",
                    "search",
                    {"author": family_name(cit.authors[0]), "year": cit.year, "per_page": 10},
                )
            )
    return queries


def issue(adapter, op: str, kwargs: dict) -> AdapterResult:
    if isinstance(adapter, NclAdapter) and op == "search":
        return adapter.search(**kwargs)
    if isinstance(adapter, DoiOrgAdapter) and op == "resolve":
        return adapter.resolve(kwargs["doi"])
    if isinstance(adapter, OpenAlexAdapter) and op == "by_doi":
        return adapter.by_doi(kwargs["doi"])
    if isinstance(adapter, OpenAlexAdapter) and op == "search":
        return adapter.search(**kwargs)
    raise ValueError(f"unsupported adapter operation: {type(adapter).__name__}.{op}")


# --------------------------------------------------------------------------
# Manifest rows


def _row(item: Item, channel, op, key, status, http_status, n_records,
         from_snapshot, night, fetched_at) -> dict:
    kind, doc_id, idx = item
    return {
        "kind": kind,
        "doc_id": doc_id,
        "idx": idx,
        "channel": channel,
        "op": op,
        "key": key,
        "status": status,
        "http_status": http_status,
        "n_records": n_records,
        "from_snapshot": from_snapshot,
        "night": night,
        "attempt": None,
        "fetched_at": fetched_at,
    }


def _ncl_rung_key(store: SnapshotStore, cql: str) -> str:
    return store.key("ncl", "search", {"cql": _normalize_cql(cql)})


def rung_rows(item: Item, result: AdapterResult, store: SnapshotStore, night: int) -> list[dict]:
    now = _now().isoformat(timespec="seconds")
    if result.source == "ncl":
        trail = list(result.meta.get("trail") or [])
        rows = []
        for position, step in enumerate(trail):
            key = _ncl_rung_key(store, step["cql"])
            snapshot = store.get("ncl", "search", {"cql": _normalize_cql(step["cql"])})
            if snapshot is not None:
                http_status = snapshot.get("http_status")
                fetched_at = snapshot.get("fetched_at") or now
            else:
                last = position == len(trail) - 1
                http_status = result.http_status if last else None
                fetched_at = (result.meta.get("fetched_at") if last else None) or now
            rows.append(
                _row(item, "ncl", "search", key, step["status"], http_status,
                     int(step["n_records"]), bool(step["from_snapshot"]), night, fetched_at)
            )
        return rows
    key = store.key(result.source, result.op, result.query)
    fetched_at = result.meta.get("fetched_at") or now
    return [
        _row(item, result.source, result.op, key, result.status, result.http_status,
             len(result.records), result.from_snapshot, night, fetched_at)
    ]


def _is_live(row: dict) -> bool:
    return not row["from_snapshot"] and row["status"] in _ADAPTER_STATUSES


def attempts_so_far(manifest_rows, key) -> int:
    return sum(
        1 for row in manifest_rows
        if row.get("key") == key and _is_live(row) and row["status"] in _FAILED
    )


def _read_manifest(manifest_path: Path) -> list[dict]:
    path = Path(manifest_path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def residual_errors(manifest_path: Path) -> list[dict]:
    rows = _read_manifest(manifest_path)
    latest: dict[str, dict] = {}
    items: dict[str, set[tuple]] = {}
    for row in rows:
        key = row.get("key")
        if key is None:
            continue
        latest[key] = row
        items.setdefault(key, set()).add((row["kind"], row["doc_id"], row["idx"]))
    out = []
    for key in sorted(latest):
        row = latest[key]
        if row["status"] not in _RESIDUAL:
            continue
        if row["status"] == "error" and (row["from_snapshot"] or row.get("http_status") == 404):
            continue  # a recorded 404 is final, not a retryable failure
        out.append(
            {
                "key": key,
                "channel": row["channel"],
                "op": row["op"],
                "status": row["status"],
                "attempts": attempts_so_far(rows, key),
                "items": [list(item) for item in sorted(items[key])],
            }
        )
    return out


# --------------------------------------------------------------------------
# Nights


def _nights_path(log_path: Path) -> Path:
    return Path(log_path).parent / NIGHTS_NAME


def _load_nights(log_path: Path) -> dict[str, list[str]]:
    path = _nights_path(log_path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def check_night(log_path: Path, night: int, today: date) -> None:
    if isinstance(night, bool) or not isinstance(night, int) or night < 1:
        raise CollectError("night must be a positive integer")
    nights = _load_nights(log_path)
    later = [int(n) for n in nights if int(n) > night]
    if later:
        raise CollectError(f"night {max(later)} is already recorded; refusing night {night}")
    if night > 1:
        previous = nights.get(str(night - 1))
        if not previous:
            raise CollectError(f"night {night - 1} is not recorded; refusing night {night}")
        if today.isoformat() in previous:
            raise CollectError(
                f"night {night} refused: same Asia/Taipei date as night {night - 1}"
            )


def _record_night(log_path: Path, night: int, day: date) -> None:
    nights = _load_nights(log_path)
    dates = nights.setdefault(str(night), [])
    if day.isoformat() not in dates:
        dates.append(day.isoformat())
    path = _nights_path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nights, sort_keys=True, indent=2) + "\n", encoding="ascii")


# --------------------------------------------------------------------------
# Collection


_BLOCKED = "h2_blocked"


class _GuardStore(SnapshotStore):
    """Record-mode store that answers a blocked key with a synthetic error.

    The adapters read the store before any request; a blocked key therefore
    never goes live, and an NCL ladder stops at it (error is not no_match).
    Real snapshots always win, so a recorded key is never blocked.
    """

    def __init__(self, root: Path, policy, secrets: tuple[str, ...] = ()) -> None:
        super().__init__(root, "record")
        self._policy = policy
        self._secrets = secrets

    def put(self, source: str, op: str, query: dict, payload: dict) -> None:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        _refuse_secret(text, self._secrets, f"a {source}/{op} snapshot")
        super().put(source, op, query, payload)

    def get(self, source: str, op: str, query: dict) -> dict | None:
        snapshot = super().get(source, op, query)
        if snapshot is not None:
            return snapshot
        if self._policy(self.key(source, op, query), source) is not None:
            return {"status": "error", "error": _BLOCKED, "records": [], "http_status": None}
        return None


def _blocked_keys(result: AdapterResult, store: SnapshotStore) -> set[str]:
    if result.source == "ncl":
        return {
            _ncl_rung_key(store, step["cql"])
            for step in result.meta.get("trail") or []
            if step.get("error") == _BLOCKED
        }
    if result.error == _BLOCKED:
        return {store.key(result.source, result.op, result.query)}
    return set()


def _check_root(items: list[Item], store: SnapshotStore) -> None:
    kinds = {item[0] for item in items}
    h2_root = Path(store.root).resolve().parts[-2:] == ("h2-corpus", "snapshots")
    if kinds & HOLDOUT_KINDS and not h2_root:
        raise CollectError("cal/test/endoi items require a corpus root ending in h2-corpus/snapshots")
    if "dev" in kinds and h2_root:
        raise CollectError("dev items belong in the standard store, not h2-corpus")


def _log(log_path: Path, message: str, secrets: tuple[str, ...] = ()) -> None:
    _refuse_secret(message, secrets, "a log line")
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="ascii") as stream:
        stream.write(f"{_now().isoformat(timespec='seconds')} {message}\n")


def collect(
    items,
    adapters: dict,
    store: SnapshotStore,
    manifest_path: Path,
    night: int,
    log_path: Path,
    *,
    data_root: Path,
    today: date | None = None,
) -> dict:
    items = [(str(k), str(d), int(i)) for k, d, i in items]
    manifest_path = Path(manifest_path)
    log_path = Path(log_path)
    if store.mode != "record":
        raise CollectError("collection requires a record-mode store")
    for adapter in adapters.values():
        if Path(adapter.store.root) != Path(store.root) or adapter.store.mode != "record":
            raise CollectError("adapters must share the collection store in record mode")
    _check_root(items, store)
    if (manifest_path.parent / CORPUS_DIGEST_NAME).exists():
        raise CollectError("the corpus is frozen; no refills")
    day = today or _now().date()
    check_night(log_path, night, day)
    _record_night(log_path, night, day)

    history = _read_manifest(manifest_path)
    attempts: Counter = Counter()
    tonight: Counter = Counter()
    for row in history:
        if _is_live(row) and row["status"] in _FAILED:
            attempts[row["key"]] += 1
        if _is_live(row) and row["night"] == night:
            tonight[row["key"]] += 1
    tried_this_run: set[str] = set()
    quota_hit: set[str] = set()   # sources that returned rate_limited this run

    def policy(key: str, source: str) -> str | None:
        if attempts[key] >= MAX_LIVE_ATTEMPTS:
            return "retries_exhausted"
        if source in quota_hit:
            return "deferred"
        if key in tried_this_run or tonight[key] >= MAX_LIVE_PER_NIGHT:
            return "deferred"
        return None

    secrets = tuple(
        key for adapter in adapters.values() for key in getattr(adapter, "_api_keys", ()) if key
    )
    guard = _GuardStore(store.root, policy, secrets)
    original_stores = {channel: adapter.store for channel, adapter in adapters.items()}
    for channel, adapter in adapters.items():
        adapter.store = guard
        if isinstance(adapter, _KeyedOpenAlexAdapter):
            adapter.on_switch = lambda number, total, channel=channel: _log(
                log_path, f"{channel} key {number} of {total} in use", secrets)
    counts: Counter = Counter()
    requests: Counter = Counter()
    by_kind: Counter = Counter(item[0] for item in items)
    cache: dict[str, list[dict]] = {}

    _log(log_path, f"start night={night} items={len(items)} " + " ".join(
        f"{kind}={by_kind[kind]}" for kind in KINDS if by_kind[kind]), secrets)

    try:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "a", encoding="utf-8") as manifest:

            def emit(rows: list[dict]) -> None:
                for row in rows:
                    counts[f"{row['kind']}/{row['channel']}/{row['status']}"] += 1
                    if _is_live(row):
                        requests["live"] += 1
                    elif row["from_snapshot"]:
                        requests["from_snapshot"] += 1
                    else:
                        requests["not_issued"] += 1
                    line = json.dumps(row, sort_keys=True) + "\n"
                    _refuse_secret(line, secrets, "a manifest row")
                    manifest.write(line)
                manifest.flush()

            for item in items:
                kind, doc_id, idx = item
                if doc_id not in cache:
                    cache[doc_id] = _read_rows(data_root, doc_id)
                rows = cache[doc_id]
                row = next((r for r in rows if r.get("idx") == idx), None)
                now = _now().isoformat(timespec="seconds")
                if row is None:
                    emit([_row(item, None, None, None, "missing_row", None, 0, False, night, now)])
                    continue
                fields = parsed_fields(rows, idx)
                if kind == "endoi":
                    queries = endoi_queries(row, fields)
                elif fields is None:
                    emit([_row(item, None, None, None, "parse_failed", None, 0, False, night, now)])
                    continue
                else:
                    queries = thesis_queries(fields)

                for channel, op, kwargs in queries:
                    try:
                        result = issue(adapters[channel], op, kwargs)
                    except (TypeError, ValueError):
                        emit([_row(item, channel, op, None, "invalid_query", None, 0, False, night, now)])
                        continue
                    if result.error == "config":
                        emit([_row(item, channel, op, None, "invalid_query", None, 0, False, night, now)])
                        continue
                    out = rung_rows(item, result, store, night)
                    blocked_keys = _blocked_keys(result, store)
                    for r in out:
                        if r["key"] in blocked_keys:
                            r["status"] = policy(r["key"], r["channel"])
                            r["from_snapshot"] = False
                            r["http_status"] = None
                    for r in out:
                        if _is_live(r):
                            r["attempt"] = attempts[r["key"]] + 1
                            tried_this_run.add(r["key"])
                            tonight[r["key"]] += 1
                            if r["status"] in _FAILED:
                                attempts[r["key"]] += 1
                            if (r["channel"] == "openalex" and r["status"] == "rate_limited"
                                    and "openalex" not in quota_hit):
                                quota_hit.add("openalex")
                                _log(log_path, f"quota guard: openalex rate_limited night={night}; "
                                     "later openalex keys deferred", secrets)
                    emit(out)
    finally:
        for channel, adapter in adapters.items():
            adapter.store = original_stores[channel]
            if isinstance(adapter, _KeyedOpenAlexAdapter):
                adapter.on_switch = None

    residual = residual_errors(manifest_path)
    residual_path = manifest_path.parent / RESIDUAL_NAME
    residual_text = "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in residual)
    _refuse_secret(residual_text, secrets, "the residual list")
    residual_path.write_text(residual_text, encoding="ascii")
    summary = {
        "night": night,
        "items": len(items),
        "items_by_kind": dict(sorted(by_kind.items())),
        "requests": {
            "live": requests["live"],
            "from_snapshot": requests["from_snapshot"],
            "not_issued": requests["not_issued"],
        },
        "counts": dict(sorted(counts.items())),
        "residual_keys": len(residual),
    }
    _log(log_path, "end " + json.dumps(summary, sort_keys=True), secrets)
    return summary


# --------------------------------------------------------------------------
# Freeze


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_only(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def freeze_corpus(corpus_root: Path, ndltd_sqlite: Path, out_path: Path) -> str:
    """``corpus_root`` is the snapshot root (``h2-corpus/snapshots``); relpaths
    are taken from its parent."""

    snapshots = Path(corpus_root)
    base = snapshots.parent
    out_path = Path(out_path)
    if out_path.exists():
        raise CollectError("corpus already frozen")
    manifest = base / MANIFEST_NAME
    residual = residual_errors(manifest)
    (base / RESIDUAL_NAME).write_text(
        "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in residual),
        encoding="ascii",
    )
    files = [p for p in snapshots.rglob("*") if p.is_file()]
    for name in (MANIFEST_NAME, RESIDUAL_NAME):
        if (base / name).is_file():
            files.append(base / name)
    logs = base / "logs"
    if logs.is_dir():
        files.extend(p for p in logs.rglob("*") if p.is_file())
    lines = sorted(f"{p.relative_to(base).as_posix()} {_sha256(p)}" for p in files)
    lines.append(f"ndltd.sqlite {_sha256(Path(ndltd_sqlite))}")
    listing = "".join(line + "\n" for line in lines)
    out_path.write_text(listing, encoding="utf-8")
    for path in files:
        _read_only(path)
    for directory in [snapshots, *(p for p in snapshots.rglob("*") if p.is_dir())]:
        _read_only(directory)
    _read_only(out_path)
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# CLI


class _KeyedOpenAlexAdapter(OpenAlexAdapter):
    """OpenAlex with API keys sent only as a request header (never recorded).

    A rate_limited answer is never recorded or counted by the base adapter, so
    switching to the next key and re-issuing the same request costs no attempt.
    Only the last key's rate_limited answer reaches the collector.
    """

    def __init__(self, *args, api_keys: tuple[str, ...], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._api_keys = tuple(api_keys)
        self.key_number = 1   # 1-based index of the key in use
        self.on_switch = None  # optional callable(key_number, total), set by the collector

    def _request(self, op, query, method, url, headers, params):
        while True:
            key = self._api_keys[self.key_number - 1]
            keyed = {**headers, "Authorization": f"Bearer {key}"}
            result = super()._request(op, query, method, url, keyed, params)
            if result.status != "rate_limited" or self.key_number == len(self._api_keys):
                return result
            self.key_number += 1
            if self.on_switch is not None:
                self.on_switch(self.key_number, len(self._api_keys))


def openalex_adapter(store: SnapshotStore, **kwargs) -> OpenAlexAdapter:
    raw = os.environ.get("OPENALEX_API_KEY") or ""
    api_keys = tuple(key.strip() for key in raw.split(",") if key.strip())
    if not api_keys:
        return OpenAlexAdapter(store, **kwargs)
    return _KeyedOpenAlexAdapter(store, api_keys=api_keys, **kwargs)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m citelink.h2_collect")
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--which", default="")
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--night", type=int)
    parser.add_argument(
        "--out-dir", type=Path,
        help="manifest/logs directory; default = parent of an h2-corpus/snapshots root; required for dev",
    )
    parser.add_argument("--freeze", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    corpus_root = args.corpus_root
    is_h2 = corpus_root.resolve().parts[-2:] == ("h2-corpus", "snapshots")
    if args.freeze:
        if not is_h2:
            print("error: --freeze needs an h2-corpus/snapshots root", file=sys.stderr)
            return 2
        digest = freeze_corpus(
            corpus_root,
            args.data_root / "ndltd-index" / "ndltd.sqlite",
            corpus_root.parent / CORPUS_DIGEST_NAME,
        )
        print(json.dumps({"corpus_digest": digest}))
        return 0

    kinds = {part.strip() for part in args.which.split(",") if part.strip()}
    if not kinds or args.splits is None or args.night is None:
        print("error: --which, --splits and --night are required", file=sys.stderr)
        return 2
    if kinds - set(KINDS):
        print("error: unknown --which value", file=sys.stderr)
        return 2
    if kinds & HOLDOUT_KINDS and not is_h2:
        print("error: cal/test/endoi require --corpus-root .../h2-corpus/snapshots", file=sys.stderr)
        return 2
    if "dev" in kinds and (is_h2 or kinds != {"dev"}):
        print("error: dev runs alone against the standard store", file=sys.stderr)
        return 2
    out_dir = args.out_dir or (corpus_root.parent if is_h2 else None)
    if out_dir is None:
        print("error: --out-dir is required for a dev run", file=sys.stderr)
        return 2
    if not os.environ.get("CITELINK_MAILTO"):
        print("error: CITELINK_MAILTO must be set", file=sys.stderr)
        return 2

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    items = load_items(splits, args.data_root, kinds)
    store = SnapshotStore(corpus_root, "record")
    try:
        adapters = {
            "ncl": NclAdapter(store, min_interval_s=MIN_INTERVAL_S),
            "doiorg": DoiOrgAdapter(store, min_interval_s=MIN_INTERVAL_S),
            "openalex": openalex_adapter(store, min_interval_s=MIN_INTERVAL_S),
        }
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        summary = collect(
            items,
            adapters,
            store,
            out_dir / MANIFEST_NAME,
            args.night,
            out_dir / "logs" / f"night-{args.night}.log",
            data_root=args.data_root,
        )
    except CollectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
