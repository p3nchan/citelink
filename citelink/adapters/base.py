"""Common result, rate-limit, HTTP, and snapshot machinery for adapters."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

import requests

from citelink import __version__


LOGGER = logging.getLogger(__name__)
Status = Literal["hit", "no_match", "error", "rate_limited"]
SnapshotMode = Literal["live", "record", "replay"]
_SNAPSHOT_MODES = {"live", "record", "replay"}
_USER_AGENT_VERSION = ".".join(__version__.split(".")[:2])


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def _canonical_json(value: dict) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _without_mailto(url: str) -> str:
    """Remove the private contact parameter from a response's final URL."""

    parts = urlsplit(url)
    query = urlencode(
        [(name, value) for name, value in parse_qsl(parts.query, keep_blank_values=True)
         if name.casefold() != "mailto"]
    )
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))


@dataclass(frozen=True)
class Record:
    source: str
    record_id: str
    title: str | None
    authors: tuple[str, ...]
    year: int | None
    venue: str | None
    doi: str | None
    type: str | None
    url: str | None
    metadata_available: bool
    raw: dict

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "record_id": self.record_id,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "venue": self.venue,
            "doi": self.doi,
            "type": self.type,
            "url": self.url,
            "metadata_available": self.metadata_available,
            "raw": self.raw,
        }


@dataclass(frozen=True)
class AdapterResult:
    status: Status
    source: str
    op: str
    query: dict
    records: tuple[Record, ...]
    http_status: int | None
    error: str | None
    retry_after_s: float | None
    from_snapshot: bool
    elapsed_ms: int
    meta: dict

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "source": self.source,
            "op": self.op,
            "query": self.query,
            "records": [record.to_dict() for record in self.records],
            "http_status": self.http_status,
            "error": self.error,
            "retry_after_s": self.retry_after_s,
            "from_snapshot": self.from_snapshot,
            "elapsed_ms": self.elapsed_ms,
            "meta": self.meta,
        }


class ConfigError(Exception):
    """Raised when an adapter cannot be safely configured."""


class RateLimiter:
    """A monotonic, per-instance minimum-interval limiter."""

    def __init__(self, min_interval_s: float) -> None:
        interval = float(min_interval_s)
        if interval < 0:
            raise ValueError("min_interval_s must be non-negative")
        self.min_interval_s = interval
        self._last_call: float | None = None

    def wait(self) -> None:
        now = time.monotonic()
        if self._last_call is not None:
            remaining = self.min_interval_s - (now - self._last_call)
            if remaining > 0:
                time.sleep(remaining)
        self._last_call = time.monotonic()


class SnapshotStore:
    """Read and atomically record adapter responses under content keys."""

    def __init__(self, root: Path, mode: SnapshotMode) -> None:
        if mode not in _SNAPSHOT_MODES:
            raise ValueError(f"unsupported snapshot mode: {mode}")
        self.root = Path(root)
        self.mode = cast(SnapshotMode, mode)

    def key(self, source: str, op: str, query: dict) -> str:
        material = f"{source}|{op}|{_canonical_json(query)}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]

    def _path(self, source: str, op: str, query: dict) -> Path:
        return self.root / source / f"{self.key(source, op, query)}.json"

    def get(self, source: str, op: str, query: dict) -> dict | None:
        path = self._path(source, op, query)
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            LOGGER.error("cannot read adapter snapshot %s: %s", path, exc)
            return None
        if not isinstance(value, dict):
            LOGGER.error("adapter snapshot is not a JSON object: %s", path)
            return None
        return value

    def put(self, source: str, op: str, query: dict, payload: dict) -> None:
        if self.mode != "record":
            return
        path = self._path(source, op, query)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return

        descriptor, temporary_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(
                    payload,
                    stream,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                stream.write("\n")
            if path.exists():
                temporary.unlink()
                return
            os.replace(temporary, path)
        except BaseException:
            if temporary.exists():
                temporary.unlink()
            raise


class BaseAdapter:
    """Shared snapshot-first request and retry policy."""

    source = "base"

    def __init__(
        self,
        store: SnapshotStore,
        mailto: str | None = None,
        min_interval_s: float = 1.0,
        timeout: tuple[float, float] = (10.0, 30.0),
        session: requests.Session | None = None,
    ) -> None:
        self.store = store
        configured_mailto = mailto or os.environ.get("CITELINK_MAILTO")
        if store.mode != "replay" and not configured_mailto:
            raise ConfigError("CITELINK_MAILTO is required outside replay mode")
        self.mailto = configured_mailto
        self.rate_limiter = RateLimiter(min_interval_s)
        self.timeout = timeout
        self.session = session if session is not None else requests.Session()

    def _config_result(self, op: str, query: dict) -> AdapterResult:
        return AdapterResult(
            status="error",
            source=self.source,
            op=op,
            query=query,
            records=(),
            http_status=None,
            error="config",
            retry_after_s=None,
            from_snapshot=False,
            elapsed_ms=0,
            meta={},
        )

    def _parse_success(
        self,
        op: str,
        query: dict,
        body: object,
        json_ok: bool,
        response: requests.Response,
    ) -> tuple[Status, tuple[Record, ...], str | None, dict]:
        raise NotImplementedError

    @staticmethod
    def _kept_headers(response: requests.Response) -> dict[str, str]:
        kept: dict[str, str] = {}
        for name, value in response.headers.items():
            lowered = name.lower()
            if lowered.startswith("x-ratelimit-") or lowered == "retry-after":
                kept[lowered] = str(value)
        return dict(sorted(kept.items()))

    @staticmethod
    def _retry_after(response: requests.Response) -> float:
        raw = response.headers.get("Retry-After", "5")
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return 5.0

    def _from_snapshot(self, payload: dict, op: str, query: dict) -> AdapterResult:
        try:
            status = cast(Status, payload["status"])
            if status not in {"hit", "no_match", "error", "rate_limited"}:
                raise ValueError("invalid status")
            records = tuple(
                Record(
                    source=str(item["source"]),
                    record_id=str(item["record_id"]),
                    title=item.get("title"),
                    authors=tuple(item.get("authors") or ()),
                    year=item.get("year"),
                    venue=item.get("venue"),
                    doi=item.get("doi"),
                    type=item.get("type"),
                    url=item.get("url"),
                    metadata_available=bool(item.get("metadata_available", True)),
                    raw=item.get("raw") if isinstance(item.get("raw"), dict) else {},
                )
                for item in payload.get("records", [])
            )
            meta = dict(payload.get("meta") or {})
            if payload.get("fetched_at") is not None:
                meta.setdefault("fetched_at", payload["fetched_at"])
            if payload.get("headers"):
                meta.setdefault("headers", payload["headers"])
            return AdapterResult(
                status=status,
                source=self.source,
                op=op,
                query=query,
                records=records if status == "hit" else (),
                http_status=payload.get("http_status"),
                error=payload.get("error"),
                retry_after_s=payload.get("retry_after_s"),
                from_snapshot=True,
                elapsed_ms=0,
                meta=meta,
            )
        except (KeyError, TypeError, ValueError) as exc:
            LOGGER.error("invalid %s/%s snapshot: %s", self.source, op, exc)
            return self._snapshot_miss(op, query)

    def _snapshot_miss(self, op: str, query: dict) -> AdapterResult:
        return AdapterResult(
            status="error",
            source=self.source,
            op=op,
            query=query,
            records=(),
            http_status=None,
            error="snapshot_miss",
            retry_after_s=None,
            from_snapshot=False,
            elapsed_ms=0,
            meta={},
        )

    def _request(
        self,
        op: str,
        query: dict,
        method: str,
        url: str,
        headers: dict,
        params: dict | None,
    ) -> AdapterResult:
        started = time.monotonic()
        if self.store.mode in {"record", "replay"}:
            snapshot = self.store.get(self.source, op, query)
            if snapshot is not None:
                return self._from_snapshot(snapshot, op, query)
            if self.store.mode == "replay":
                return self._snapshot_miss(op, query)

        request_headers = dict(headers)
        request_headers["User-Agent"] = (
            f"citelink/{_USER_AGENT_VERSION} (mailto:{self.mailto})"
        )
        transient_retries = 0
        rate_retried = False
        retries = 0

        while True:
            self.rate_limiter.wait()
            try:
                response = self.session.request(
                    method,
                    url,
                    headers=request_headers,
                    params=params,
                    timeout=self.timeout,
                    allow_redirects=True,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                error = "timeout" if isinstance(exc, requests.Timeout) else "connection"
                if transient_retries < 2:
                    delay = 2.0 if transient_retries == 0 else 4.0
                    transient_retries += 1
                    retries += 1
                    time.sleep(delay)
                    continue
                return AdapterResult(
                    status="error",
                    source=self.source,
                    op=op,
                    query=query,
                    records=(),
                    http_status=None,
                    error=error,
                    retry_after_s=None,
                    from_snapshot=False,
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    meta={"fetched_at": _now(), "retries": retries},
                )
            except requests.RequestException:
                return AdapterResult(
                    status="error",
                    source=self.source,
                    op=op,
                    query=query,
                    records=(),
                    http_status=None,
                    error="connection",
                    retry_after_s=None,
                    from_snapshot=False,
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    meta={"fetched_at": _now(), "retries": retries},
                )

            status_code = int(response.status_code)
            kept_headers = self._kept_headers(response)
            final_url = _without_mailto(response.url) if isinstance(response.url, str) else url
            meta = {
                "fetched_at": _now(),
                "final_url": final_url,
                "headers": kept_headers,
                "retries": retries,
            }

            if status_code == 429:
                retry_after = self._retry_after(response)
                if retry_after <= 60 and not rate_retried:
                    rate_retried = True
                    retries += 1
                    time.sleep(retry_after)
                    continue
                return AdapterResult(
                    status="rate_limited",
                    source=self.source,
                    op=op,
                    query=query,
                    records=(),
                    http_status=429,
                    error=None,
                    retry_after_s=retry_after,
                    from_snapshot=False,
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    meta=meta,
                )

            if 500 <= status_code <= 599:
                if transient_retries < 2:
                    delay = 2.0 if transient_retries == 0 else 4.0
                    transient_retries += 1
                    retries += 1
                    time.sleep(delay)
                    continue
                return AdapterResult(
                    status="error",
                    source=self.source,
                    op=op,
                    query=query,
                    records=(),
                    http_status=status_code,
                    error=f"http_{status_code}",
                    retry_after_s=None,
                    from_snapshot=False,
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    meta=meta,
                )

            if status_code == 404:
                result = AdapterResult(
                    status="error" if op == "search" else "no_match",
                    source=self.source,
                    op=op,
                    query=query,
                    records=(),
                    http_status=404,
                    error="http_404" if op == "search" else None,
                    retry_after_s=None,
                    from_snapshot=False,
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    meta=meta,
                )
                self._record(result, None, kept_headers)
                return result

            if status_code != 200:
                return AdapterResult(
                    status="error",
                    source=self.source,
                    op=op,
                    query=query,
                    records=(),
                    http_status=status_code,
                    error=f"http_{status_code}",
                    retry_after_s=None,
                    from_snapshot=False,
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    meta=meta,
                )

            try:
                body: object = response.json()
                json_ok = True
            except (ValueError, requests.JSONDecodeError):
                body = None
                json_ok = False

            try:
                mapped_status, records, error, extra_meta = self._parse_success(
                    op,
                    query,
                    body,
                    json_ok,
                    response,
                )
                meta.update(extra_meta)
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                LOGGER.error("bad %s JSON for %s: %s", self.source, op, exc)
                mapped_status, records, error = "error", (), "bad_json"

            result = AdapterResult(
                status=mapped_status,
                source=self.source,
                op=op,
                query=query,
                records=records if mapped_status == "hit" else (),
                http_status=200,
                error=error,
                retry_after_s=None,
                from_snapshot=False,
                elapsed_ms=int((time.monotonic() - started) * 1000),
                meta=meta,
            )
            self._record(result, body, kept_headers)
            return result

    def _record(
        self,
        result: AdapterResult,
        body: object,
        headers: dict[str, str],
    ) -> None:
        cacheable = result.status in {"hit", "no_match"} or (
            result.status == "error" and result.http_status == 404
        )
        if self.store.mode != "record" or not cacheable:
            return
        payload = {
            "source": result.source,
            "op": result.op,
            "query": result.query,
            "fetched_at": result.meta.get("fetched_at"),
            "http_status": result.http_status,
            "status": result.status,
            "headers": headers,
            "body": body,
            "records": [record.to_dict() for record in result.records],
            "error": result.error,
            "retry_after_s": result.retry_after_s,
            "meta": result.meta,
        }
        try:
            self.store.put(result.source, result.op, result.query, payload)
        except OSError as exc:
            LOGGER.error("cannot write adapter snapshot: %s", exc)
