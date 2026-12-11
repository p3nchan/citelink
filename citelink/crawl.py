"""Polite, idempotent crawler for the NTU TDR JSPUI repository."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

import requests


LOGGER = logging.getLogger(__name__)
BASE_URL = "https://tdr.lib.ntu.edu.tw"
USER_AGENT = f"citelink/0.1 (+mailto:{os.environ.get('CITELINK_MAILTO', 'unspecified')})"
DEFAULT_DATA_ROOT = Path("./data")
REQUEST_INTERVAL_S = 2.0
REQUEST_TIMEOUT = (10.0, 60.0)
RPP = 20

_COLLECTION_RE = re.compile(r"^(?:123456789/)?(\d+)$")
_ITEM_PATH_RE = re.compile(r"^/handle/123456789/(\d+)/?$")
_TOTAL_RE = re.compile(r"總共\s*([\d,]+)\s*筆")
_RESTRICTED_MARKERS = (
    "未授權",
    "僅限ntu校內",
    "限校園內公開",
    "校園外請利用vpn",
)


class CrawlError(Exception):
    """Raised when crawling cannot safely continue."""


@dataclass(frozen=True)
class BrowseItem:
    handle: str
    title: str


class _BrowseParser(HTMLParser):
    """Extract item handles and first-language titles from a DSpace browse table."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[BrowseItem] = []
        self._in_title_cell = False
        self._in_item_link = False
        self._handle: str | None = None
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "td" and attributes.get("headers") == "t2":
            self._in_title_cell = True
            return
        if tag == "a" and self._in_title_cell:
            match = _ITEM_PATH_RE.fullmatch(attributes.get("href") or "")
            if match:
                self._in_item_link = True
                self._handle = match.group(1)
                self._parts = []
            return
        if tag == "br" and self._in_item_link:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_item_link:
            title = _first_title("".join(self._parts))
            if self._handle is not None and title:
                self.items.append(BrowseItem(self._handle, title))
            self._in_item_link = False
            self._handle = None
            self._parts = []
        elif tag == "td":
            self._in_title_cell = False

    def handle_data(self, data: str) -> None:
        if self._in_item_link:
            self._parts.append(data)


class _ItemParser(HTMLParser):
    """Collect open-PDF metadata, bitstream links, and restriction labels."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.citation_pdf_url: str | None = None
        self.bitstream_hrefs: list[str] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if (
            tag == "meta"
            and (attributes.get("name") or "").casefold() == "citation_pdf_url"
        ):
            self.citation_pdf_url = attributes.get("content")
        if tag == "a":
            href = attributes.get("href") or ""
            if "/bitstream/" in href:
                self.bitstream_hrefs.append(href)

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def _first_title(value: str) -> str:
    for part in value.splitlines():
        normalized = " ".join(part.split())
        if normalized:
            return normalized
    return ""


def parse_browse_page(page: str) -> tuple[list[BrowseItem], int | None]:
    """Parse one TDR browse page without performing network access."""

    parser = _BrowseParser()
    parser.feed(page)
    parser.close()
    total_match = _TOTAL_RE.search(page)
    total = int(total_match.group(1).replace(",", "")) if total_match else None

    # A malformed page can contain the same link twice. Preserve browse order while
    # ensuring that max-items and manifest semantics operate on unique items.
    unique: list[BrowseItem] = []
    seen: set[str] = set()
    for item in parser.items:
        if item.handle not in seen:
            seen.add(item.handle)
            unique.append(item)
    return unique, total


def _bitstream_matches_handle(url: str, handle: str) -> bool:
    path = urlsplit(url).path
    pattern = rf"/(?:jspui/)?bitstream/123456789/{re.escape(handle)}/.+\.pdf$"
    return re.search(pattern, path, flags=re.IGNORECASE) is not None


def parse_item_page(page: str, handle: str, base_url: str = BASE_URL) -> str | None:
    """Return the anonymous PDF URL, or ``None`` for a restricted item."""

    parser = _ItemParser()
    parser.feed(page)
    parser.close()
    visible_text = " ".join(parser.text).casefold()
    if any(marker in visible_text for marker in _RESTRICTED_MARKERS):
        return None

    candidates: list[str] = []
    if parser.citation_pdf_url:
        candidates.append(parser.citation_pdf_url)
    candidates.extend(parser.bitstream_hrefs)
    for candidate in candidates:
        absolute = urljoin(base_url, candidate)
        if _bitstream_matches_handle(absolute, handle):
            # TDR advertises old http://.../jspui URLs in citation metadata. Use
            # the canonical HTTPS path exposed by the item page when available.
            parts = urlsplit(absolute)
            path = re.sub(r"^/jspui(?=/bitstream/)", "", parts.path)
            return urljoin(base_url, path)
    return None


def normalize_collection(collection: str) -> str:
    match = _COLLECTION_RE.fullmatch(str(collection).strip())
    if not match:
        raise ValueError("collection must look like 123456789/5 (or just 5)")
    return f"123456789/{match.group(1)}"


def _data_root(data_root: Path | None = None) -> Path:
    if data_root is not None:
        return Path(data_root)
    return Path(os.environ.get("CITELINK_DATA", DEFAULT_DATA_ROOT))


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def _load_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    entries: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise CrawlError(f"cannot read crawl manifest {path}: {exc}") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CrawlError(
                f"invalid JSON in crawl manifest {path} line {number}: {exc}"
            ) from exc
        if not isinstance(entry, dict) or not isinstance(entry.get("handle"), str):
            raise CrawlError(f"invalid crawl manifest entry at {path} line {number}")
        entries.append(entry)
    return entries


def _append_manifest(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def _pdf_magic(path: Path) -> bytes:
    with path.open("rb") as stream:
        return stream.read(5)


def _pdf_payload_bounds(path: Path) -> tuple[int, int] | None:
    """Locate a direct PDF or TDR's multipart-wrapped PDF payload."""

    size = path.stat().st_size
    with path.open("rb") as stream:
        head = stream.read(min(size, 64 * 1024))
        if head.startswith(b"%PDF-"):
            return 0, size

        # TDR currently answers some bitstream GETs with an unadvertised MIME
        # envelope while retaining Content-Type: application/pdf. Accept only a
        # conventional multipart prefix whose first part starts with PDF magic.
        line_end = head.find(b"\n")
        if line_end < 0:
            return None
        boundary = head[:line_end].rstrip(b"\r")
        if not boundary.startswith(b"--") or len(boundary) < 4:
            return None
        header_end = head.find(b"\r\n\r\n", line_end)
        separator_length = 4
        if header_end < 0:
            header_end = head.find(b"\n\n", line_end)
            separator_length = 2
        if header_end < 0:
            return None
        start = header_end + separator_length
        if head[start : start + 5] != b"%PDF-":
            return None

        closing = b"\r\n" + boundary + b"--"
        tail_size = min(size, max(64 * 1024, len(closing) + 4))
        stream.seek(size - tail_size)
        tail = stream.read(tail_size)
        closing_at = tail.rfind(closing)
        if closing_at < 0:
            return None
        end = size - tail_size + closing_at
        return (start, end) if end > start else None


class _RateLimiter:
    def __init__(
        self,
        interval_s: float = REQUEST_INTERVAL_S,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval_s = max(float(interval_s), REQUEST_INTERVAL_S)
        self.clock = clock
        self.sleep = sleep
        self._last_request: float | None = None

    def wait(self) -> None:
        now = self.clock()
        if self._last_request is not None:
            remaining = self.interval_s - (now - self._last_request)
            if remaining > 0:
                self.sleep(remaining)
        self._last_request = self.clock()


class TdrCrawler:
    """Stateful crawler whose limiter spans browse, item, and PDF requests."""

    def __init__(
        self,
        data_root: Path | None = None,
        *,
        session: requests.Session | None = None,
        min_interval_s: float = REQUEST_INTERVAL_S,
        timeout: tuple[float, float] = REQUEST_TIMEOUT,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.data_root = _data_root(data_root)
        self.crawl_root = self.data_root / "crawl"
        self.pdf_root = self.crawl_root / "pdfs"
        self.manifest_path = self.crawl_root / "manifest.jsonl"
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self.timeout = timeout
        self.limiter = _RateLimiter(
            min_interval_s,
            clock=clock,
            sleep=sleep,
        )

    def _get(self, url: str, *, stream: bool = False):
        self.limiter.wait()
        LOGGER.info("GET %s", url)
        return self.session.get(url, timeout=self.timeout, stream=stream)

    def _browse_url(self, collection: str, year: int, offset: int) -> str:
        return (
            f"{BASE_URL}/handle/{collection}/browse"
            f"?type=dateissued&value={year}&rpp={RPP}&offset={offset}"
        )

    def _fetch_browse(
        self,
        collection: str,
        year: int,
        offset: int,
    ) -> tuple[list[BrowseItem], int | None]:
        url = self._browse_url(collection, year, offset)
        try:
            response = self._get(url)
        except requests.RequestException as exc:
            raise CrawlError(
                f"browse request failed for {collection}, {year}, offset {offset}: {exc}"
            ) from exc
        try:
            if response.status_code != 200:
                raise CrawlError(
                    f"browse request returned HTTP {response.status_code} for "
                    f"{collection}, {year}, offset {offset}"
                )
            items, total = parse_browse_page(response.text)
        finally:
            response.close()
        if total and not items:
            raise CrawlError(
                f"TDR browse page reported {total} items but none could be parsed "
                f"for {collection}, {year}, offset {offset}"
            )
        return items, total

    def _download_pdf(
        self,
        url: str,
        destination: Path,
    ) -> tuple[str | None, int | None]:
        self.pdf_root.mkdir(parents=True, exist_ok=True)
        try:
            response = self._get(url, stream=True)
        except requests.RequestException as exc:
            LOGGER.error("PDF request failed for %s: %s", url, exc)
            return None, None
        status = response.status_code
        if status != 200:
            LOGGER.error("PDF request returned HTTP %s for %s", status, url)
            response.close()
            return None, status

        descriptor, temporary_name = tempfile.mkstemp(
            dir=self.pdf_root,
            prefix=f".{destination.name}.",
            suffix=".tmp",
        )
        temporary = Path(temporary_name)
        cleaned: Path | None = None
        try:
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if block:
                            stream.write(block)
                    stream.flush()
                    os.fsync(stream.fileno())
            except requests.RequestException as exc:
                LOGGER.error("PDF response interrupted for %s: %s", url, exc)
                return None, status

            bounds = _pdf_payload_bounds(temporary)
            if bounds is None:
                LOGGER.error("response for %s is not a PDF (missing %%PDF- magic)", url)
                return None, status
            if destination.exists():
                raise CrawlError(f"refusing to overwrite existing file: {destination}")

            start, end = bounds
            if start == 0 and end == temporary.stat().st_size:
                digest = _sha256(temporary)
                os.replace(temporary, destination)
            else:
                clean_descriptor, clean_name = tempfile.mkstemp(
                    dir=self.pdf_root,
                    prefix=f".{destination.name}.",
                    suffix=".pdf.tmp",
                )
                cleaned = Path(clean_name)
                digest_builder = hashlib.sha256()
                with temporary.open("rb") as source, os.fdopen(
                    clean_descriptor, "wb"
                ) as target:
                    source.seek(start)
                    remaining = end - start
                    while remaining:
                        block = source.read(min(1024 * 1024, remaining))
                        if not block:
                            raise CrawlError(f"truncated multipart PDF response for {url}")
                        target.write(block)
                        digest_builder.update(block)
                        remaining -= len(block)
                    target.flush()
                    os.fsync(target.fileno())
                if _pdf_magic(cleaned) != b"%PDF-":
                    raise CrawlError(f"invalid extracted PDF payload for {url}")
                os.replace(cleaned, destination)
                digest = digest_builder.hexdigest()
            return digest, status
        finally:
            response.close()
            if temporary.exists():
                temporary.unlink()
            if cleaned is not None and cleaned.exists():
                cleaned.unlink()

    def _process_item(
        self,
        item: BrowseItem,
        collection: str,
        year: int,
    ) -> tuple[dict, bool]:
        item_url = f"{BASE_URL}/handle/123456789/{item.handle}"
        try:
            response = self._get(item_url)
        except requests.RequestException as exc:
            LOGGER.error("item request failed for %s: %s", item.handle, exc)
            entry = self._entry(item, collection, year, False, None, None, None)
            return entry, False

        item_status = response.status_code
        try:
            pdf_url = parse_item_page(response.text, item.handle) if item_status == 200 else None
        finally:
            response.close()

        pdf_path: str | None = None
        sha256: str | None = None
        final_status: int | None = item_status
        downloaded = False
        if pdf_url is not None:
            destination = self.pdf_root / f"{item.handle}.pdf"
            relative_path = f"crawl/pdfs/{item.handle}.pdf"
            if destination.exists():
                if _pdf_magic(destination) != b"%PDF-":
                    raise CrawlError(f"refusing to overwrite non-PDF file: {destination}")
                sha256 = _sha256(destination)
                pdf_path = relative_path
            else:
                sha256, pdf_status = self._download_pdf(pdf_url, destination)
                final_status = pdf_status
                if sha256 is not None:
                    pdf_path = relative_path
                    downloaded = True

        entry = self._entry(
            item,
            collection,
            year,
            pdf_url is not None,
            pdf_path,
            sha256,
            final_status,
        )
        return entry, downloaded

    @staticmethod
    def _entry(
        item: BrowseItem,
        collection: str,
        year: int,
        has_bitstream: bool,
        pdf_path: str | None,
        sha256: str | None,
        http_status: int | None,
    ) -> dict:
        return {
            "handle": item.handle,
            "collection": collection,
            "year": year,
            "title": item.title,
            "has_bitstream": has_bitstream,
            "pdf_path": pdf_path,
            "sha256": sha256,
            "fetched_at": _now(),
            "http_status": http_status,
        }

    def run(
        self,
        *,
        collection: str,
        years: Iterable[int] = range(2015, 2026),
        max_items: int | None = None,
    ) -> dict:
        collection = normalize_collection(collection)
        normalized_years = [int(year) for year in years]
        if not normalized_years:
            raise ValueError("at least one year is required")
        if max_items is not None and max_items < 1:
            raise ValueError("max_items must be at least 1")

        prior_entries = _load_manifest(self.manifest_path)
        known_handles = {entry["handle"] for entry in prior_entries}
        examined = processed = skipped = downloaded = unavailable = errors = 0
        stop = False

        for year in normalized_years:
            offset = 0
            while not stop:
                items, total = self._fetch_browse(collection, year, offset)
                if not items:
                    break
                for item in items:
                    if max_items is not None and examined >= max_items:
                        stop = True
                        break
                    examined += 1
                    if item.handle in known_handles:
                        skipped += 1
                        continue
                    entry, did_download = self._process_item(item, collection, year)
                    _append_manifest(self.manifest_path, entry)
                    known_handles.add(item.handle)
                    processed += 1
                    downloaded += int(did_download)
                    unavailable += int(
                        not entry["has_bitstream"] and entry["http_status"] == 200
                    )
                    errors += int(
                        entry["http_status"] != 200
                        or (entry["has_bitstream"] and entry["sha256"] is None)
                    )
                offset += len(items)
                if stop or len(items) < RPP or (total is not None and offset >= total):
                    break
            if stop:
                break

        return {
            "collection": collection,
            "years": normalized_years,
            "max": max_items,
            "examined": examined,
            "processed": processed,
            "skipped": skipped,
            "downloaded": downloaded,
            "unavailable": unavailable,
            "errors": errors,
            "manifest": str(self.manifest_path),
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(
    *,
    collection: str,
    years: Iterable[int] = range(2015, 2026),
    max_items: int | None = None,
    data_root: Path | None = None,
) -> dict:
    """Run a live crawl with production request spacing."""

    return TdrCrawler(data_root=data_root).run(
        collection=collection,
        years=years,
        max_items=max_items,
    )


def status(data_root: Path | None = None) -> dict:
    """Summarize the crawl manifest and verify recorded PDF files."""

    root = _data_root(data_root)
    manifest_path = root / "crawl" / "manifest.jsonl"
    entries = _load_manifest(manifest_path)
    collections: dict[str, int] = {}
    years: dict[str, int] = {}
    statuses: dict[str, int] = {}
    open_items = pdfs = missing_pdfs = invalid_pdfs = 0
    for entry in entries:
        collection = str(entry.get("collection"))
        year = str(entry.get("year"))
        http_status = str(entry.get("http_status"))
        collections[collection] = collections.get(collection, 0) + 1
        years[year] = years.get(year, 0) + 1
        statuses[http_status] = statuses.get(http_status, 0) + 1
        open_items += int(bool(entry.get("has_bitstream")))
        if entry.get("sha256") and entry.get("pdf_path"):
            pdfs += 1
            path = root / str(entry["pdf_path"])
            if not path.is_file():
                missing_pdfs += 1
            else:
                try:
                    magic = _pdf_magic(path)
                except OSError:
                    magic = b""
                invalid_pdfs += int(magic != b"%PDF-")
    return {
        "manifest": str(manifest_path),
        "items": len(entries),
        "open": open_items,
        "unavailable": len(entries) - open_items,
        "pdfs": pdfs,
        "missing_pdfs": missing_pdfs,
        "invalid_pdfs": invalid_pdfs,
        "collections": dict(sorted(collections.items())),
        "years": dict(sorted(years.items())),
        "http_status": dict(sorted(statuses.items())),
    }
