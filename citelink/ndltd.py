"""Local SQLite index for Taiwan NDLTD open-data records."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

from . import __version__
from .normalize import (
    NORMALIZATION_VERSION,
    academic_year_to_ad,
    bigrams,
    norm_key,
    sim,
    to_ad_year,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_DATA_ROOT = Path("./data")
CSV_HEADER = [
    "論文名稱(中文)",
    "論文名稱(外文)",
    "學校名稱",
    "系所名稱",
    "畢業學年度",
    "學位類別",
    "作者",
    "指導教授",
    "博碩士論文網址",
]
LEGACY_CSV_HEADER = ["論文名稱", *CSV_HEADER[1:]]
_HANDLE_RE = re.compile(r"/11296/([A-Za-z0-9]{6})(?:[/?#]|$)")
_AUTHOR_SEPARATOR_RE = re.compile(r"\s*(?:、|,|;|&|\band\b)\s*", re.IGNORECASE)


@dataclass(frozen=True)
class NdltdRecord:
    record_id: str
    title_zh: str | None
    title_en: str | None
    school: str | None
    dept: str | None
    year: int | None
    degree: str | None
    author: str | None
    advisor: str | None
    url: str | None

    def ad_years(self) -> tuple[int, int] | None:
        return academic_year_to_ad(self.year) if self.year is not None else None


@dataclass(frozen=True)
class Candidate:
    record: NdltdRecord
    score: float
    title_score: float | None
    author_score: float | None
    year_score: float | None
    school_score: float | None
    title_field: str | None
    decision: str


@dataclass(frozen=True)
class LookupResult:
    status: str
    query: dict
    query_keys: dict
    thresholds: dict
    candidates: list[Candidate]
    n_candidates_scanned: int
    elapsed_ms: int
    error: str | None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "query": self.query,
            "query_keys": self.query_keys,
            "thresholds": self.thresholds,
            "candidates": [_candidate_dict(candidate) for candidate in self.candidates],
            "n_candidates_scanned": self.n_candidates_scanned,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
        }


class IndexUnavailable(Exception):
    """Raised when a usable local NDLTD index is not available."""


def _data_root() -> Path:
    return Path(os.environ.get("CITELINK_DATA", DEFAULT_DATA_ROOT))


def _default_csv_dir() -> Path:
    return _data_root() / "ndltd-csv"


def _default_db_path() -> Path:
    return _data_root() / "ndltd-index" / "ndltd.sqlite"


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = Path(f"{path}.tmp")
    if temporary.exists():
        raise FileExistsError(f"refusing to overwrite existing temporary file: {temporary}")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def fetch_csvs(
    years: range = range(105, 114),
    csv_dir: Path | None = None,
    pause_s: float = 2.0,
) -> dict:
    """Fetch NDLTD CSVs, reusing files verified by the prior manifest."""

    import requests

    destination = Path(csv_dir) if csv_dir is not None else _default_csv_dir()
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    old_entries: dict[int, dict] = {}
    if manifest_path.exists():
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            old_entries = {
                int(item["year"]): item
                for item in old_manifest.get("files", [])
                if isinstance(item, dict) and "year" in item
            }
        except (OSError, ValueError, TypeError):
            LOGGER.warning("ignoring unreadable CSV manifest: %s", manifest_path)

    entries: list[dict] = []
    last_request: float | None = None
    spacing = max(float(pause_s), 2.0)
    mailto = os.environ.get("CITELINK_MAILTO", "unspecified")
    headers = {"User-Agent": f"citelink/0.1 (+mailto:{mailto})"}

    for year in years:
        year = int(year)
        filename = f"{year}ndltd.csv"
        target = destination / filename
        old = old_entries.get(year)
        if (
            old
            and old.get("path") == filename
            and old.get("sha256")
            and target.is_file()
            and _sha256(target) == old["sha256"]
        ):
            entries.append(
                {
                    "year": year,
                    "path": filename,
                    "http_status": old.get("http_status", 200),
                    "bytes": target.stat().st_size,
                    "sha256": old["sha256"],
                }
            )
            continue

        if last_request is not None:
            remaining = spacing - (time.monotonic() - last_request)
            if remaining > 0:
                time.sleep(remaining)
        url = f"https://ndltd.ncl.edu.tw/opendata/{filename}"
        download = Path(f"{target}.tmp")
        if download.exists():
            raise FileExistsError(f"refusing to overwrite existing temporary file: {download}")
        response = None
        try:
            request_started = time.monotonic()
            last_request = request_started
            response = requests.get(url, headers=headers, stream=True, timeout=120)
            status = int(response.status_code)
            if status != 200:
                entries.append(
                    {"year": year, "path": None, "http_status": status, "bytes": 0, "sha256": None}
                )
                continue
            digest = hashlib.sha256()
            size = 0
            with download.open("xb") as stream:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    if block:
                        stream.write(block)
                        digest.update(block)
                        size += len(block)
            os.replace(download, target)
            entries.append(
                {
                    "year": year,
                    "path": filename,
                    "http_status": status,
                    "bytes": size,
                    "sha256": digest.hexdigest(),
                }
            )
        except requests.RequestException as exc:
            LOGGER.error("failed to fetch %s: %s", url, exc)
            entries.append(
                {"year": year, "path": None, "http_status": None, "bytes": 0, "sha256": None}
            )
        finally:
            if response is not None:
                response.close()
            if download.exists():
                download.unlink()

    merged_entries = dict(old_entries)
    merged_entries.update({int(item["year"]): item for item in entries})
    manifest = {
        "fetched_at": _now(),
        "files": [merged_entries[year] for year in sorted(merged_entries)],
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _load_build_inputs(csv_dir: Path) -> tuple[list[tuple[int, Path]], dict, list[int]]:
    manifest_path = csv_dir / "manifest.json"
    manifest: dict | None = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    inputs: list[tuple[int, Path]] = []
    if manifest is not None:
        for item in manifest.get("files", []):
            if not isinstance(item, dict) or "year" not in item:
                continue
            year = int(item["year"])
            relative = item.get("path")
            if relative:
                path = csv_dir / Path(relative).name
                if path.is_file():
                    inputs.append((year, path))
    else:
        for path in csv_dir.glob("[0-9][0-9][0-9]ndltd.csv"):
            inputs.append((int(path.name[:3]), path))
        inputs.sort(key=lambda pair: (pair[0], pair[1].name))
        manifest = {
            "files": [
                {
                    "year": year,
                    "path": path.name,
                    "http_status": None,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
                for year, path in inputs
            ]
        }

    inputs.sort(key=lambda pair: (pair[0], pair[1].name))
    present = {year for year, _ in inputs}
    missing = sorted(set(range(105, 114)) - present)
    return inputs, manifest, missing


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE records(
          rid INTEGER PRIMARY KEY,
          record_id TEXT NOT NULL UNIQUE,
          title_zh TEXT, title_en TEXT, school TEXT, dept TEXT,
          year INTEGER,
          degree TEXT, author TEXT, advisor TEXT, url TEXT,
          src_file TEXT NOT NULL, src_row INTEGER NOT NULL,
          title_zh_key TEXT, title_en_key TEXT, author_key TEXT, school_key TEXT, dept_key TEXT
        );
        CREATE INDEX ix_records_author_key ON records(author_key);
        CREATE INDEX ix_records_title_zh_key ON records(title_zh_key);
        CREATE INDEX ix_records_title_en_key ON records(title_en_key);
        CREATE VIRTUAL TABLE titles_fts USING fts5(
          key, rid UNINDEXED, which UNINDEXED, tokenize='trigram'
        );
        CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);
        """
    )


def _nullable(value: str) -> str | None:
    return value if value != "" else None


def _key(value: str) -> str | None:
    if not value:
        return None
    return norm_key(value) or None


def build_index(csv_dir: Path | None = None, db_path: Path | None = None) -> dict:
    """Build the complete local index using an atomic SQLite replacement."""

    if sqlite3.sqlite_version_info < (3, 34, 0):
        raise RuntimeError(
            f"SQLite >= 3.34.0 is required for FTS5 trigram; found {sqlite3.sqlite_version}"
        )

    source_dir = Path(csv_dir) if csv_dir is not None else _default_csv_dir()
    destination = Path(db_path) if db_path is not None else _default_db_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    inputs, manifest, years_missing = _load_build_inputs(source_dir)
    temporary = Path(f"{destination}.tmp")
    report_path = destination.parent / "build-report.json"
    rejects_path = destination.parent / "rejects.jsonl"
    report_temporary = Path(f"{report_path}.tmp")
    rejects_temporary = Path(f"{rejects_path}.tmp")
    temporary_artifacts = (
        temporary,
        Path(f"{temporary}-journal"),
        Path(f"{temporary}-wal"),
        Path(f"{temporary}-shm"),
        report_temporary,
        rejects_temporary,
    )
    for path in (temporary, report_temporary, rejects_temporary):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing temporary file: {path}")
    preexisting_temporary_artifacts = {
        path for path in temporary_artifacts if path.exists()
    }

    started = time.perf_counter()
    file_reports: list[dict] = []
    rejects: list[dict] = []
    seen: set[str] = set()
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(temporary)
        _create_schema(connection)
        for source_year, path in inputs:
            counters = {
                "year": source_year,
                "rows_read": 0,
                "rows_inserted": 0,
                "rows_rejected": 0,
                "empty_title_zh": 0,
                "empty_author": 0,
                "multi_advisor": 0,
            }
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                try:
                    header = next(reader)
                except StopIteration as exc:
                    raise ValueError(f"empty CSV file: {path}") from exc
                if header not in (CSV_HEADER, LEGACY_CSV_HEADER):
                    raise ValueError(f"unexpected CSV header in {path.name}: {header!r}")
                for row_number, cells in enumerate(reader, start=1):
                    counters["rows_read"] += 1
                    if len(cells) != 9:
                        counters["rows_rejected"] += 1
                        rejects.append(
                            {"file": path.name, "row": row_number, "reason": "ncols!=9", "cells": cells}
                        )
                        continue
                    match = _HANDLE_RE.search(cells[8])
                    if match is None:
                        counters["rows_rejected"] += 1
                        rejects.append(
                            {"file": path.name, "row": row_number, "reason": "bad_url", "cells": cells}
                        )
                        continue
                    record_id = f"ndltd:{match.group(1)}"
                    if record_id in seen:
                        counters["rows_rejected"] += 1
                        rejects.append(
                            {
                                "file": path.name,
                                "row": row_number,
                                "reason": "dup_record_id",
                                "cells": cells,
                            }
                        )
                        continue

                    title_zh, title_en, school, dept = cells[:4]
                    year_text, degree, author, advisor, url = cells[4:]
                    year = int(year_text) if year_text.isdigit() else None
                    values = (
                        record_id,
                        _nullable(title_zh),
                        _nullable(title_en),
                        _nullable(school),
                        _nullable(dept),
                        year,
                        _nullable(degree),
                        _nullable(author),
                        _nullable(advisor),
                        _nullable(url),
                        path.name,
                        row_number,
                        _key(title_zh),
                        _key(title_en),
                        _key(author),
                        _key(school),
                        _key(dept),
                    )
                    cursor = connection.execute(
                        """
                        INSERT INTO records(
                          record_id, title_zh, title_en, school, dept, year,
                          degree, author, advisor, url, src_file, src_row,
                          title_zh_key, title_en_key, author_key, school_key, dept_key
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        values,
                    )
                    rid = int(cursor.lastrowid)
                    if values[12] is not None:
                        connection.execute(
                            "INSERT INTO titles_fts(key, rid, which) VALUES (?, ?, 'zh')",
                            (values[12], rid),
                        )
                    if values[13] is not None:
                        connection.execute(
                            "INSERT INTO titles_fts(key, rid, which) VALUES (?, ?, 'en')",
                            (values[13], rid),
                        )
                    seen.add(record_id)
                    counters["rows_inserted"] += 1
                    counters["empty_title_zh"] += int(title_zh == "")
                    counters["empty_author"] += int(author == "")
                    counters["multi_advisor"] += int("\n" in advisor or "\r" in advisor)
            file_reports.append(counters)

        years_present = sorted({item["year"] for item in file_reports})
        built_at = _now()
        meta = {
            "built_at": built_at,
            "citelink_version": __version__,
            "normalization_version": NORMALIZATION_VERSION,
            "sqlite_version": sqlite3.sqlite_version,
            "csv_manifest": json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            "n_records": str(len(seen)),
            "years_present": json.dumps(years_present, separators=(",", ":")),
            "years_missing": json.dumps(years_missing, separators=(",", ":")),
        }
        connection.executemany("INSERT INTO meta(k, v) VALUES (?, ?)", sorted(meta.items()))
        connection.commit()
        connection.close()
        connection = None

        totals = {
            key: sum(int(item[key]) for item in file_reports)
            for key in (
                "rows_read",
                "rows_inserted",
                "rows_rejected",
                "empty_title_zh",
                "empty_author",
                "multi_advisor",
            )
        }
        report = {
            "files": file_reports,
            "totals": totals,
            "years_missing": years_missing,
            "build_seconds": round(time.perf_counter() - started, 3),
        }

        report_temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        rejects_temporary.write_text(
            "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in rejects),
            encoding="utf-8",
        )
        os.replace(temporary, destination)
        os.replace(report_temporary, report_path)
        os.replace(rejects_temporary, rejects_path)
        return report
    except BaseException:
        if connection is not None:
            try:
                connection.close()
            except sqlite3.Error:
                pass
        for created in temporary_artifacts:
            if created not in preexisting_temporary_artifacts and created.exists():
                created.unlink()
        raise


def _validate_record_row(row: sqlite3.Row) -> None:
    """Reject SQLite values which do not conform to the index schema.

    SQLite's dynamic typing permits a damaged database to return BLOBs or
    numbers from columns declared as TEXT.  Do not silently score or expose
    those values as if they were valid normalized index data.
    """

    required_text_columns = ("record_id", "src_file")
    for column in required_text_columns:
        if not isinstance(row[column], str):
            raise TypeError(f"malformed NDLTD data: {column} must be text")

    nullable_text_columns = (
        "title_zh",
        "title_en",
        "school",
        "dept",
        "degree",
        "author",
        "advisor",
        "url",
        "title_zh_key",
        "title_en_key",
        "author_key",
        "school_key",
        "dept_key",
    )
    for column in nullable_text_columns:
        value = row[column]
        if value is not None and not isinstance(value, str):
            raise TypeError(f"malformed NDLTD data: {column} must be text or null")
    for column in ("rid", "src_row"):
        if isinstance(row[column], bool) or not isinstance(row[column], int):
            raise TypeError(f"malformed NDLTD data: {column} must be an integer")
    if row["year"] is not None and (
        isinstance(row["year"], bool) or not isinstance(row["year"], int)
    ):
        raise TypeError("malformed NDLTD data: year must be an integer or null")


def _record_from_row(row: sqlite3.Row) -> NdltdRecord:
    _validate_record_row(row)
    return NdltdRecord(
        record_id=row["record_id"],
        title_zh=row["title_zh"],
        title_en=row["title_en"],
        school=row["school"],
        dept=row["dept"],
        year=row["year"],
        degree=row["degree"],
        author=row["author"],
        advisor=row["advisor"],
        url=row["url"],
    )


def _record_dict(record: NdltdRecord) -> dict:
    return {
        "record_id": record.record_id,
        "title_zh": record.title_zh,
        "title_en": record.title_en,
        "school": record.school,
        "dept": record.dept,
        "year": record.year,
        "degree": record.degree,
        "author": record.author,
        "advisor": record.advisor,
        "url": record.url,
    }


def _candidate_dict(candidate: Candidate) -> dict:
    return {
        "record_id": candidate.record.record_id,
        "score": candidate.score,
        "title_score": candidate.title_score,
        "author_score": candidate.author_score,
        "year_score": candidate.year_score,
        "school_score": candidate.school_score,
        "title_field": candidate.title_field,
        "decision": candidate.decision,
        "record": _record_dict(candidate.record),
    }


def _author_parts(author: str) -> list[str]:
    split = [part for part in _AUTHOR_SEPARATOR_RE.split(author) if part]
    if len(split) <= 1:
        return [author]
    return split[:3]


def _key_sim(a_key: str, b_key: str) -> float:
    """Dice similarity for keys that have already been normalized."""

    if not a_key or not b_key:
        return 0.0
    if a_key == b_key:
        return 1.0
    a_bigrams, b_bigrams = bigrams(a_key), bigrams(b_key)
    dice = 2 * len(a_bigrams & b_bigrams) / (len(a_bigrams) + len(b_bigrams))
    shorter, longer = (
        (a_key, b_key) if len(a_key) <= len(b_key) else (b_key, a_key)
    )
    if len(shorter) >= 10 and shorter in longer:
        dice = max(dice, 0.95)
    return round(dice, 4)


def _check_query_types(
    title: str | None,
    author: str | None,
    year: int | str | None,
    school: str | None,
    dept: str | None,
) -> None:
    for name, value in (("title", title), ("author", author), ("school", school), ("dept", dept)):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name} must be str or None")
    if year is not None and (isinstance(year, bool) or not isinstance(year, (int, str))):
        raise TypeError("year must be int, str, or None")


class NdltdIndex:
    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path) if db_path is not None else _default_db_path()
        self._open_error: str | None = None
        if not self.db_path.is_file():
            raise IndexUnavailable(f"NDLTD index not found: {self.db_path}")
        try:
            with closing(self._connect()) as connection:
                found = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
                ).fetchone()
                normalization_row = (
                    connection.execute(
                        "SELECT v FROM meta WHERE k = 'normalization_version'"
                    ).fetchone()
                    if found is not None
                    else None
                )
            if found is None:
                raise IndexUnavailable(f"NDLTD index has no meta table: {self.db_path}")
            normalization_version = normalization_row[0] if normalization_row is not None else None
            if normalization_version != NORMALIZATION_VERSION:
                raise IndexUnavailable(
                    "NDLTD index normalization version is stale or missing "
                    f"(found {normalization_version!r}, expected {NORMALIZATION_VERSION!r}); rebuild it"
                )
        except IndexUnavailable:
            raise
        except (sqlite3.Error, OSError) as exc:
            self._open_error = str(exc)

    def _connect(self) -> sqlite3.Connection:
        if self._open_error is not None:
            raise IndexUnavailable(f"NDLTD index is unreadable: {self._open_error}")
        uri = f"file:{quote(self.db_path.resolve().as_posix(), safe='/')}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def get(self, record_id: str) -> NdltdRecord | None:
        if not isinstance(record_id, str):
            raise TypeError("record_id must be str")
        try:
            with closing(self._connect()) as connection:
                row = connection.execute(
                    "SELECT * FROM records WHERE record_id = ?", (record_id,)
                ).fetchone()
            return _record_from_row(row) if row is not None else None
        except (sqlite3.Error, OSError, IndexUnavailable) as exc:
            LOGGER.error("NDLTD get failed: %s", exc)
            return None

    def _candidate_ids(
        self,
        connection: sqlite3.Connection,
        title_key: str | None,
        author: str | None,
    ) -> set[int]:
        candidate_ids: set[int] = set()
        if title_key is not None:
            if len(title_key) >= 3:
                trigrams = list(dict.fromkeys(title_key[index : index + 3] for index in range(len(title_key) - 2)))
                query = " OR ".join(f'"{token}"' for token in trigrams[:64])
                for row in connection.execute(
                    """
                    SELECT rid, which, bm25(titles_fts)
                    FROM titles_fts
                    WHERE titles_fts MATCH ?
                    ORDER BY bm25(titles_fts)
                    LIMIT 200
                    """,
                    (query,),
                ):
                    candidate_ids.add(int(row["rid"]))
            for row in connection.execute(
                "SELECT rid FROM records WHERE title_zh_key = ? OR title_en_key = ?",
                (title_key, title_key),
            ):
                candidate_ids.add(int(row["rid"]))

        if author is not None:
            full_key = norm_key(author)
            keys = [full_key]
            keys.extend(norm_key(part) for part in _author_parts(author))
            for author_key in dict.fromkeys(key for key in keys if key):
                for row in connection.execute(
                    "SELECT rid FROM records WHERE author_key = ? ORDER BY rid LIMIT 500",
                    (author_key,),
                ):
                    candidate_ids.add(int(row["rid"]))
        return candidate_ids

    def _search_with_count(
        self,
        *,
        title: str | None,
        author: str | None,
        year: int | str | None,
        school: str | None,
        dept: str | None,
        limit: int,
    ) -> tuple[list[Candidate], int]:
        if title is None and author is None:
            return [], 0
        title_key = norm_key(title) if title is not None else None
        with closing(self._connect()) as connection:
            candidate_ids = self._candidate_ids(connection, title_key, author)
            rows: list[sqlite3.Row] = []
            ordered_ids = sorted(candidate_ids)
            for offset in range(0, len(ordered_ids), 900):
                chunk = ordered_ids[offset : offset + 900]
                placeholders = ",".join("?" for _ in chunk)
                rows.extend(
                    connection.execute(
                        f"SELECT * FROM records WHERE rid IN ({placeholders}) ORDER BY rid",
                        chunk,
                    ).fetchall()
                )

        author_keys = (
            {norm_key(author), *(norm_key(part) for part in _author_parts(author))}
            if author is not None
            else set()
        )
        ad_year = to_ad_year(year) if year is not None else None
        candidates: list[Candidate] = []
        for row in rows:
            record = _record_from_row(row)
            title_score: float | None = None
            title_field: str | None = None
            if title is not None:
                scored_titles: list[tuple[float, str]] = []
                if row["title_zh_key"] is not None:
                    scored_titles.append(
                        (_key_sim(title_key or "", row["title_zh_key"]), "zh")
                    )
                if row["title_en_key"] is not None:
                    scored_titles.append(
                        (_key_sim(title_key or "", row["title_en_key"]), "en")
                    )
                if scored_titles:
                    title_score, title_field = max(
                        scored_titles, key=lambda item: (item[0], item[1] == "zh")
                    )
                else:
                    title_score = 0.0
            author_score = None
            if author is not None:
                author_score = 1.0 if row["author_key"] in author_keys else 0.0
            year_score = None
            if year is not None:
                span = record.ad_years()
                if ad_year is not None and span is not None and ad_year in span:
                    year_score = 1.0
                elif ad_year is not None and span is not None and min(abs(ad_year - bound) for bound in span) <= 1:
                    year_score = 0.5
                else:
                    year_score = 0.0
            school_score = sim(school, record.school or "") if school is not None else None

            weighted = 0.0
            weight = 0.0
            for component, component_weight in (
                (title_score, 0.7),
                (author_score, 0.2),
                (year_score, 0.1),
            ):
                if component is not None:
                    weighted += component * component_weight
                    weight += component_weight
            score = round(weighted / weight, 4) if weight else 0.0
            candidates.append(
                Candidate(
                    record=record,
                    score=score,
                    title_score=title_score,
                    author_score=author_score,
                    year_score=year_score,
                    school_score=school_score,
                    title_field=title_field,
                    decision="below",
                )
            )
        candidates.sort(key=lambda candidate: (-candidate.score, candidate.record.record_id))
        return candidates[:limit], len(candidate_ids)

    def search(
        self,
        *,
        title: str | None = None,
        author: str | None = None,
        year: int | None = None,
        school: str | None = None,
        dept: str | None = None,
        limit: int = 50,
    ) -> list[Candidate]:
        _check_query_types(title, author, year, school, dept)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        try:
            candidates, _ = self._search_with_count(
                title=title,
                author=author,
                year=year,
                school=school,
                dept=dept,
                limit=limit,
            )
            return candidates
        except Exception as exc:
            LOGGER.error("NDLTD search failed: %s", exc)
            return []

    def lookup(
        self,
        *,
        title=None,
        author=None,
        year=None,
        school=None,
        dept=None,
        top_k: int = 5,
        title_hit: float = 0.90,
        title_with_author: float = 0.80,
    ) -> LookupResult:
        _check_query_types(title, author, year, school, dept)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        query = {"title": title, "author": author, "year": year, "school": school, "dept": dept}
        query_keys = {
            "title": norm_key(title) if title is not None else None,
            "author": norm_key(author) if author is not None else None,
            "school": norm_key(school) if school is not None else None,
            "dept": norm_key(dept) if dept is not None else None,
        }
        thresholds = {
            "title_hit": title_hit,
            "title_with_author": title_with_author,
            "top_k": top_k,
        }
        started = time.perf_counter()
        try:
            candidates, scanned = self._search_with_count(
                title=title,
                author=author,
                year=year,
                school=school,
                dept=dept,
                limit=max(top_k, 1_000_000),
            )
            unique_author_year = sum(
                1
                for candidate in candidates
                if candidate.author_score == 1.0 and candidate.year_score == 1.0
            )
            decided: list[Candidate] = []
            for candidate in candidates:
                hit = False
                if title is not None:
                    hit = bool(
                        candidate.title_score is not None
                        and (
                            candidate.title_score >= title_hit
                            or (
                                candidate.title_score >= title_with_author
                                and candidate.author_score == 1.0
                            )
                        )
                    )
                else:
                    hit = bool(
                        candidate.author_score == 1.0
                        and candidate.year_score == 1.0
                        and unique_author_year == 1
                    )
                decided.append(replace(candidate, decision="hit" if hit else "below"))
            status = "hit" if any(candidate.decision == "hit" for candidate in decided) else "no_match"
            decided = decided[:top_k]
            return LookupResult(
                status=status,
                query=query,
                query_keys=query_keys,
                thresholds=thresholds,
                candidates=decided,
                n_candidates_scanned=scanned,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                error=None,
            )
        except Exception as exc:
            LOGGER.error("NDLTD lookup failed: %s", exc)
            return LookupResult(
                status="error",
                query=query,
                query_keys=query_keys,
                thresholds=thresholds,
                candidates=[],
                n_candidates_scanned=0,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                error=str(exc),
            )

    def stats(self) -> dict:
        with closing(self._connect()) as connection:
            values = dict(connection.execute("SELECT k, v FROM meta"))
        return {
            "n_records": int(values["n_records"]),
            "years_present": json.loads(values["years_present"]),
            "built_at": values["built_at"],
        }
