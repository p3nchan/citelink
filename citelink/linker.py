"""Deterministic per-element citation linker."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from . import __version__
from .adapters import (
    AdapterResult,
    DoiOrgAdapter,
    NclAdapter,
    OpenAlexAdapter,
    Record,
    normalize_doi,
)
from .institutions import canon_school, split_venue
from .ndltd import Candidate, NdltdIndex, NdltdRecord
from .normalize import norm_key, sim
from .parse import parse_citation


LOGGER = logging.getLogger(__name__)
_AUTHOR_SEPARATOR = re.compile(r"\s*(?:、|,|;|&|\band\b)\s*", re.IGNORECASE)
_CJK = re.compile(
    r"[\u2e80-\u2fff\u3040-\u30ff\u3100-\u312f\u31a0-\u31bf"
    r"\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)
_GOOD_CHANNEL_STATUSES = {"hit", "no_match"}
_ELEMENT_ORDER = ("title", "author", "year", "venue", "doi")
_DITTO_AUTHOR = re.compile(r"^(?:─{2,3}|—)$")
_VENUE_SEPARATOR = re.compile(r"[:：,，]")


ROUTING: dict[str, dict[str, list[str]]] = {
    "zh_thesis": {"required": ["ndltd", "ncl"], "declared_unbuilt": []},
    "zh_journal": {"required": ["openalex"], "declared_unbuilt": ["periopath"]},
    "zh_other": {
        "required": ["ndltd", "ncl", "openalex"],
        "declared_unbuilt": ["nbinet"],
    },
    "en_doi": {"required": ["doiorg", "openalex"], "declared_unbuilt": []},
    "en_other": {"required": ["openalex"], "declared_unbuilt": []},
    "unknown": {"required": ["openalex"], "declared_unbuilt": []},
}


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return value if value.strip() else None


def _split_authors(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(
            part
            for part in _AUTHOR_SEPARATOR.split(value)
            if part and not _DITTO_AUTHOR.fullmatch(part.strip())
        )
    if isinstance(value, (list, tuple)):
        return tuple(
            item
            for item in value
            if isinstance(item, str)
            and item.strip()
            and not _DITTO_AUTHOR.fullmatch(item.strip())
        )
    return ()


@dataclass(frozen=True)
class ParsedCitation:
    cid: str
    raw: str
    authors: tuple[str, ...]
    title: str | None
    year: int | None
    venue: str | None
    doi: str | None
    source_type: str
    lang: str

    @classmethod
    def from_dict(cls, d: dict) -> "ParsedCitation":
        if not isinstance(d, dict):
            raise TypeError("citation must be a dict")
        authors = _split_authors(d.get("authors"))
        raw_year = d.get("year")
        year: int | None = None
        if raw_year is not None and not isinstance(raw_year, bool):
            try:
                year = int(raw_year)
            except (TypeError, ValueError):
                year = None

        title = _optional_text(d.get("title"))
        lang = d.get("lang") if d.get("lang") in {"zh", "en"} else None
        if lang is None:
            language_material = " ".join((title or "", *authors))
            lang = "zh" if _CJK.search(language_material) else "en"
        source_type = d.get("source_type")
        if not isinstance(source_type, str) or not source_type:
            source_type = "unknown"
        return cls(
            cid=str(d.get("cid") or ""),
            raw=str(d.get("raw") or ""),
            authors=authors,
            title=title,
            year=year,
            venue=_optional_text(d.get("venue")),
            doi=_optional_text(d.get("doi")),
            source_type=source_type,
            lang=lang,
        )


@dataclass(frozen=True)
class LinkerConfig:
    title_support: float = 0.85
    author_support: float = 0.5
    year_support: float = 0.5
    venue_support: float = 0.85
    # Expanded-search witness-tool parameter. This is intentionally distinct
    # from the calibrated G2b/H2 accusatory threshold.
    witness_title: float = 0.80
    witness_author: float = 0.5
    witness_year: float = 0.5
    top_k: int = 20
    ndltd_author_limit: int = 200
    openalex_per_page: int = 10
    max_authors_queried: int = 3


@dataclass(frozen=True)
class PoolRecord:
    """Uniform immutable view of an NDLTD or external-adapter record."""

    record_id: str
    source: str
    titles: tuple[str, ...] = ()
    authors: tuple[str, ...] = ()
    years: tuple[int, ...] = ()
    venue: str | None = None
    doi: str | None = None


@dataclass(frozen=True)
class SupportHit:
    record_id: str
    source: str
    score: float
    record_title: str | None


@dataclass(frozen=True)
class ElementSupport:
    element: str
    value: object
    status: str
    records: tuple[SupportHit, ...]


@dataclass(frozen=True)
class FullTuple:
    status: str
    record_ids: tuple[str, ...]
    min_element_score: float | None
    doi_title_conflict: bool


@dataclass(frozen=True)
class TrailStep:
    step: int
    channel: str
    op: str
    query: dict
    status: str
    n_records: int
    from_snapshot: bool
    elapsed_ms: int


@dataclass(frozen=True)
class SupportMap:
    cid: str
    source_type: str
    channels: dict
    elements: dict[str, ElementSupport]
    full_tuple: FullTuple
    pool_size: int
    trail: tuple[TrailStep, ...]
    config: dict
    meta: dict

    def to_dict(self) -> dict:
        return {
            "cid": self.cid,
            "source_type": self.source_type,
            "channels": dict(self.channels),
            "elements": {
                name: {
                    "value": support.value,
                    "status": support.status,
                    "records": [asdict(hit) for hit in support.records],
                }
                for name, support in self.elements.items()
            },
            "full_tuple": {
                "status": self.full_tuple.status,
                "record_ids": list(self.full_tuple.record_ids),
                "min_element_score": self.full_tuple.min_element_score,
                "doi_title_conflict": self.full_tuple.doi_title_conflict,
            },
            "pool_size": self.pool_size,
            "trail": [asdict(step) for step in self.trail],
            "config": dict(self.config),
            "meta": dict(self.meta),
        }


def family_name(author: str) -> str:
    """Return the family-name portion used for selective OpenAlex queries."""

    if not isinstance(author, str):
        raise TypeError("author must be a string")
    value = author.strip()
    if "," in value:
        return value.split(",", 1)[0].strip()
    parts = value.split()
    return parts[-1] if parts else ""


def _latin_name_parts(author: str) -> tuple[str, str | None]:
    value = author.strip()
    if "," in value:
        family, given = value.split(",", 1)
    else:
        parts = value.split()
        family = parts[-1] if parts else ""
        given = " ".join(parts[:-1])
    family = family.strip().casefold()
    initial = next((char.casefold() for char in given if char.isalpha()), None)
    return family, initial


def score_title(cit_title: str, rec: PoolRecord) -> float:
    if not isinstance(cit_title, str):
        raise TypeError("cit_title must be a string")
    return max((sim(cit_title, title) for title in rec.titles), default=0.0)


def _support_record_title(
    record: PoolRecord,
    element: str,
    citation_title: str | None,
) -> str | None:
    if not record.titles:
        return None
    if element == "title" and citation_title is not None:
        return max(record.titles, key=lambda title: sim(citation_title, title))
    if record.source == "ncl" and len(record.titles) > 1:
        return record.titles[-1]
    return record.titles[0]


def score_author(cit_authors: tuple[str, ...], rec: PoolRecord) -> float:
    if not cit_authors:
        return 0.0
    per_author: list[float] = []
    for cited in cit_authors:
        if _CJK.search(cited):
            cited_key = norm_key(cited)
            best = max(
                (1.0 if cited_key == norm_key(recorded) else 0.0 for recorded in rec.authors),
                default=0.0,
            )
        else:
            cited_family, cited_initial = _latin_name_parts(cited)
            best = 0.0
            for recorded in rec.authors:
                recorded_family, recorded_initial = _latin_name_parts(recorded)
                if not cited_family or cited_family != recorded_family:
                    continue
                if cited_initial is not None and recorded_initial is not None:
                    candidate = 1.0 if cited_initial == recorded_initial else 0.0
                else:
                    candidate = 0.8
                best = max(best, candidate)
        per_author.append(best)
    return round(fmean(per_author), 4)


def score_year(cit_year: int, rec: PoolRecord) -> float:
    if isinstance(cit_year, bool) or not isinstance(cit_year, int):
        raise TypeError("cit_year must be an int")
    if cit_year in rec.years:
        return 1.0
    if rec.years and min(abs(cit_year - year) for year in rec.years) == 1:
        return 0.5
    return 0.0


def score_venue(cit_venue: str, rec: PoolRecord) -> float:
    if not isinstance(cit_venue, str):
        raise TypeError("cit_venue must be a string")
    if not rec.venue:
        return 0.0
    citation_parts = split_venue(cit_venue)
    record_parts = split_venue(rec.venue)
    if citation_parts is None or record_parts is None:
        return sim(cit_venue, rec.venue)
    citation_school, citation_dept = citation_parts
    record_school, record_dept = record_parts
    return round(
        0.7 * (citation_school == record_school) + 0.3 * sim(citation_dept, record_dept),
        4,
    )


def score_doi(cit_doi: str, rec: PoolRecord) -> float:
    normalized = normalize_doi(cit_doi)
    if normalized is None or rec.doi is None:
        return 0.0
    recorded = normalize_doi(rec.doi)
    return 1.0 if recorded is not None and normalized.casefold() == recorded.casefold() else 0.0


_NON_TAIWAN_MARKERS = re.compile(
    r"中國|大陸|北京|上海|南京|廣州|武漢|西安|重慶|成都|天津|杭州|江西|福建|浙江|湖南|湖北|四川|雲南|貴州|山東|河南|河北|遼寧|吉林|黑龍江"
    r"|香港|澳門|馬來西亞|新加坡|日本|韓國"
    r"|University of|College of|Institut",
    re.UNICODE,
)


def is_known_non_taiwan(venue: str | None) -> bool:
    """Return True only for venues with positive non-Taiwan evidence."""

    if not isinstance(venue, str) or not venue.strip():
        return False
    return _NON_TAIWAN_MARKERS.search(venue) is not None


def _from_ndltd(record: NdltdRecord) -> PoolRecord:
    titles = tuple(title for title in (record.title_zh, record.title_en) if title)
    years = record.ad_years() or ()
    venue = f"{record.school or ''}{record.dept or ''}" or None
    return PoolRecord(
        record_id=record.record_id,
        source="ndltd",
        titles=titles,
        authors=(record.author,) if record.author else (),
        years=years,
        venue=venue,
        doi=None,
    )


def _from_adapter(record: Record) -> PoolRecord:
    titles = (record.title,) if record.title else ()
    if record.source == "ncl":
        raw_titles = record.raw.get("titles") if isinstance(record.raw, dict) else None
        components = (
            tuple(
                title.strip()
                for title in raw_titles
                if isinstance(title, str) and title.strip()
            )
            if isinstance(raw_titles, (list, tuple))
            else ()
        )
        if components:
            main_title = components[0]
            if len(components) > 1:
                joined_title = f"{main_title} {components[1]}"
                primary_title = (
                    joined_title
                    if record.title is None or norm_key(record.title) == norm_key(main_title)
                    else record.title
                )
                titles = tuple(dict.fromkeys((primary_title, main_title)))
            else:
                titles = tuple(dict.fromkeys((record.title or main_title, main_title)))
    return PoolRecord(
        record_id=record.record_id,
        source=record.source,
        titles=titles,
        authors=tuple(record.authors),
        years=(record.year,) if record.year is not None else (),
        venue=record.venue,
        doi=record.doi.casefold() if record.doi else None,
    )


def _as_pool_record(record: object) -> PoolRecord:
    if isinstance(record, PoolRecord):
        return record
    if isinstance(record, NdltdRecord):
        return _from_ndltd(record)
    if isinstance(record, Record):
        return _from_adapter(record)
    raise TypeError(f"unsupported pool record: {type(record).__name__}")


def _aggregate_channel(statuses: Iterable[str]) -> str:
    values = tuple(statuses)
    if "error" in values:
        return "error"
    if "rate_limited" in values:
        return "rate_limited"
    if "hit" in values:
        return "hit"
    return "no_match"


def _adapter_record_is_witness(
    citation: ParsedCitation,
    record: Record,
    config: LinkerConfig,
) -> bool:
    """Check whether one adapter record already supports the citation core."""

    uniform = _from_adapter(record)
    checks = []
    if citation.title is not None:
        checks.append(score_title(citation.title, uniform) >= config.witness_title)
    if citation.authors:
        checks.append(score_author(citation.authors, uniform) >= config.witness_author)
    if citation.year is not None:
        checks.append(score_year(citation.year, uniform) >= config.witness_year)
    if citation.doi is not None:
        checks.append(score_doi(citation.doi, uniform) == 1.0)
    return bool(checks) and all(checks)


class Linker:
    def __init__(
        self,
        ndltd: NdltdIndex | None,
        openalex: OpenAlexAdapter | None,
        doiorg: DoiOrgAdapter | None,
        config: LinkerConfig = LinkerConfig(),
        *,
        ncl: NclAdapter | None = None,
    ) -> None:
        self.ndltd = ndltd
        self.openalex = openalex
        self.doiorg = doiorg
        self.ncl = ncl
        self.config = config

    def _snapshot_mode(self, pool_supplied: bool = False) -> str:
        if pool_supplied:
            return "pool"
        for adapter in (self.doiorg, self.openalex, self.ncl):
            store = getattr(adapter, "store", None)
            mode = getattr(store, "mode", None)
            if isinstance(mode, str):
                return mode
        return "local"

    def link(
        self,
        cit: ParsedCitation,
        pool: list[Record] | list[PoolRecord] | None = None,
    ) -> SupportMap:
        if not isinstance(cit, ParsedCitation):
            raise TypeError("cit must be a ParsedCitation")
        route_type = cit.source_type if cit.source_type in ROUTING else "unknown"
        route = ROUTING[route_type]
        required = list(route["required"])
        configured = {
            "ndltd": self.ndltd,
            "ncl": self.ncl,
            "openalex": self.openalex,
            "doiorg": self.doiorg,
        }
        records: dict[str, PoolRecord] = {}
        trail: list[TrailStep] = []

        if pool is not None:
            channels: dict[str, str] = {"pool": "hit"}
            for item in pool:
                uniform = _as_pool_record(item)
                records.setdefault(uniform.record_id, uniform)
            trail.append(
                TrailStep(
                    step=1,
                    channel="pool",
                    op="score",
                    query={},
                    status="hit",
                    n_records=len(records),
                    from_snapshot=False,
                    elapsed_ms=0,
                )
            )
        else:
            channels = {
                channel: ("no_match" if configured.get(channel) is not None else "not_configured")
                for channel in required
            }
            channels.update(
                {channel: "not_configured" for channel in route["declared_unbuilt"]}
            )
            call_statuses: dict[str, list[str]] = {channel: [] for channel in required}

            def add_record(item: object) -> None:
                try:
                    uniform = _as_pool_record(item)
                except (TypeError, ValueError) as exc:
                    LOGGER.error("cannot normalize linker record: %s", exc)
                    return
                records.setdefault(uniform.record_id, uniform)

            def add_trail(
                channel: str,
                op: str,
                query: dict,
                status: str,
                returned: Iterable[object] = (),
                *,
                from_snapshot: bool = False,
                elapsed_ms: int = 0,
                count_status: bool = True,
            ) -> None:
                returned_tuple = tuple(returned)
                if count_status:
                    call_statuses[channel].append(status)
                for item in returned_tuple:
                    add_record(item)
                trail.append(
                    TrailStep(
                        step=len(trail) + 1,
                        channel=channel,
                        op=op,
                        query=dict(query),
                        status=status,
                        n_records=len(returned_tuple),
                        from_snapshot=from_snapshot,
                        elapsed_ms=elapsed_ms,
                    )
                )

            def call_adapter(
                channel: str,
                operation: Any,
                *args: Any,
                count_status: bool = True,
                **kwargs: Any,
            ) -> AdapterResult | None:
                try:
                    result: AdapterResult = operation(*args, **kwargs)
                    add_trail(
                        channel,
                        result.op,
                        result.query,
                        result.status,
                        result.records,
                        from_snapshot=result.from_snapshot,
                        elapsed_ms=result.elapsed_ms,
                        count_status=count_status,
                    )
                    return result
                except Exception as exc:
                    LOGGER.error("%s linker query failed: %s", channel, exc)
                    query = dict(kwargs)
                    if args:
                        operation_name = getattr(operation, "__name__", "query")
                        if operation_name in {"resolve", "by_doi"}:
                            normalized = normalize_doi(args[0])
                            query.setdefault(
                                "doi",
                                normalized.casefold() if normalized is not None else args[0],
                            )
                        else:
                            query.setdefault("value", args[0])
                    add_trail(
                        channel,
                        getattr(operation, "__name__", "query"),
                        query,
                        "error",
                        count_status=count_status,
                    )
                    return None

            def call_ndltd(**query: Any) -> None:
                assert self.ndltd is not None
                trail_query = {key: value for key, value in query.items() if key != "limit"}
                try:
                    candidates: list[Candidate] = self.ndltd.search(**query)
                    ndltd_records = tuple(candidate.record for candidate in candidates)
                    add_trail(
                        "ndltd",
                        "search",
                        trail_query,
                        "hit" if ndltd_records else "no_match",
                        ndltd_records,
                    )
                except Exception as exc:
                    LOGGER.error("NDLTD linker query failed: %s", exc)
                    add_trail("ndltd", "search", trail_query, "error")

            # DOI, title, and author query blocks deliberately preserve the documented route order.
            if cit.doi and "doiorg" in required and self.doiorg is not None:
                call_adapter("doiorg", self.doiorg.resolve, cit.doi)
            if cit.doi and "openalex" in required and self.openalex is not None:
                call_adapter("openalex", self.openalex.by_doi, cit.doi)

            if cit.title and "ndltd" in required and self.ndltd is not None:
                call_ndltd(title=cit.title, limit=50)
            if cit.title and "ncl" in required and self.ncl is not None:
                ncl_title_result = call_adapter(
                    "ncl",
                    self.ncl.search,
                    title=cit.title,
                    author=cit.authors[0] if cit.authors and cit.lang == "zh" else None,
                    year=cit.year,
                )
                title_result_witnesses = bool(
                    ncl_title_result is not None
                    and any(
                        _adapter_record_is_witness(cit, record, self.config)
                        for record in ncl_title_result.records
                    )
                )
                if cit.authors and cit.lang == "zh" and not title_result_witnesses:
                    call_adapter(
                        "ncl",
                        self.ncl.search,
                        author=cit.authors[0],
                        year=cit.year,
                        # A successful title lookup already makes this channel
                        # usable; failure of the broader fallback must not erase it.
                        count_status=not (
                            ncl_title_result is not None
                            and ncl_title_result.status == "hit"
                        ),
                    )
            if cit.title and "openalex" in required and self.openalex is not None:
                call_adapter(
                    "openalex",
                    self.openalex.search,
                    title=cit.title,
                    per_page=self.config.openalex_per_page,
                )

            if cit.authors and "ndltd" in required and cit.lang == "zh" and self.ndltd is not None:
                for author in cit.authors[: self.config.max_authors_queried]:
                    call_ndltd(author=author, limit=self.config.ndltd_author_limit)
            if (
                not cit.title
                and cit.authors
                and "ncl" in required
                and cit.lang == "zh"
                and self.ncl is not None
            ):
                call_adapter(
                    "ncl",
                    self.ncl.search,
                    author=cit.authors[0],
                    year=cit.year,
                )
            if cit.authors and "openalex" in required and cit.lang == "en":
                author = family_name(cit.authors[0])
                if cit.year is not None and self.openalex is not None:
                    call_adapter(
                        "openalex",
                        self.openalex.search,
                        author=author,
                        year=cit.year,
                        per_page=self.config.openalex_per_page,
                    )
                elif self.openalex is not None:
                    add_trail(
                        "openalex",
                        "search",
                        {"author": author},
                        "skipped:unselective",
                        count_status=False,
                    )

            for channel in required:
                if configured.get(channel) is not None:
                    channels[channel] = _aggregate_channel(call_statuses[channel])

        ordered_records = tuple(records[key] for key in sorted(records))
        values: dict[str, object] = {
            "title": cit.title,
            "author": (
                None
                if not cit.authors
                else cit.authors[0]
                if len(cit.authors) == 1
                else list(cit.authors)
            ),
            "year": cit.year,
            "venue": cit.venue,
            "doi": cit.doi,
        }
        scores: dict[str, dict[str, float]] = {}
        for record in ordered_records:
            scores[record.record_id] = {
                "title": score_title(cit.title, record) if cit.title is not None else 0.0,
                "author": score_author(cit.authors, record) if cit.authors else 0.0,
                "year": score_year(cit.year, record) if cit.year is not None else 0.0,
                "venue": score_venue(cit.venue, record) if cit.venue is not None else 0.0,
                "doi": score_doi(cit.doi, record) if cit.doi is not None else 0.0,
            }

        if pool is not None:
            complete = True
        else:
            complete = all(
                channels.get(channel) in _GOOD_CHANNEL_STATUSES for channel in required
            )
            # PerioPath is a required witness channel for Chinese journals, but is
            # deliberately represented in ROUTING as declared-unbuilt.
            if route_type == "zh_journal" and channels.get("periopath") == "not_configured":
                complete = False
        thresholds = {
            "title": self.config.title_support,
            "author": self.config.author_support,
            "year": self.config.year_support,
            "venue": self.config.venue_support,
            "doi": 1.0,
        }
        elements: dict[str, ElementSupport] = {}
        for element in _ELEMENT_ORDER:
            if values[element] is None:
                elements[element] = ElementSupport(element, None, "not_searched", ())
                continue
            hits = [
                SupportHit(
                    record_id=record.record_id,
                    source=record.source,
                    score=scores[record.record_id][element],
                    record_title=_support_record_title(record, element, cit.title),
                )
                for record in ordered_records
                if scores[record.record_id][element] >= thresholds[element]
            ]
            hits.sort(key=lambda hit: (-hit.score, hit.record_id))
            elements[element] = ElementSupport(
                element=element,
                value=values[element],
                status="supported" if hits else "unattested" if complete else "channel_error",
                records=tuple(hits[: self.config.top_k]),
            )

        core = [
            element
            for element in ("title", "author", "year", "doi")
            if values[element] is not None
        ]
        witness_thresholds = {
            "title": self.config.witness_title,
            "author": self.config.witness_author,
            "year": self.config.witness_year,
            "doi": 1.0,
        }
        witnesses: list[tuple[PoolRecord, float]] = []
        if core:
            for record in ordered_records:
                minimum = min(scores[record.record_id][element] for element in core)
                if all(
                    scores[record.record_id][element] >= witness_thresholds[element]
                    for element in core
                ):
                    witnesses.append((record, minimum))
        witness_ids = tuple(sorted(record.record_id for record, _ in witnesses))
        best_minimum = (
            sorted(witnesses, key=lambda item: (-item[1], item[0].record_id))[0][1]
            if witnesses
            else None
        )
        doi_title_conflict = bool(
            cit.doi
            and cit.title
            and any(
                scores[record.record_id]["doi"] == 1.0
                and scores[record.record_id]["title"] < self.config.witness_title
                for record in ordered_records
            )
        )
        if (
            route_type == "zh_thesis"
            and cit.venue is not None
            and is_known_non_taiwan(cit.venue)
        ):
            full_status = "out_of_frame"
        elif route_type == "zh_journal" and not complete:
            full_status = "incomplete"
        else:
            full_status = "witness" if witnesses else "no_witness" if complete else "incomplete"
        full_tuple = FullTuple(
            status=full_status,
            record_ids=witness_ids,
            min_element_score=best_minimum,
            doi_title_conflict=doi_title_conflict,
        )
        return SupportMap(
            cid=cit.cid,
            source_type=route_type,
            channels=channels,
            elements=elements,
            full_tuple=full_tuple,
            pool_size=len(ordered_records),
            trail=tuple(trail),
            config=asdict(self.config),
            meta={
                "citelink_version": __version__,
                "linked_at": _now(),
                "snapshot_mode": self._snapshot_mode(pool is not None),
            },
        )

    def link_file(
        self,
        in_path: Path,
        out_dir: Path,
        run_id: str | None = None,
        *,
        parse: bool = False,
    ) -> dict:
        source = Path(in_path)
        requested = Path(out_dir)
        if run_id is not None:
            if not run_id or Path(run_id).name != run_id:
                raise ValueError("run_id must be one path component")
            destination = requested / run_id
        else:
            destination = requested
            run_id = destination.name

        data_root = Path(
            os.environ.get("CITELINK_DATA", "./data")
        ).resolve()
        runs_root = (data_root / "runs").resolve()
        resolved_destination = destination.resolve()
        if not resolved_destination.is_relative_to(runs_root):
            raise ValueError(f"linker output must be inside {runs_root}")
        destination.mkdir(parents=True, exist_ok=True)

        maps: list[SupportMap] = []
        document_summaries: dict[str, dict] = {}
        errors = 0
        input_count = 0

        def default_document_id() -> str:
            name = source.name
            suffix = ".refs.jsonl"
            return name[: -len(suffix)] if name.endswith(suffix) else source.stem

        def document_id(value: dict) -> str:
            raw = value.get("doc_id")
            resolved = raw if isinstance(raw, str) and raw else default_document_id()
            if Path(resolved).name != resolved or resolved in {".", ".."}:
                raise ValueError(f"invalid doc_id for summary filename: {resolved!r}")
            return resolved

        def new_counts() -> dict[str, int]:
            return {
                "eligible": 0,
                "parsed": 0,
                "witness": 0,
                "no_witness": 0,
                "incomplete": 0,
                "out_of_frame": 0,
            }

        def document_summary(doc_id: str) -> dict:
            if doc_id not in document_summaries:
                document_summaries[doc_id] = {
                    "doc_id": doc_id,
                    **new_counts(),
                    "by_band": {
                        "pre_2013": new_counts(),
                        "index": new_counts(),
                        "unknown": new_counts(),
                    },
                }
            return document_summaries[doc_id]

        def year_band(year: object) -> str:
            if isinstance(year, bool):
                return "unknown"
            try:
                number = int(year)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return "unknown"
            return "pre_2013" if number <= 2013 else "index"

        def citation_id(value: dict, doc_id: str, line_number: int) -> str:
            existing = value.get("cid")
            if existing is not None and str(existing):
                return str(existing)
            raw_index = value.get("idx", line_number)
            try:
                return f"{doc_id}#{int(raw_index):03d}"
            except (TypeError, ValueError):
                return f"{doc_id}#{raw_index}"

        with source.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                input_count += 1
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise TypeError("expected a JSON object")

                    if parse:
                        doc_id = document_id(value)
                        summary = document_summary(doc_id)
                        source_type = value.get("class") or value.get("source_type")
                        if source_type != "zh_thesis" or value.get("doi"):
                            continue
                        parsed = parse_citation(value)
                        band = year_band(parsed.year if parsed.parse_ok else value.get("year_hint"))
                        summary["eligible"] += 1
                        summary["by_band"][band]["eligible"] += 1
                        if not parsed.parse_ok:
                            continue
                        summary["parsed"] += 1
                        summary["by_band"][band]["parsed"] += 1
                        augmented = dict(value)
                        augmented.update(parsed.to_dict())
                        augmented["cid"] = citation_id(value, doc_id, line_number)
                        citation = ParsedCitation.from_dict(augmented)
                    else:
                        citation = ParsedCitation.from_dict(value)

                    linked = self.link(citation)
                    maps.append(linked)
                    if parse:
                        status = linked.full_tuple.status
                        summary[status] += 1
                        summary["by_band"][band][status] += 1
                except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                    errors += 1
                    LOGGER.error("cannot link %s line %d: %s", source, line_number, exc)

        counts = {
            "input": input_count,
            "linked": len(maps),
            "errors": errors,
            "eligible": sum(item["eligible"] for item in document_summaries.values()),
            "parsed": sum(item["parsed"] for item in document_summaries.values()),
            "witness": sum(item.full_tuple.status == "witness" for item in maps),
            "no_witness": sum(item.full_tuple.status == "no_witness" for item in maps),
            "incomplete": sum(item.full_tuple.status == "incomplete" for item in maps),
            "out_of_frame": sum(
                item.full_tuple.status == "out_of_frame" for item in maps
            ),
        }
        support_text = "".join(
            json.dumps(item.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
            for item in maps
        )
        run = {
            "run_id": run_id,
            "config": asdict(self.config),
            "input": str(source.resolve()),
            "snapshot_mode": self._snapshot_mode(),
            "versions": {"citelink": __version__},
            "counts": counts,
            "parse": parse,
            "document_summaries": {
                doc_id: f"{doc_id}.summary.json" for doc_id in sorted(document_summaries)
            },
            "meta": {"linked_at": _now()},
        }
        _write_atomic(destination / "support.jsonl", support_text)
        for doc_id in sorted(document_summaries):
            _write_atomic(
                destination / f"{doc_id}.summary.json",
                json.dumps(
                    document_summaries[doc_id],
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
        _write_atomic(
            destination / "run.json",
            json.dumps(run, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        return counts


def _write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"refusing to overwrite temporary file: {temporary}")
    created = False
    try:
        temporary.write_text(text, encoding="utf-8")
        created = True
        os.replace(temporary, path)
    except BaseException:
        if created and temporary.exists():
            temporary.unlink()
        raise
