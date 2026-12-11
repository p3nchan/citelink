"""doi.org CSL and registration-agency adapter."""

from __future__ import annotations

import re
from urllib.parse import quote

import requests

from .base import AdapterResult, BaseAdapter, Record, SnapshotStore, Status


_DOI_PREFIX = re.compile(
    r"^(?:doi\s*:\s*|https?://(?:dx\.)?doi\.org/|(?:dx\.)?doi\.org/)",
    re.IGNORECASE,
)
_DOI = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)


def normalize_doi(s: str) -> str | None:
    """Return a bare syntactically valid DOI while preserving its case."""

    if not isinstance(s, str):
        return None
    value = s.strip()
    while True:
        stripped = _DOI_PREFIX.sub("", value, count=1)
        if stripped == value:
            break
        value = stripped.strip()
    return value if _DOI.fullmatch(value) else None


def _string_or_first(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and isinstance(value[0], str):
        return value[0]
    return None


class DoiOrgAdapter(BaseAdapter):
    source = "doiorg"

    def resolve(self, doi: str) -> AdapterResult:
        normalized = normalize_doi(doi)
        if normalized is None:
            return self._config_result("resolve", {"doi": doi})
        canonical = normalized.lower()
        return self._request(
            "resolve",
            {"doi": canonical},
            "GET",
            f"https://doi.org/{quote(normalized, safe='/')}",
            {"Accept": "application/vnd.citationstyles.csl+json"},
            None,
        )

    def registration_agency(self, doi: str) -> AdapterResult:
        normalized = normalize_doi(doi)
        if normalized is None:
            return self._config_result("ra", {"doi": doi})
        prefix = normalized.split("/", 1)[0].lower()
        return self._request(
            "ra",
            {"prefix": prefix},
            "GET",
            f"https://doi.org/ra/{quote(prefix, safe='')}",
            {"Accept": "application/json"},
            None,
        )

    def _parse_success(
        self,
        op: str,
        query: dict,
        body: object,
        json_ok: bool,
        response: requests.Response,
    ) -> tuple[Status, tuple[Record, ...], str | None, dict]:
        final_url = response.url if isinstance(response.url, str) else ""
        if op == "resolve":
            doi = str(query["doi"])
            if not json_ok:
                record = Record(
                    source=self.source,
                    record_id=f"doiorg:{doi}",
                    title=None,
                    authors=(),
                    year=None,
                    venue=None,
                    doi=doi,
                    type=None,
                    url=final_url or None,
                    metadata_available=False,
                    raw={},
                )
                return "hit", (record,), None, {}
            if not isinstance(body, dict):
                raise ValueError("CSL response is not an object")
            record = self.to_record(body, final_url)
            if record.doi is None:
                record = Record(
                    source=record.source,
                    record_id=f"doiorg:{doi}",
                    title=record.title,
                    authors=record.authors,
                    year=record.year,
                    venue=record.venue,
                    doi=doi,
                    type=record.type,
                    url=record.url,
                    metadata_available=True,
                    raw=record.raw,
                )
            return "hit", (record,), None, {}

        if op == "ra":
            if not json_ok or not isinstance(body, list) or not body:
                raise ValueError("RA response is not a non-empty list")
            first = body[0]
            if not isinstance(first, dict) or not isinstance(first.get("RA"), str):
                raise ValueError("RA response has no agency")
            agency = first["RA"]
            if agency.casefold() == "invalid doi":
                return "no_match", (), None, {"ra": agency}
            return "hit", (), None, {"ra": agency}
        raise ValueError(f"unknown doi.org operation: {op}")

    @staticmethod
    def to_record(csl: dict, final_url: str) -> Record:
        authors: list[str] = []
        raw_authors = csl.get("author")
        if isinstance(raw_authors, list):
            for author in raw_authors:
                if not isinstance(author, dict):
                    continue
                literal = author.get("literal")
                if isinstance(literal, str) and literal.strip():
                    authors.append(literal.strip())
                    continue
                family = author.get("family")
                given = author.get("given")
                family_text = family.strip() if isinstance(family, str) else ""
                given_text = given.strip() if isinstance(given, str) else ""
                if family_text and given_text:
                    authors.append(f"{family_text}, {given_text}")
                elif family_text or given_text:
                    authors.append(family_text or given_text)

        year: int | None = None
        issued = csl.get("issued")
        if isinstance(issued, dict):
            date_parts = issued.get("date-parts")
            try:
                raw_year = date_parts[0][0]
                if not isinstance(raw_year, bool):
                    year = int(raw_year)
            except (IndexError, KeyError, TypeError, ValueError):
                year = None

        raw_doi = csl.get("DOI")
        doi = raw_doi.strip().lower() if isinstance(raw_doi, str) else None
        record_id = f"doiorg:{doi}" if doi else "doiorg:unknown"
        csl_type = csl.get("type")
        return Record(
            source="doiorg",
            record_id=record_id,
            title=_string_or_first(csl.get("title")),
            authors=tuple(authors),
            year=year,
            venue=_string_or_first(csl.get("container-title")),
            doi=doi,
            type=csl_type if isinstance(csl_type, str) else None,
            url=final_url or None,
            metadata_available=True,
            raw=csl,
        )
