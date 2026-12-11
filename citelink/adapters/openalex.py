"""OpenAlex works adapter."""

from __future__ import annotations

import re
from urllib.parse import quote

import requests

from .base import AdapterResult, BaseAdapter, Record, Status
from .doiorg import normalize_doi


_FILTER_SYNTAX = re.compile(r"[,:|!]")


def _filter_value(value: str) -> str:
    return _FILTER_SYNTAX.sub(" ", value).strip()


class OpenAlexAdapter(BaseAdapter):
    source = "openalex"
    SELECT = (
        "id,doi,title,display_name,publication_year,type,authorships,"
        "primary_location,biblio,ids"
    )

    def by_doi(self, doi: str) -> AdapterResult:
        normalized = normalize_doi(doi)
        if normalized is None:
            return self._config_result("by_doi", {"doi": doi})
        canonical = normalized.lower()
        work_id = quote(f"https://doi.org/{normalized}", safe=":/")
        return self._request(
            "by_doi",
            {"doi": canonical},
            "GET",
            f"https://api.openalex.org/works/{work_id}",
            {},
            {"select": self.SELECT, "mailto": self.mailto},
        )

    def search(
        self,
        *,
        title: str | None = None,
        author: str | None = None,
        year: int | None = None,
        per_page: int = 10,
    ) -> AdapterResult:
        if title is not None and not isinstance(title, str):
            raise TypeError("title must be a string or None")
        if author is not None and not isinstance(author, str):
            raise TypeError("author must be a string or None")
        if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
            raise TypeError("year must be an int or None")
        if isinstance(per_page, bool) or not isinstance(per_page, int):
            raise TypeError("per_page must be an int")
        if per_page < 1:
            raise ValueError("per_page must be positive")

        filters: list[str] = []
        query: dict = {}
        if title is not None and title.strip():
            query["title"] = title
            filters.append(f"title.search:{_filter_value(title)}")
        if author is not None and author.strip():
            query["author"] = author
            filters.append(f"raw_author_name.search:{_filter_value(author)}")
        if year is not None:
            query["year"] = year
            filters.append(f"publication_year:{year}")
        if not filters:
            raise ValueError("at least one search field is required")
        query["per_page"] = per_page
        return self._request(
            "search",
            query,
            "GET",
            "https://api.openalex.org/works",
            {},
            {
                "filter": ",".join(filters),
                "per-page": per_page,
                "select": self.SELECT,
                "mailto": self.mailto,
            },
        )

    def _parse_success(
        self,
        op: str,
        query: dict,
        body: object,
        json_ok: bool,
        response: requests.Response,
    ) -> tuple[Status, tuple[Record, ...], str | None, dict]:
        if not json_ok or not isinstance(body, dict):
            raise ValueError("OpenAlex response is not a JSON object")
        if op == "by_doi":
            return "hit", (self.to_record(body),), None, {}
        if op == "search":
            results = body.get("results")
            if not isinstance(results, list):
                raise ValueError("OpenAlex search response has no results list")
            records = tuple(self.to_record(work) for work in results)
            count = None
            if isinstance(body.get("meta"), dict):
                count = body["meta"].get("count")
            return (
                "hit" if records else "no_match",
                records,
                None,
                {"count": count},
            )
        raise ValueError(f"unknown OpenAlex operation: {op}")

    @staticmethod
    def to_record(work: dict) -> Record:
        if not isinstance(work, dict):
            raise TypeError("OpenAlex work must be an object")
        raw_id = work.get("id")
        url = raw_id if isinstance(raw_id, str) else None
        suffix = url.rsplit("/", 1)[-1] if url else "unknown"

        title_value = work.get("display_name") or work.get("title")
        title = title_value if isinstance(title_value, str) else None

        authors: list[str] = []
        authorships = work.get("authorships")
        if isinstance(authorships, list):
            for authorship in authorships:
                if not isinstance(authorship, dict):
                    continue
                author = authorship.get("author")
                display_name = author.get("display_name") if isinstance(author, dict) else None
                if not isinstance(display_name, str) or not display_name:
                    display_name = authorship.get("raw_author_name")
                if isinstance(display_name, str) and display_name:
                    authors.append(display_name)

        year: int | None = None
        raw_year = work.get("publication_year")
        if not isinstance(raw_year, bool):
            try:
                year = int(raw_year) if raw_year is not None else None
            except (TypeError, ValueError):
                year = None

        venue: str | None = None
        location = work.get("primary_location")
        if isinstance(location, dict):
            source = location.get("source")
            if isinstance(source, dict) and isinstance(source.get("display_name"), str):
                venue = source["display_name"]

        ids = work.get("ids")
        raw_doi = ids.get("doi") if isinstance(ids, dict) else None
        if not raw_doi:
            raw_doi = work.get("doi")
        doi = normalize_doi(raw_doi) if isinstance(raw_doi, str) else None
        own_type = work.get("type")
        return Record(
            source="openalex",
            record_id=f"openalex:{suffix}",
            title=title,
            authors=tuple(authors),
            year=year,
            venue=venue,
            doi=doi.lower() if doi else None,
            type=own_type if isinstance(own_type, str) else None,
            url=url,
            metadata_available=True,
            raw=work,
        )
