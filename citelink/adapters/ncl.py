"""National Central Library Alma SRU adapter."""

from __future__ import annotations

from dataclasses import replace
import re
import unicodedata
from xml.etree import ElementTree

import requests

from .base import AdapterResult, BaseAdapter, Record, SnapshotStore, Status


_SRU_NAMESPACE = "http://www.loc.gov/zing/srw/"
_MARC_NAMESPACE = "http://www.loc.gov/MARC21/slim"
_SRU = f"{{{_SRU_NAMESPACE}}}"
_MARC = f"{{{_MARC_NAMESPACE}}}"
_SUBTITLE_SEPARATOR = re.compile(r"[：:－-]")
_WHITESPACE = re.compile(r"\s+")
_TRAILING_TITLE_PUNCTUATION = re.compile(r"(?:\s*[:=/])+\s*$")
_AD_YEAR = re.compile(r"(?<!\d)((?:18|19|20|21)\d{2})(?!\d)")
_MINGUO_YEAR = re.compile(r"民(?:國)?\s*(\d{1,3})")
_THESIS_PREFIX = re.compile(r"^(?:碩士|博士)論文\s*(?:--|－－|––|——)\s*")
_INSTITUTION_CODE = re.compile(r"^[A-Za-z0-9_]+$")

# The explicitly fixed list avoids guessing whether the first two characters form
# a surname. Longer additions here remain deterministic and exact.
_COMPOUND_SURNAMES = (
    "歐陽",
    "司馬",
    "諸葛",
    "上官",
    "司徒",
    "張簡",
    "范姜",
    "陳李",
    "張廖",
    "夏侯",
    "皇甫",
    "公孫",
    "慕容",
    "宇文",
    "長孫",
    "令狐",
    "東方",
    "西門",
    "南宮",
    "司空",
    "司寇",
    "尉遲",
    "軒轅",
    "仲孫",
    "鍾離",
    "太史",
    "端木",
    "公羊",
    "公冶",
    "宗政",
    "濮陽",
    "淳于",
    "單于",
    "申屠",
    "公西",
    "拓跋",
    "呼延",
    "萬俟",
)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _collapse_space(value: str) -> str:
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", value)).strip()


def _quote_cql(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _normalize_cql(value: str) -> str:
    return _collapse_space(value)


def _title_words(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    characters = (
        " " if unicodedata.category(character)[0] in {"P", "S", "Z", "C"}
        else character
        for character in normalized
    )
    return _WHITESPACE.sub(" ", "".join(characters)).strip()


def _main_title(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    return _collapse_space(_SUBTITLE_SEPARATOR.split(normalized, maxsplit=1)[0])


def _swap_tai(value: str) -> str:
    return value.translate(str.maketrans({"臺": "台", "台": "臺"}))


def _spaced_author(value: str) -> str:
    compact = re.sub(r"[\s|]+", "", unicodedata.normalize("NFKC", value))
    if not compact:
        return ""
    surname_length = 2 if compact.startswith(_COMPOUND_SURNAMES) else 1
    if len(compact) <= surname_length:
        return compact
    return f"{compact[:surname_length]} {compact[surname_length:]}"


def _first_subfield(record: ElementTree.Element, tag: str, code: str) -> str | None:
    for field in record.findall(f"{_MARC}datafield[@tag='{tag}']"):
        for subfield in field.findall(f"{_MARC}subfield[@code='{code}']"):
            if subfield.text and subfield.text.strip():
                return subfield.text.strip()
    return None


def _clean_title(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = _TRAILING_TITLE_PUNCTUATION.sub("", value).strip()
    return cleaned or None


def _clean_author(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r",+\s*$", "", value.replace("|", "")).strip()
    return cleaned or None


def _statement_author(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"\[\s*撰\s*\]|撰|著", "", value)
    cleaned = cleaned.strip(" /,，;；:：")
    return cleaned or None


def _parse_year(value: str | None) -> int | None:
    if value is None:
        return None
    ad_match = _AD_YEAR.search(value)
    if ad_match is not None:
        return int(ad_match.group(1))
    minguo_match = _MINGUO_YEAR.search(value)
    if minguo_match is not None:
        return int(minguo_match.group(1)) + 1911
    return None


def _raw_marc(record: ElementTree.Element, titles: list[str], is_thesis: bool) -> dict:
    leader = record.findtext(f"{_MARC}leader")
    controlfields = [
        {"tag": field.get("tag", ""), "value": field.text or ""}
        for field in record.findall(f"{_MARC}controlfield")
    ]
    datafields = []
    for field in record.findall(f"{_MARC}datafield"):
        datafields.append(
            {
                "tag": field.get("tag", ""),
                "ind1": field.get("ind1", ""),
                "ind2": field.get("ind2", ""),
                "subfields": [
                    {"code": subfield.get("code", ""), "value": subfield.text or ""}
                    for subfield in field.findall(f"{_MARC}subfield")
                ],
            }
        )
    return {
        "leader": leader,
        "controlfields": controlfields,
        "datafields": datafields,
        "titles": titles,
        "is_thesis": is_thesis,
    }


class NclAdapter(BaseAdapter):
    """Search NCL or NBINet records through the Alma SRU gateway."""

    source = "ncl"
    DEFAULT_INSTITUTION_CODE = "886NCL_INST"
    MAXIMUM_RECORDS = 10

    def __init__(
        self,
        store: SnapshotStore,
        institution_code: str = DEFAULT_INSTITUTION_CODE,
        mailto: str | None = None,
        min_interval_s: float = 1.0,
        timeout: tuple[float, float] = (10.0, 30.0),
        session: requests.Session | None = None,
    ) -> None:
        if not isinstance(institution_code, str):
            raise TypeError("institution_code must be a string")
        if not _INSTITUTION_CODE.fullmatch(institution_code):
            raise ValueError("institution_code must contain only letters, digits, or underscores")
        interval = float(min_interval_s)
        if interval < 1.0:
            raise ValueError("NCL requests must be spaced at least one second apart")
        self.institution_code = institution_code
        self.endpoint = (
            "https://ap01.alma.exlibrisgroup.com/view/sru/"
            f"{institution_code}"
        )
        super().__init__(
            store,
            mailto=mailto,
            min_interval_s=interval,
            timeout=timeout,
            session=session,
        )

    def search(
        self,
        *,
        title: str | None = None,
        author: str | None = None,
        year: int | None = None,
    ) -> AdapterResult:
        """Run the fixed title ladder, then an exact author fallback if supplied."""

        if title is not None and not isinstance(title, str):
            raise TypeError("title must be a string or None")
        if author is not None and not isinstance(author, str):
            raise TypeError("author must be a string or None")
        if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
            raise TypeError("year must be an int or None")

        clean_title = title if title is not None and title.strip() else None
        clean_author = author if author is not None and author.strip() else None
        if clean_title is None and clean_author is None:
            raise ValueError("title or author is required")

        public_query: dict = {}
        if clean_title is not None:
            public_query["title"] = title
        if clean_author is not None:
            public_query["author"] = author
        if year is not None:
            public_query["year"] = year

        ladder: list[tuple[str, str]] = []
        if clean_title is not None:
            words = _title_words(clean_title)
            main = _main_title(clean_title)
            if words:
                ladder.append(
                    ("title_words", f'alma.title all "{_quote_cql(words)}"')
                )
            if main:
                ladder.append(
                    ("title_exact", f'alma.title="{_quote_cql(main)}"')
                )
                swapped = _swap_tai(main)
                if swapped != main:
                    ladder.append(
                        (
                            "title_exact_tai_variant",
                            f'alma.title="{_quote_cql(swapped)}"',
                        )
                    )

        if clean_author is not None:
            spaced = _spaced_author(clean_author)
            if spaced:
                ladder.append(
                    ("author_exact", f'alma.creator="{_quote_cql(spaced)}"')
                )

        if not ladder:
            raise ValueError("title or author must contain searchable text")

        trail: list[dict] = []
        last_result: AdapterResult | None = None
        for rung, cql in ladder:
            result = self._search_cql(cql)
            last_result = result
            trail.append(
                {
                    "rung": rung,
                    "cql": cql,
                    "status": result.status,
                    "n_records": len(result.records),
                    "error": result.error,
                    "from_snapshot": result.from_snapshot,
                    "elapsed_ms": result.elapsed_ms,
                }
            )
            if result.status != "no_match":
                return self._with_trail(result, public_query, trail, rung)

        assert last_result is not None
        return self._with_trail(last_result, public_query, trail, None)

    def _search_cql(self, cql: str) -> AdapterResult:
        normalized = _normalize_cql(cql)
        return self._request(
            "search",
            {"cql": normalized},
            "GET",
            self.endpoint,
            {"Accept": "application/xml, text/xml"},
            {
                "version": "1.2",
                "operation": "searchRetrieve",
                "recordSchema": "marcxml",
                "maximumRecords": self.MAXIMUM_RECORDS,
                "query": normalized,
            },
        )

    def _with_trail(
        self,
        result: AdapterResult,
        public_query: dict,
        trail: list[dict],
        hit_rung: str | None,
    ) -> AdapterResult:
        meta = dict(result.meta)
        meta.update(
            {
                "institution_code": self.institution_code,
                "trail": trail,
                "hit_rung": hit_rung if result.status == "hit" else None,
            }
        )
        return replace(
            result,
            query=public_query,
            elapsed_ms=sum(int(step["elapsed_ms"]) for step in trail),
            meta=meta,
        )

    def _parse_success(
        self,
        op: str,
        query: dict,
        body: object,
        json_ok: bool,
        response: requests.Response,
    ) -> tuple[Status, tuple[Record, ...], str | None, dict]:
        del body, json_ok
        if op != "search":
            raise ValueError(f"unknown NCL operation: {op}")

        content = getattr(response, "content", b"")
        if isinstance(content, str):
            content = content.encode("utf-8")
        if not isinstance(content, bytes) or not content.strip():
            return "error", (), "bad_xml", {}
        try:
            root = ElementTree.fromstring(content)
        except ElementTree.ParseError:
            return "error", (), "bad_xml", {}

        diagnostics = [
            " ".join("".join(element.itertext()).split())
            for element in root.iter()
            if _local_name(element.tag) == "diagnostics"
        ]
        if diagnostics:
            return (
                "error",
                (),
                "sru_diagnostic",
                {"diagnostics": [value for value in diagnostics if value]},
            )

        number_text = root.findtext(f"{_SRU}numberOfRecords")
        try:
            number_of_records = int(number_text) if number_text is not None else None
        except ValueError:
            number_of_records = None
        if number_of_records is None or number_of_records < 0:
            return "error", (), "bad_xml", {}
        if number_of_records == 0:
            return "no_match", (), None, {"number_of_records": 0}

        try:
            records = tuple(
                self.to_record(record)
                for record in root.findall(f".//{_MARC}record")
            )
        except ValueError:
            return "error", (), "bad_xml", {"number_of_records": number_of_records}
        if not records:
            return "error", (), "bad_xml", {"number_of_records": number_of_records}
        return (
            "hit",
            records,
            None,
            {
                "number_of_records": number_of_records,
                "returned_records": len(records),
            },
        )

    @staticmethod
    def to_record(marc: ElementTree.Element) -> Record:
        control_number = marc.findtext(f"{_MARC}controlfield[@tag='001']")
        if control_number is None or not control_number.strip():
            raise ValueError("MARC record has no 001 control field")
        control_number = control_number.strip()

        title_a = _clean_title(_first_subfield(marc, "245", "a"))
        title_b = _clean_title(_first_subfield(marc, "245", "b"))
        titles = [value for value in (title_a, title_b) if value is not None]
        primary_title = (
            " ".join((title_a, title_b))
            if title_a is not None and title_b is not None
            else title_a or title_b
        )

        statement = _first_subfield(marc, "245", "c")
        author = _clean_author(_first_subfield(marc, "100", "a"))
        if author is None:
            author = _statement_author(statement)

        year_source = _first_subfield(marc, "260", "c")
        if year_source is None:
            year_source = _first_subfield(marc, "264", "c")

        thesis_fields = marc.findall(f"{_MARC}datafield[@tag='502']")
        venue_source = _first_subfield(marc, "502", "a")
        venue: str | None = None
        if venue_source is not None:
            venue = _THESIS_PREFIX.sub("", venue_source).strip() or None
        if venue is None:
            venue = _first_subfield(marc, "710", "a")

        is_thesis = bool(thesis_fields) or (statement is not None and "撰" in statement)
        raw = _raw_marc(marc, titles, is_thesis)
        return Record(
            source="ncl",
            record_id=f"ncl:{control_number}",
            title=primary_title,
            authors=(author,) if author is not None else (),
            year=_parse_year(year_source),
            venue=venue,
            doi=None,
            type="thesis" if is_thesis else None,
            url=(
                "https://ncltw.primo.exlibrisgroup.com/discovery/fulldisplay"
                f"?docid=alma{control_number}&context=L&vid=886NCL_INST:LIB"
            ),
            metadata_available=True,
            raw=raw,
        )


__all__ = ["NclAdapter"]
