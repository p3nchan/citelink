"""Deterministic parsing for citation classes emitted by:mod:`citelink.extract`.

The parser is intentionally conservative.  It recognizes the citation
grammars used by the linking pipeline and marks everything else as a parse
failure instead of guessing field boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from collections.abc import Mapping
import json
import re
from typing import TextIO

from .extract import extract_doi, strip_retrieved_url_trailer
from .institutions import split_school
from .normalize import to_ad_year


_YEAR = r"(?:民(?:國)?\s*\d{2,4}|\d{2,4})"
_PREFIX = (
    rf"^(?P<authors>[^（(]+?)\s*[（(]\s*"
    rf"(?P<year>{_YEAR})(?P<year_suffix>[a-z]?)\s*[）)]\s*[。．.]\s*"
)
_DEGREE = r"(?:[碩博]士(?:學位)?論文)"
_UNPUBLISHED_DEGREE = rf"(?:未出版之?{_DEGREE})"
_BOOK_DEGREE = rf"(?:{_DEGREE}|博碩士論文|學位論文)"

_BARE_BRACKETED = re.compile(
    _PREFIX
    + rf"(?P<title>.+?)\s*(?P<open>[［〔\[（(])\s*"
    + rf"(?P<mark>{_DEGREE})\s*(?P<close>[］〕\]）)])"
    + r"\s*[。．.]\s*(?P<venue>.+?)\s*[，,]\s*(?P<city>[^。．.]+)"
    + r"\s*[。．.]?\s*$",
    re.UNICODE,
)
_INLINE_DEGREE = re.compile(
    _PREFIX
    + rf"(?P<title>.+?)\s*(?P<open>[［〔\[（(])\s*"
    + rf"(?P<mark>{_DEGREE})\s*[，,]\s*(?P<venue>.+?)"
    + r"\s*[，,]\s*(?P<city>[^）)］〕\]]+)\s*(?P<close>[］〕\]）)])"
    + r"\s*[。．.]?\s*$",
    re.UNICODE,
)

_BRACKETED = re.compile(
    _PREFIX
    + rf"(?P<title>.+?)\s*(?P<open>[［〔\[（(])\s*"
    + rf"(?P<mark>{_UNPUBLISHED_DEGREE})\s*(?P<close>[］〕\]）)])"
    + r"\s*(?:[。．.]|[，,])?\s*(?P<venue>.+?)\s*$",
    re.UNICODE,
)
_APA5 = re.compile(
    _PREFIX
    + rf"(?P<title>.+?)[。．.]\s*(?P<venue>.+?)\s*{_DEGREE}"
    + r"\s*[，,]\s*未出版\s*[，,]\s*(?P<city>[^。．.]+)"
    + r"\s*[。．.]?\s*$",
    re.UNICODE,
)
_APA6 = re.compile(
    _PREFIX
    + rf"(?P<title>.+?)[。．.]\s*(?:未出版之?)?{_DEGREE}"
    + r"\s*[，,]\s*(?P<venue>.+?)\s*[，,]\s*(?P<city>[^。．.]+)"
    + r"\s*[。．.]?\s*$",
    re.UNICODE,
)
_BOOK_STYLE = re.compile(
    r"^(?P<authors>[^，,（(]+?)\s*(?P<year_open>[，,（(])\s*"
    rf"(?P<year>{_YEAR})(?P<year_suffix>[a-z]?)\s*"
    r"(?P<year_close>[）)]?)\s*(?P<year_sep>[，,。．.])\s*"
    r"(?P<title_open>[《〈])\s*(?P<title>.+?)\s*(?P<title_close>[》〉])"
    r"\s*[。．.]\s*(?:(?P<city_before>[^：:。．]+?)\s*[：:]\s*)?"
    rf"(?P<venue>.+?)\s*{_BOOK_DEGREE}"
    r"(?:\s*[，,]\s*(?P<city_after>[^。．.]+))?\s*[。．.]?\s*$",
    re.UNICODE,
)
_ABBREVIATED = re.compile(
    _PREFIX
    + rf"(?P<title>.+?)[。．.]\s*(?P<venue>.+?)\s*{_DEGREE}"
    + r"\s*[。．.]?\s*$",
    re.UNICODE,
)
_EN_DOI = re.compile(
    r"^(?P<authors>.+?)\s+\(\s*(?P<year>\d{4})(?P<year_suffix>[a-z]?)\s*\)"
    r"\.\s+(?P<title>.+?)\.\s+(?P<venue>.+?)\.\s*$",
    re.UNICODE,
)
_DOI_INTRO = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/(?:doi\.org/)?|doi\s*:\s*)"
    r"10\.\d{4,9}/",
    re.IGNORECASE,
)
_BRACKET_PAIRS = {"［": "］", "〔": "〕", "[": "]", "（": "）", "(": ")"}
_ALL_BRACKET_PAIRS = {**_BRACKET_PAIRS, "﹝": "﹞"}
_OPEN_BRACKETS = set(_ALL_BRACKET_PAIRS)
_CLOSE_BRACKETS = set(_ALL_BRACKET_PAIRS.values())

# v2 grammars. They run only when no v1 grammar above matches, so every v1
# result (success or specific failure) is unchanged. Each v2 reading must be
# the only reading of the string; anything else fails closed.
_V2_DEGREE = r"(?:[碩博]士(?:學位)?論文|博碩士論文|學位論文)"
_V2_UNPUBLISHED = r"(?:未?出版之?)?"
_V2_DEGREE_MARK = re.compile(r"博碩士論文|[碩博]士(?:學位)?論文|學位論文")
_V2_YEAR_PAREN = re.compile(
    r"[（(]\s*(?:民國?\s*)?\d{2,4}[a-z]?(?:\s*[/／.]\s*\d{1,2}){0,2}\s*[）)]"
)
_V2_JOURNAL = re.compile(
    r"[，,]\s*(?:\d+\s*(?:[（(]\s*\d+\s*[）)])?|[（(]\s*\d+\s*[）)])"
    r"\s*[，,：:]\s*\d+\s*[-–—－~～]\s*\d+"
)
_V2_JOURNAL_VENUE = re.compile(r"期刊|學報|季刊|月刊|雜誌")
_V2_TW_CITY = re.compile(
    r"(?:[臺台][北中南東]|新北|桃園|高雄|基隆|新竹|嘉義|苗栗|彰化|南投|雲林|屏東"
    r"|宜蘭|花蓮|澎湖|金門|連江)[市巿縣]?"
)
_V2_ENUMERATOR = re.compile(r"^\d{1,3}\s*[.．、]\s*(?=\D)")
_V2_NDLTD = r"臺\s*灣\s*博\s*碩\s*士\s*論\s*文\s*知\s*識\s*加\s*值\s*系\s*統"
_V2_TRAILING_NOISE = re.compile(
    r"(?:\s*[。．.]?\s*(?:(?:取自|檢索自|擷取自)\s*)?(?:https?://[!-~]+|"
    + _V2_NDLTD
    + r"))+\s*[。．.]?\s*$",
    re.IGNORECASE,
)
_V2_PREFIX = re.compile(
    r"^(?P<authors>[^（(）)《》〈〉\[\]［］〔〕﹝﹞，,。．.：:\d]+?)\s*[（(]\s*"
    rf"(?P<year>{_YEAR})(?P<year_suffix>[a-z]?)\s*[）)]"
    r"\s*(?P<sep>[。．.：:，,]?)\s*(?P<rest>.*)$",
    re.DOTALL,
)
_V2_BOOK_TITLE = re.compile(
    r"^(?P<open>[《〈])(?P<title>[^《》〈〉]+)(?P<close>[》〉])"
    r"\s*[。．.，,]?\s*(?P<tail>.*)$",
    re.DOTALL,
)
_V2_TITLE_BEFORE_BRACKET = re.compile(
    rf"^(?P<title>[^。．]+?)\s*(?P<tail>[（(［〔\[﹝]\s*{_V2_UNPUBLISHED}{_V2_DEGREE}.*)$",
    re.DOTALL,
)
_V2_TITLE_SENTENCE = re.compile(
    r"^(?P<title>[^。．]+?)\s*[。．]\s*(?P<tail>.*)$", re.DOTALL
)
_V2_CITY = r"[^，,。．：:\s（）()]{2,5}"
_V2_VENUE = r"[^，,。．：:《》〈〉「」『』\d]+?"
_V2_BRACKETED_VENUE = r"[^，,。．：:《》〈〉「」『』\d（）()［］〔〕\[\]﹝﹞]+?"
_V2_END = r"\s*[。．.]?\s*$"
_V2_TAILS = (
    # 某大學某所碩士論文 / 台北：某大學某所碩士論文 / …碩士論文，未出版，台北。
    re.compile(
        rf"^(?:(?P<city_pre>{_V2_CITY}?)\s*[：:]\s*)?(?P<venue>{_V2_VENUE})"
        rf"\s*(?:未出版之?)?{_V2_DEGREE}(?:\s*[，,]\s*未出版)?"
        rf"(?:\s*[，,]\s*(?P<city_post>{_V2_CITY}))?\s*[，,]?{_V2_END}"
    ),
    # 未出版之碩士論文，某大學某所，台北市。 (also 出版之… with a dropped 未)
    re.compile(
        rf"^{_V2_UNPUBLISHED}{_V2_DEGREE}\s*[，,]\s*(?P<venue>{_V2_VENUE})"
        rf"(?:\s*[，,]\s*(?P<city_post>{_V2_CITY}))?{_V2_END}"
    ),
    # 未出版碩士論文，新北市：某大學。 / 碩士論文。臺北市：某大學某所。
    re.compile(
        rf"^{_V2_UNPUBLISHED}{_V2_DEGREE}\s*[，,。．]\s*(?P<city_pre>{_V2_CITY}?)"
        rf"\s*[：:]\s*(?P<venue>{_V2_VENUE}){_V2_END}"
    ),
    # （未出版之碩士論文）。某大學某所，臺北市。
    re.compile(
        rf"^(?P<open>[（(［〔\[﹝])\s*{_V2_UNPUBLISHED}{_V2_DEGREE}\s*"
        rf"(?P<close>[）)］〕\]﹞])\s*[。．.，,]?\s*(?P<venue>{_V2_VENUE})"
        rf"(?:\s*[，,]\s*(?P<city_post>{_V2_CITY}))?{_V2_END}"
    ),
    # ﹝碩士論文。某大學﹞ / 〔碩士論文，某大學，臺北市〕
    re.compile(
        rf"^(?P<open>[（(［〔\[﹝])\s*{_V2_UNPUBLISHED}{_V2_DEGREE}\s*[，,。．.]\s*"
        rf"(?P<venue>{_V2_BRACKETED_VENUE})(?:\s*[，,]\s*(?P<city_post>{_V2_CITY}))?"
        rf"\s*(?P<close>[）)］〕\]﹞]){_V2_END}"
    ),
)
_V2_BRACKET_PAIRS = {
    **_ALL_BRACKET_PAIRS,
    "《": "》",
    "〈": "〉",
    "「": "」",
    "『": "』",
    "【": "】",
}
_V2_CJK_GAP = re.compile(r"(?<=[一-鿿])\s+(?=[一-鿿])")
_VENUE_TRAILER = re.compile(r"\s*[，,]\s*([^，,]+?)\s*[。．.]?\s*$")
_VENUE_CITY_PREFIX = re.compile(rf"^(?:{_V2_TW_CITY.pattern})\s*[：:]\s*")
_VENUE_LEFTOVER = re.compile(r"[，,。．；;：:]|未出版|論文|https?://", re.IGNORECASE)
_VENUE_LABEL = re.compile(r"(?:發布|發表)地點")
_VENUE_UNIT_END = re.compile(
    r"(?:学系|系|研究所|所|学位学程|学程|专班|组|中心|学院)"
    r"(?:在职进修硕士班|硕士在职班|硕士班|博士班)?$"
)
_VENUE_PROGRAM_PAREN = re.compile(r"\s*[（(][^（）()]+[）)]\s*$")


@dataclass(frozen=True)
class ParsedCitation:
    """Structured fields extracted from one raw bibliography entry."""

    authors: list[str]
    title: str
    year: int
    venue: str
    source_type: str
    parse_ok: bool
    parse_notes: list[str]
    doi: str | None = None

    def to_dict(self) -> dict:
        value = {
            "authors": list(self.authors),
            "title": self.title,
            "year": self.year,
            "venue": self.venue,
            "source_type": self.source_type,
            "parse_ok": self.parse_ok,
            "parse_notes": list(self.parse_notes),
        }
        if self.doi is not None:
            value["doi"] = self.doi
        return value


def _failure(source_type: str, note: str, *, doi: str | None = None) -> ParsedCitation:
    return ParsedCitation([], "", 0, "", source_type, False, [note], doi)


def _year(value: str) -> int | None:
    digits = re.search(r"\d{2,4}", value)
    if digits is None:
        return None
    return to_ad_year(digits.group())


def _authors(value: str) -> list[str]:
    return [
        _V2_CJK_GAP.sub("", part.strip())
        for part in value.split("、")
        if part.strip()
    ]


def _english_authors(value: str) -> list[str]:
    # Ampersand/"and" are reliable APA author boundaries; commas also occur
    # inside one inverted personal name and are therefore left intact.
    parts = re.split(r"\s*,?\s+(?:&|and)\s+", value, flags=re.IGNORECASE)
    return [part.strip().rstrip(",") for part in parts if part.strip()]


def _venue(value: str) -> str:
    return value.strip().rstrip("。．.").strip()


def _balanced_brackets(value: str) -> bool:
    stack: list[str] = []
    for char in value:
        if char in _OPEN_BRACKETS:
            stack.append(_ALL_BRACKET_PAIRS[char])
        elif char in _CLOSE_BRACKETS:
            if not stack or stack.pop() != char:
                return False
    return not stack


def _valid_fields(authors: list[str], title: str, year: int | None, venue: str) -> bool:
    return bool(
        authors
        and title
        and year is not None
        and 1900 <= year <= 2100
        and venue
        and _balanced_brackets(venue)
    )


def parse_zh_thesis(raw: str) -> ParsedCitation:
    """Parse one Chinese thesis citation using the declared grammars."""

    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    text = strip_retrieved_url_trailer(raw.strip())
    validation_text = _V2_TRAILING_NOISE.sub(
        "", _V2_ENUMERATOR.sub("", text, count=1)
    ).strip()
    note = _global_zh_failure(validation_text)
    if note:
        return _failure("zh_thesis", note)
    for pattern, grammar in (
        (_BARE_BRACKETED, "bare_bracketed"),
        (_INLINE_DEGREE, "inline_degree"),
        (_BRACKETED, "bracketed"),
        (_APA5, "apa5"),
        (_APA6, "apa6"),
        (_BOOK_STYLE, "book_style"),
        (_ABBREVIATED, "abbreviated"),
    ):
        match = pattern.fullmatch(text)
        if match is None:
            continue
        if grammar in {"bare_bracketed", "inline_degree", "bracketed"}:
            opening, closing = match.group("open"), match.group("close")
            if _BRACKET_PAIRS[opening] != closing:
                return _failure("zh_thesis", "mismatched_thesis_brackets")
        if grammar == "book_style":
            year_open = match.group("year_open")
            year_close = match.group("year_close")
            if (year_open in "（(" and not year_close) or (
                year_open in "，," and year_close
            ):
                return _failure("zh_thesis", "mismatched_year_brackets")
            title_pairs = {"《": "》", "〈": "〉"}
            if title_pairs[match.group("title_open")] != match.group("title_close"):
                return _failure("zh_thesis", "mismatched_title_brackets")
        authors = _authors(match.group("authors"))
        title = match.group("title").strip()
        year = _year(match.group("year"))
        venue = _venue(match.group("venue"))
        groups = match.groupdict()
        cities = tuple(groups.get(key) for key in ("city", "city_before", "city_after"))
        note, fields = _finish_zh_fields(authors, title, year, venue, cities)
        if note:
            return _failure("zh_thesis", note)
        authors, title, year, venue = fields
        return ParsedCitation(authors, title, year, venue, "zh_thesis", True, [])
    return _parse_zh_thesis_v2(text)


def _finish_venue(venue: str, cities: tuple[str | None, ...]) -> tuple[str, str]:
    """Shared venue post-processing for every zh_thesis grammar.

    Strips noise, a Taiwan city prefix/trailer and ``，未出版``; anything else
    left beside the school text fails.  Returns ``(note, venue)``, note empty
    when the venue is accepted.
    """

    for city in cities:
        if (
            city is not None
            and not _VENUE_LABEL.fullmatch(city.strip())
            and not _V2_TW_CITY.fullmatch(city.strip())
        ):
            return "unrecognized_city", ""
    venue = _V2_TRAILING_NOISE.sub("", venue).strip()
    while (trailer := _VENUE_TRAILER.search(venue)) is not None:
        item = trailer.group(1)
        if item != "未出版" and not _V2_TW_CITY.fullmatch(item):
            break
        venue = venue[: trailer.start()]
    venue = _V2_CJK_GAP.sub("", _venue(_VENUE_CITY_PREFIX.sub("", venue)))
    if _VENUE_LEFTOVER.search(venue):
        return "venue_trailing_content", ""
    if _V2_JOURNAL_VENUE.search(venue):
        return "journal_signal", ""
    school = split_school(_VENUE_PROGRAM_PAREN.sub("", venue))
    if school is None:
        return "venue_unknown_school", ""
    _, remainder = school
    if remainder and _VENUE_UNIT_END.search(remainder) is None:
        return "venue_trailing_content", ""
    return "", venue


def _finish_zh_fields(
    authors: list[str],
    title: str,
    year: int | None,
    venue: str,
    cities: tuple[str | None, ...],
) -> tuple[str, tuple | None]:
    """Apply the shared post-grammar checks to one Chinese thesis reading."""

    title = title.strip()
    if len(title) < 4:
        return "title_too_short", None
    if not _valid_fields(authors, title, year, venue):
        return "invalid_parsed_fields", None
    note, venue = _finish_venue(venue, cities)
    if note:
        return note, None
    return "", (authors, title, year, venue)


def _v2_balanced(value: str) -> bool:
    closers = set(_V2_BRACKET_PAIRS.values())
    stack: list[str] = []
    for char in value:
        if char in _V2_BRACKET_PAIRS:
            stack.append(_V2_BRACKET_PAIRS[char])
        elif char in closers:
            if not stack or stack.pop() != char:
                return False
    return not stack


def _global_zh_failure(text: str) -> str:
    """Return the grammar-independent failure code for a thesis citation."""

    if len(_V2_YEAR_PAREN.findall(text)) > 1:
        return "multiple_year_parens"
    if len(_V2_DEGREE_MARK.findall(text)) > 1:
        return "multiple_degree_marks"
    if _V2_JOURNAL.search(text):
        return "journal_signal"
    if not _v2_balanced(text):
        return "unbalanced_brackets"
    return ""


def _v2_reading(
    authors_text: str, year_text: str, title: str, match: re.Match[str]
) -> tuple[str, tuple | None]:
    """Validate one grammar reading; return ``(note, fields)``, note empty if valid."""

    groups = match.groupdict()
    title = title.strip()
    if "未出版" in title:
        return "invalid_parsed_fields", None
    authors = _authors(authors_text)
    year = _year(year_text)
    note, fields = _finish_zh_fields(
        authors,
        title,
        year,
        groups["venue"],
        (groups.get("city_pre"), groups.get("city_post")),
    )
    if note:
        return note, None
    authors, title, year, venue = fields
    return "", (tuple(authors), title, year, venue)


def _parse_zh_thesis_v2(text: str) -> ParsedCitation:
    """Parse the v2 thesis grammars; any doubt fails closed with a specific note."""

    text = _V2_TRAILING_NOISE.sub("", _V2_ENUMERATOR.sub("", text, count=1)).strip()
    prefix = _V2_PREFIX.fullmatch(text)
    if prefix is None:
        return _failure("zh_thesis", "unrecognized_zh_thesis_grammar")
    rest = prefix.group("rest")

    def readings(pairs: list[tuple[str, str]]) -> set[tuple[str, tuple | None]]:
        found = set()
        for title, tail in pairs:
            for pattern in _V2_TAILS:
                match = pattern.fullmatch(tail)
                if match is not None:
                    found.add(
                        _v2_reading(prefix.group("authors"), prefix.group("year"), title, match)
                    )
        return found

    book = _V2_BOOK_TITLE.fullmatch(rest)
    found = readings([(book.group("title"), book.group("tail"))]) if book else set()
    if not found:
        if not prefix.group("sep"):
            # An unbracketed title glued to the year paren is how truncated
            # titles (lost head line plus its 。) look, so it never parses.
            if rest.startswith(("《", "〈")):
                return _failure("zh_thesis", "unrecognized_zh_thesis_grammar")
            return _failure("zh_thesis", "missing_year_separator")
        pairs = []
        for pattern in (_V2_TITLE_BEFORE_BRACKET, _V2_TITLE_SENTENCE):
            match = pattern.fullmatch(rest)
            if match is not None:
                pairs.append((match.group("title"), match.group("tail")))
        found = readings(pairs)
    if not found:
        return _failure("zh_thesis", "unrecognized_zh_thesis_grammar")
    if len(found) > 1:
        return _failure("zh_thesis", "ambiguous_grammar")
    note, fields = found.pop()
    if note:
        return _failure("zh_thesis", note)
    authors, title, year, venue = fields
    return ParsedCitation(list(authors), title, year, venue, "zh_thesis", True, [])


def parse_en_doi(raw: str) -> ParsedCitation:
    """Parse the core fields of a simple English citation carrying a DOI."""

    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    text = raw.strip()
    doi = extract_doi(text)
    intro = _DOI_INTRO.search(text)
    if doi is None or intro is None:
        return _failure("en_doi", "missing_doi", doi=doi)
    match = _EN_DOI.fullmatch(text[: intro.start()].rstrip())
    if match is None:
        return _failure("en_doi", "unrecognized_en_doi_grammar", doi=doi)
    authors = _english_authors(match.group("authors"))
    title = match.group("title").strip()
    year = _year(match.group("year"))
    venue = _venue(match.group("venue"))
    if not _valid_fields(authors, title, year, venue):
        return _failure("en_doi", "invalid_parsed_fields", doi=doi)
    return ParsedCitation(authors, title, year, venue, "en_doi", True, [], doi)


def _entry_values(
    entry: object, source_type: str | None
) -> tuple[str, str]:
    if isinstance(entry, str):
        return entry, source_type or "zh_thesis"
    if isinstance(entry, Mapping):
        raw = entry.get("raw")
        inferred = entry.get("class") or entry.get("source_type")
    else:
        raw = getattr(entry, "raw", None)
        inferred = getattr(entry, "cls", None) or getattr(entry, "source_type", None)
    if not isinstance(raw, str):
        raise TypeError("entry must provide a string raw field")
    resolved = source_type or inferred
    if not isinstance(resolved, str) or not resolved:
        resolved = "zh_thesis"
    return raw, resolved


def parse_citation(
    entry: object, source_type: str | None = None
) -> ParsedCitation:
    """Parse a ``RefEntry``, mapping, or raw citation string."""

    raw, resolved_type = _entry_values(entry, source_type)
    if resolved_type == "zh_thesis":
        return parse_zh_thesis(raw)
    if resolved_type == "en_doi":
        return parse_en_doi(raw)
    return _failure(resolved_type, "unsupported_source_type")


def parse(entry: object, source_type: str | None = None) -> ParsedCitation:
    """Short alias for:func:`parse_citation`."""

    return parse_citation(entry, source_type)


def parse_jsonl(path: Path, output: TextIO) -> int:
    """Write input JSON objects with parsed fields added; return row count."""

    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path")
    records: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        records.append(record)

    previous_doc_id: object = object()
    previous_authors: list[str] | None = None
    for record in records:
        augmented = dict(record)
        parsed = parse_citation(record)
        doc_id = record.get("doc_id")
        same_document = doc_id == previous_doc_id
        if parsed.parse_ok and parsed.authors and all(
            re.fullmatch(r"─{2,3}", author) for author in parsed.authors
        ):
            if same_document and previous_authors:
                parsed = replace(parsed, authors=list(previous_authors))
            else:
                parsed = _failure(parsed.source_type, "unresolved_ditto_author")
        augmented.update(parsed.to_dict())
        output.write(json.dumps(augmented, ensure_ascii=False, separators=(",", ":")) + "\n")
        previous_doc_id = doc_id
        previous_authors = list(parsed.authors) if parsed.parse_ok else None
    return len(records)


__all__ = [
    "ParsedCitation",
    "parse",
    "parse_citation",
    "parse_en_doi",
    "parse_jsonl",
    "parse_zh_thesis",
]
