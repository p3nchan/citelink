"""Extract raw bibliography entries from text-layer thesis PDFs.

The extractor deliberately preserves citation strings.  It only removes PDF
layout whitespace while joining continuation lines; field-level citation
parsing belongs to a later pipeline stage.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata


LOGGER = logging.getLogger(__name__)

DATA_ROOT = Path(
    os.environ.get("CITELINK_DATA", "./data")
)

HEADING = re.compile(
    r"^\s*(?:第?[\d一二三四五六七八九十壹貳參肆伍陸柒捌玖拾]+"
    r"[章、.\s]*)?(參考文獻|參考書目|引用文獻|引用書目|參考資料|References?|"
    r"Bibliography|REFERENCES|BIBLIOGRAPHY|Works Cited)\s*$",
    re.UNICODE,
)
SUBHEADING = re.compile(
    r"^\s*(?:[一二三四五六七八九十\d]+[、.\s]*)?"
    r"(中文文獻|英文文獻|外文文獻|中文部分|英文部分|外文部分|"
    r"中文參考文獻|英文參考文獻|中文|英文|外文|Chinese|English)"
    r"\s*[:：]?\s*$",
    re.UNICODE,
)
FURNITURE = re.compile(
    r"^\s*(?:\d{1,3}|[ivxlcdmIVXLCDM]{1,6}|doi:\s*10\.\d{4,9}/\S+)\s*$",
    re.UNICODE,
)
APPENDIX = re.compile(
    r"^\s*(?:第?[\d一二三四五六七八九十壹貳參肆伍陸柒捌玖拾]+"
    r"[章、.\s]*)?(附錄|附件|Appendix|APPENDIX|Appendices)",
    re.UNICODE,
)
ENTRY_START = re.compile(
    r"(?:^[一-鿿][^（(]{0,60}(?:[（(][^）)]{0,6}[）)]\s*)?"
    r"[（(]\s*(?:民國?\s*)?(?:\d{2,4}[a-z]?|無日期)"
    r"(?:[，,]?\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?|"
    r"\s*年[^）)]{0,12})?\s*[）)])"
    r"|(?:^[“\"']?[A-Z][^()\n]{0,160}"
    r"(?:\((?:Eds?\.|Trans\.|Comps?\.)\)\.?\s*)?"
    r"\(\s*(?:\d{4}[a-z]?|n\.d\.)"
    r"(?:,\s*[A-Za-z]+\.?\s*\d{0,2})?\s*\))"
    r"|(?:^\[?\d{1,3}[\].、]\s+\S)"
    r"|(?:^[一-鿿][^，,\n]{0,30}[，,]\s*(?:民國?\s*)?\d{2,4}[a-z]?\s*[，,])",
    re.UNICODE,
)
DOI = re.compile(r"10\.\d{4,9}/[^\s\"'<>]+", re.UNICODE)
_THESIS_LABEL = (
    r"(?:未出版之?[碩博]士(?:學位)?論文|"
    r"[碩博]士(?:學位)?論文|學位論文|碩士在職專班)"
)
THESIS_MARK = re.compile(
    rf"(?:[［〔\[(（]\s*{_THESIS_LABEL}\s*[］〕\])）])|"
    rf"(?:[。．]\s*[^。．，,\n]*?{_THESIS_LABEL}\s*[，,。．])",
    re.UNICODE,
)
JOURNAL_ZH = re.compile(
    r"(?:[，,]\s*\d{1,4}\s*(?:[（(]\s*[\dA-Za-z\-]{1,6}\s*[）)])?"
    r"\s*[，,]\s*\d{1,4}(?:\s*[–\-—~]\s*\d{1,4})?\s*[。．]?)"
    r"|(?:[，,]\s*\d{1,4}\s*[（(]\s*\d{1,3}\s*[）)])"
    r"|(?:(?:學報|學刊|期刊|季刊|月刊|館訊|通訊|研究|評論|集刊|論叢|雜誌|Journal)"
    r"\s*[，,]\s*(?:[（(]\s*)?\d)",
    re.UNICODE,
)

_YEAR = re.compile(r"[（(]\s*(?:民國?\s*)?(\d{2,4})[a-z]?", re.UNICODE)
_URL = re.compile(r"https?://\S+", re.UNICODE | re.IGNORECASE)
_RETRIEVED_URL_TRAILER = re.compile(
    r"\s*取自\s*https?://\S+\s*$", re.UNICODE | re.IGNORECASE
)
_MID_ENTRY_DITTO = re.compile(
    r"(?<=[。．.])\s*(?=─{2,3}\s*(?:[（(]|[,，]))", re.UNICODE
)
_DITTO_START = re.compile(r"^─{2,3}\s*(?:[（(]|[,，])", re.UNICODE)
_SENTENCE_END = re.compile(r"[。．.]\s*$", re.UNICODE)
_CJK = re.compile(r"[一-鿿]")
_LATIN = re.compile(r"[A-Za-z]")
_KANA = re.compile(r"[぀-ヿ]")
_CJK_JOIN_END = re.compile(r"[一-鿿，。；：、）」》］〕]$")
_CJK_JOIN_START = re.compile(r"^[一-鿿]")
_CLASS_ORDER = (
    "zh_thesis",
    "zh_journal",
    "zh_other",
    "en_doi",
    "en_other",
    "unknown",
)


class ExtractError(Exception):
    """A PDF conversion failure with a stable machine-readable reason."""

    def __init__(self, reason: str, detail: str | None = None) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail or reason)


@dataclass(frozen=True)
class RefEntry:
    doc_id: str
    idx: int
    raw: str
    cls: str
    script: str
    lang_block: str | None
    doi: str | None
    year_hint: int | None
    page_start: int
    page_end: int
    line_start: int
    line_end: int
    start_ok: bool
    n_lines: int

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "idx": self.idx,
            "raw": self.raw,
            "class": self.cls,
            "script": self.script,
            "lang_block": self.lang_block,
            "doi": self.doi,
            "year_hint": self.year_hint,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "start_ok": self.start_ok,
            "n_lines": self.n_lines,
        }


@dataclass
class ExtractResult:
    doc_id: str
    status: str
    entries: list[RefEntry]
    summary: dict


@dataclass(frozen=True)
class _SourceLine:
    text: str
    source_index: int
    indent: int
    page: int
    lang_block: str | None


def _to_ad_year(value: int | str | None) -> int | None:
    """Small local normalizer bridge."""

    try:
        from .normalize import to_ad_year
    except (ImportError, ModuleNotFoundError):
        to_ad_year = None

    if to_ad_year is not None:
        return to_ad_year(value)
    if value is None:
        return None
    match = re.search(r"\d{2,4}", str(value))
    if match is None:
        return None
    year = int(match.group())
    if year < 200:
        return year + 1911
    if 1000 <= year <= 9999:
        return year
    return None


def _clean_line(line: str) -> str:
    return unicodedata.normalize("NFC", line.replace("\f", ""))


def _page_numbers(lines: list[str]) -> list[int]:
    page = 1
    pages: list[int] = []
    for line in lines:
        page += line.count("\f")
        pages.append(page)
    return pages


def _section_start_page(lines: list[str], start: int) -> int:
    """Page of a heading immediately before *start*.

    Poppler places the form-feed which opens the bibliography on the heading
    line itself.  The corpus convention numbers that heading from form-feeds
    completed before the line, then advances on later section form-feeds.
    """

    heading_index = max(0, start - 1)
    return 1 + sum(line.count("\f") for line in lines[:heading_index])


def pdf_to_text(pdf: Path, txt: Path | None = None) -> str:
    """Convert *pdf* with Poppler's layout-preserving text extractor."""

    if not isinstance(pdf, Path):
        raise TypeError("pdf must be a pathlib.Path")
    if txt is not None and not isinstance(txt, Path):
        raise TypeError("txt must be a pathlib.Path or None")
    if not pdf.is_file():
        raise ExtractError("not_found", f"PDF not found: {pdf}")

    owns_output = txt is None
    output_path: Path
    if owns_output:
        handle = tempfile.NamedTemporaryFile(prefix="citelink-", suffix=".txt", delete=False)
        handle.close()
        output_path = Path(handle.name)
    else:
        output_path = txt

    try:
        try:
            completed = subprocess.run(
                ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), str(output_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ExtractError("pdftotext_failed", str(exc)) from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip() or f"pdftotext exited {completed.returncode}"
            raise ExtractError("pdftotext_failed", detail)
        try:
            return output_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ExtractError("pdftotext_failed", str(exc)) from exc
    finally:
        if owns_output:
            try:
                output_path.unlink()
            except FileNotFoundError:
                pass


def find_section(lines: list[str]) -> tuple[int, int, str] | None:
    """Return the last qualified bibliography section in *lines*."""

    if not isinstance(lines, list) or any(not isinstance(line, str) for line in lines):
        raise TypeError("lines must be a list of strings")

    candidates: list[tuple[int, str]] = []
    for index, raw_line in enumerate(lines):
        match = HEADING.match(_clean_line(raw_line))
        if match is None:
            continue
        inspected = 0
        starts = 0
        for following in lines[index + 1 :]:
            text = _clean_line(following)
            if not text.strip() or FURNITURE.match(text):
                continue
            inspected += 1
            if ENTRY_START.match(text.strip()):
                starts += 1
            if inspected >= 40:
                break
        if starts >= 5:
            candidates.append((index, match.group(1)))

    if not candidates:
        return None
    heading_index, heading = candidates[-1]
    end = len(lines)
    for index in range(heading_index + 1, len(lines)):
        text = _clean_line(lines[index])
        if len(text.strip()) <= 40 and APPENDIX.match(text):
            end = index
            break
    return heading_index + 1, end, heading


def _prepared_section(
    lines: list[str], start: int, end: int
) -> tuple[list[_SourceLine], list[int]]:
    pages = _page_numbers(lines)
    prepared: list[_SourceLine] = []
    lang_block: str | None = None
    section_page = _section_start_page(lines, start)
    for index in range(start, end):
        section_page += lines[index].count("\f")
        line = _clean_line(lines[index])
        if not line.strip() or FURNITURE.match(line):
            continue
        subheading = SUBHEADING.match(line)
        if subheading is not None:
            label = subheading.group(1)
            lang_block = "zh" if label.startswith(("中", "Chinese")) else "en"
            continue
        indent = len(line) - len(line.lstrip(" "))
        text = re.sub(r"\s+", " ", line.strip())
        prepared.append(_SourceLine(text, index, indent, section_page, lang_block))
    return prepared, pages


def _join_text(accumulated: str, continuation: str) -> str:
    if not accumulated:
        return continuation
    # URL-only continuation lines are printed as part of the preceding sentence
    # in the source bibliography and the acceptance corpus preserves that form.
    if accumulated.endswith("-") or continuation.startswith(("http://", "https://")):
        return accumulated + continuation
    if _CJK_JOIN_END.search(accumulated) and _CJK_JOIN_START.match(continuation):
        return accumulated + continuation
    return accumulated + " " + continuation


def _assemble_indent(prepared: list[_SourceLine], base: int) -> list[list[_SourceLine]]:
    groups: list[list[_SourceLine]] = []
    for line in prepared:
        if not groups or line.indent <= base + 1:
            groups.append([line])
        else:
            groups[-1].append(line)
    return groups


def _assemble_pattern(prepared: list[_SourceLine]) -> list[list[_SourceLine]]:
    groups: list[list[_SourceLine]] = []
    for line in prepared:
        if ENTRY_START.match(line.text) or not groups:
            groups.append([line])
        else:
            groups[-1].append(line)
    return groups


def _split_merged_ditto_groups(
    groups: list[list[_SourceLine]],
) -> list[list[_SourceLine]]:
    """Split ditto-author entries joined to a preceding finished sentence."""

    split_groups: list[list[_SourceLine]] = []
    for group in groups:
        current: list[_SourceLine] = []
        for line in group:
            parts = [part for part in _MID_ENTRY_DITTO.split(line.text) if part]
            for part in parts:
                if (
                    current
                    and _DITTO_START.match(part)
                    and _SENTENCE_END.search(current[-1].text)
                ):
                    split_groups.append(current)
                    current = []
                current.append(
                    _SourceLine(
                        part,
                        line.source_index,
                        line.indent,
                        line.page,
                        line.lang_block,
                    )
                )
        if current:
            split_groups.append(current)
    return split_groups


def strip_retrieved_url_trailer(raw: str) -> str:
    """Remove a terminal ``取自 http(s)://...`` retrieval clause."""

    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    return _RETRIEVED_URL_TRAILER.sub("", raw).rstrip()


def _groups_to_entries(
    groups: list[list[_SourceLine]], doc_id: str
) -> list[RefEntry]:
    entries: list[RefEntry] = []
    for index, group in enumerate(groups, start=1):
        raw = ""
        for line in group:
            raw = _join_text(raw, line.text)
        original_doi = extract_doi(raw)
        raw = strip_retrieved_url_trailer(raw)
        cls, script, doi, year_hint = classify(raw)
        doi = doi or original_doi
        entries.append(
            RefEntry(
                doc_id=doc_id,
                idx=index,
                raw=raw.strip(),
                cls=cls,
                script=script,
                lang_block=group[0].lang_block,
                doi=doi,
                year_hint=year_hint,
                page_start=group[0].page,
                page_end=group[-1].page,
                line_start=group[0].source_index,
                line_end=group[-1].source_index,
                start_ok=ENTRY_START.match(group[0].text) is not None,
                n_lines=len(group),
            )
        )
    return entries


def _split_entries_with_strategy(
    lines: list[str], start: int, end: int, doc_id: str
) -> tuple[list[RefEntry], str]:
    if not isinstance(lines, list) or any(not isinstance(line, str) for line in lines):
        raise TypeError("lines must be a list of strings")
    if not isinstance(start, int) or not isinstance(end, int):
        raise TypeError("start and end must be integers")
    if not 0 <= start <= end <= len(lines):
        raise ValueError("section bounds are outside lines")
    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("doc_id must be a non-empty string")

    prepared, _ = _prepared_section(lines, start, end)
    if not prepared:
        return [], "indent"
    indent_counts = Counter(line.indent for line in prepared)
    greatest_count = max(indent_counts.values())
    base = min(indent for indent, count in indent_counts.items() if count == greatest_count)

    strategy = "indent"
    if base <= 8:
        groups = _assemble_indent(prepared, base)
        entries = _groups_to_entries(groups, doc_id)
        start_rate = sum(entry.start_ok for entry in entries) / len(entries)
    else:
        entries = []
        start_rate = 0.0
    if base > 8 or start_rate < 0.60:
        strategy = "pattern"
        groups = _assemble_pattern(prepared)
    groups = _split_merged_ditto_groups(groups)
    entries = _groups_to_entries(groups, doc_id)
    return entries, strategy


def split_entries(
    lines: list[str], start: int, end: int, doc_id: str
) -> list[RefEntry]:
    entries, _ = _split_entries_with_strategy(lines, start, end, doc_id)
    return entries


def extract_doi(text: str) -> str | None:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    match = DOI.search(text)
    if match is None:
        return None
    doi = match.group(0).rstrip(".,;:。，；：")
    while doi.endswith((")", "）")):
        if doi.endswith(")") and doi.count(")") > doi.count("("):
            doi = doi[:-1]
        elif doi.endswith("）") and doi.count("）") > doi.count("（"):
            doi = doi[:-1]
        else:
            break
    return doi


def _year_hint(raw: str) -> int | None:
    match = _YEAR.search(raw)
    if match is None:
        return None
    digits = match.group(1)
    year = _to_ad_year(digits) if len(digits) <= 3 else int(digits)
    if year is None or not 1900 <= year <= 2100:
        return None
    return year


def classify(raw: str) -> tuple[str, str, str | None, int | None]:
    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    doi = extract_doi(raw)
    year = _year_hint(raw)
    without_urls = _URL.sub("", raw)
    without_identifiers = DOI.sub("", without_urls)
    n_cjk = len(_CJK.findall(without_identifiers))
    n_lat = len(_LATIN.findall(without_identifiers))
    n_kana = len(_KANA.findall(without_identifiers))

    if len(raw) < 15 or n_cjk + n_lat == 0:
        return "unknown", "other", doi, year
    if n_kana > 0:
        return "unknown", "kana", doi, year
    if n_cjk / (n_cjk + n_lat) >= 0.3:
        if THESIS_MARK.search(raw):
            cls = "zh_thesis"
        elif JOURNAL_ZH.search(raw):
            cls = "zh_journal"
        else:
            cls = "zh_other"
        return cls, "cjk", doi, year
    if doi is not None:
        return "en_doi", "latin", doi, year
    return "en_other", "latin", doi, year


def _pdftotext_version() -> str | None:
    try:
        completed = subprocess.run(
            ["pdftotext", "-v"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = (completed.stderr or completed.stdout).splitlines()
    if not output:
        return None
    match = re.search(r"version\s+([^\s]+)", output[0])
    return match.group(1) if match else output[0].strip()


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(content)
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def _write_result(out_dir: Path, result: ExtractResult) -> None:
    refs_path = out_dir / f"{result.doc_id}.refs.jsonl"
    summary_path = out_dir / f"{result.doc_id}.summary.json"
    refs = "".join(
        json.dumps(entry.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        for entry in result.entries
    )
    summary = json.dumps(
        result.summary, ensure_ascii=False, separators=(",", ":")
    ) + "\n"
    _atomic_write(refs_path, refs)
    _atomic_write(summary_path, summary)


def _summary(
    *,
    doc_id: str,
    status: str,
    pdf: Path,
    entries: list[RefEntry],
    heading: str | None = None,
    heading_line: int | None = None,
    section_page_start: int | None = None,
    section_page_end: int | None = None,
    section_end_reason: str | None = None,
    strategy: str | None = None,
    warnings: list[str] | None = None,
    error: str | None = None,
    error_detail: str | None = None,
) -> dict:
    counts = Counter(entry.cls for entry in entries)
    result = {
        "doc_id": doc_id,
        "status": status,
        "pdf": str(pdf),
        "heading": heading,
        "heading_line": heading_line,
        "section_page_start": section_page_start,
        "section_page_end": section_page_end,
        "section_end_reason": section_end_reason,
        "n_entries": len(entries),
        "counts": {name: counts.get(name, 0) for name in _CLASS_ORDER},
        "n_eligible_zh_thesis_no_doi": sum(
            entry.cls == "zh_thesis" and entry.doi is None for entry in entries
        ),
        "n_start_not_ok": sum(not entry.start_ok for entry in entries),
        "n_short": sum(len(entry.raw) < 20 for entry in entries),
        "strategy": strategy,
        "warnings": warnings or [],
    }
    if error is not None:
        result["error"] = error
    if error_detail:
        result["error_detail"] = error_detail
    result["meta"] = {
        "pdftotext_version": _pdftotext_version(),
        "extracted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    return result


def extract(
    pdf: Path, doc_id: str, out_dir: Path | None = None
) -> ExtractResult:
    """Extract and write bibliography records, returning errors as data."""

    if not isinstance(pdf, Path):
        raise TypeError("pdf must be a pathlib.Path")
    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("doc_id must be a non-empty string")
    if Path(doc_id).name != doc_id:
        raise ValueError("doc_id must not contain path separators")
    if out_dir is not None and not isinstance(out_dir, Path):
        raise TypeError("out_dir must be a pathlib.Path or None")
    destination = out_dir if out_dir is not None else DATA_ROOT / "extracted"

    try:
        text = unicodedata.normalize("NFC", pdf_to_text(pdf))
    except ExtractError as exc:
        LOGGER.error("%s: %s", exc.reason, exc.detail or exc.reason)
        summary = _summary(
            doc_id=doc_id,
            status="error",
            pdf=pdf,
            entries=[],
            error=exc.reason,
            error_detail=exc.detail,
        )
        result = ExtractResult(doc_id, "error", [], summary)
        try:
            _write_result(destination, result)
        except OSError as write_error:
            LOGGER.error("could not write extractor error result: %s", write_error)
        return result
    except Exception as exc:
        LOGGER.error("pdftotext_failed: %s", exc)
        summary = _summary(
            doc_id=doc_id,
            status="error",
            pdf=pdf,
            entries=[],
            error="pdftotext_failed",
            error_detail=str(exc),
        )
        result = ExtractResult(doc_id, "error", [], summary)
        try:
            _write_result(destination, result)
        except OSError as write_error:
            LOGGER.error("could not write extractor error result: %s", write_error)
        return result

    if len(re.findall(r"[一-鿿A-Za-z]", text)) < 500:
        summary = _summary(
            doc_id=doc_id,
            status="error",
            pdf=pdf,
            entries=[],
            error="no_text_layer",
        )
        result = ExtractResult(doc_id, "error", [], summary)
        _write_result(destination, result)
        return result

    lines = text.split("\n")
    located = find_section(lines)
    if located is None:
        summary = _summary(
            doc_id=doc_id,
            status="no_section",
            pdf=pdf,
            entries=[],
        )
        result = ExtractResult(doc_id, "no_section", [], summary)
        _write_result(destination, result)
        return result

    start, end, heading = located
    heading_line = start - 1
    pages = _page_numbers(lines)
    entries, strategy = _split_entries_with_strategy(lines, start, end, doc_id)
    end_reason = "appendix" if end < len(lines) else "eof"
    page_end = (
        max(entries[-1].page_end, pages[entries[-1].line_end])
        if entries
        else pages[max(start, end - 1)]
    )
    warnings = ["indent_start_rate_below_0.60"] if strategy == "pattern" else []
    summary = _summary(
        doc_id=doc_id,
        status="ok",
        pdf=pdf,
        entries=entries,
        heading=heading,
        heading_line=heading_line,
        section_page_start=_section_start_page(lines, start),
        section_page_end=page_end,
        section_end_reason=end_reason,
        strategy=strategy,
        warnings=warnings,
    )
    result = ExtractResult(doc_id, "ok", entries, summary)
    _write_result(destination, result)
    return result


__all__ = [
    "APPENDIX",
    "DOI",
    "ENTRY_START",
    "ExtractError",
    "ExtractResult",
    "FURNITURE",
    "HEADING",
    "JOURNAL_ZH",
    "RefEntry",
    "SUBHEADING",
    "THESIS_MARK",
    "classify",
    "extract",
    "extract_doi",
    "find_section",
    "pdf_to_text",
    "split_entries",
]
