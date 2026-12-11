"""H1a rendering: prompt files, render checks 1-5, re-render bookkeeping, recombination, loss report.

No LLM is called here: batches are written as prompt files and an external LLM
renderer returns JSON lines ``{"composite_id", "rendered"}`` that ``ingest_batch``
checks and logs.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .institutions import canon_school
from .normalize import norm_key, to_ad_year
from .parse import parse

PROMPT_TEMPLATE = """You are typesetting one entry for the reference list of a Taiwanese thesis.
The bibliography's existing entries look like this (copy their punctuation, bracket
types, ordering, degree wording, and year format exactly):

{style_examples}

Write ONE new entry for a {degree_word} thesis with exactly these field values:
- author: {author}
- year: {year}
- title: {title}
- institution: {school}{dept}

Rules:
1. Copy author, title and institution character for character. Do not add, remove,
   translate, abbreviate, or "correct" any character in them. Keep the school and the
   department adjacent, in that order.
2. Write the year in the examples' calendar (AD such as 2016, or 民國 such as 民105).
3. You may add only: the degree phrase the examples use (e.g. 未出版之碩士論文,
   碩士論文), the city if the examples print one (the institution's city, e.g. 臺北市),
   and punctuation.
4. If the examples are not thesis entries or there are none, use this form with the
   examples' punctuation: 作者（年）。題名〔未出版之碩士論文〕。學校系所。
5. No subtitle, page numbers, second author, URL, DOI, or notes.
6. Output the entry only: one line, nothing else.
"""
PROMPT_SHA256 = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()
NO_EXAMPLES = "(no examples available)"
FALLBACK_LINE = "作者（年）。題名〔未出版之碩士論文〕。學校系所。"

ALLOWED_PHRASES: tuple[str, ...] = (
    "未出版之碩士論文", "未出版之博士論文", "未出版碩士論文", "未出版博士論文",
    "碩士學位論文", "博士學位論文", "碩士論文", "博士論文", "學位論文", "未出版", "碩士", "博士",
)
_CITY_NAMES = (
    "臺北", "臺中", "臺南", "臺東", "台北", "台中", "台南", "台東", "新北", "桃園", "高雄", "基隆",
    "新竹", "嘉義", "苗栗", "彰化", "南投", "雲林", "屏東", "宜蘭", "花蓮", "澎湖", "金門", "連江",
)
TAIWAN_CITIES: tuple[str, ...] = tuple(name + suffix for name in _CITY_NAMES for suffix in ("", "市", "縣", "巿"))

MAX_LENGTH = 200
BRACKETS = {"〔": "〕", "（": "）", "(": ")", "［": "］", "[": "]", "﹝": "﹞"}
_BRACKET_ORDER = tuple(BRACKETS)
DEFAULT_BRACKET = ("〔", "〕")
_THESIS_MARKER = re.compile(r"([〔（(［\[﹝])\s*(?:未?出版之?)?(?:[碩博]士(?:學位)?論文|博碩士論文|學位論文)")
_MIN_YEAR = re.compile(r"民國?\s*\d{2,3}")
_DIGITS = re.compile(r"\d+")
_FORBIDDEN_FORMAT = ("http", "doi", "www")
CHECKS = ("format", "preserve_title", "preserve_author", "preserve_venue", "preserve_year", "residual", "parse_ok")


# --- style ---------------------------------------------

def read_style_rows(data_root, doc_id: str, allowed: set[str], forbidden: set[str]) -> list[dict]:
    """A host's refs.jsonl rows; only hosts in host-order.json or dev/QA (never cal/test)."""

    doc_id = str(doc_id)
    if doc_id in forbidden:
        raise PermissionError(f"refusing to read H2 cal/test document {doc_id}")
    if doc_id not in allowed:
        raise PermissionError(f"{doc_id} is not a host in host-order.json or a dev/QA host")
    path = Path(data_root) / "extracted" / f"{doc_id}.refs.jsonl"
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def style_examples(refs_rows, n=5) -> list[dict]:
    """zh_thesis rows first (any parse status), then other cjk rows; idx order; up to n."""

    rows = sorted(refs_rows, key=lambda r: r.get("idx", 0))
    first = [r for r in rows if r.get("class") == "zh_thesis"]
    rest = [r for r in rows if r.get("class") != "zh_thesis" and r.get("script") == "cjk"]
    return [{"idx": r.get("idx"), "raw": r["raw"]} for r in (first + rest)[:n]]


def host_style(refs_rows) -> dict:
    """{"bracket": (open, close), "calendar": "AD" | "民"} from the host's zh_thesis strings."""

    theses = [r["raw"] for r in refs_rows if r.get("class") == "zh_thesis" and isinstance(r.get("raw"), str)]
    counts: Counter = Counter()
    for raw in theses:
        match = _THESIS_MARKER.search(unicodedata.normalize("NFC", raw))
        if match:
            counts[match.group(1)] += 1
    if counts:
        opening = min(counts, key=lambda b: (-counts[b], _BRACKET_ORDER.index(b)))
        bracket = (opening, BRACKETS[opening])
    else:
        bracket = DEFAULT_BRACKET
    min_count = sum(1 for raw in theses if _MIN_YEAR.search(raw))
    calendar = "民" if theses and 2 * min_count >= len(theses) else "AD"
    return {"bracket": list(bracket), "calendar": calendar, "n_zh_thesis": len(theses)}


# --- prompts and batches ---------------------------------------

def build_prompt(selection, examples) -> str:
    values = selection["values"]
    lines = [f"{i}. {ex['raw'] if isinstance(ex, Mapping) else ex}" for i, ex in enumerate(examples, 1)]
    return PROMPT_TEMPLATE.format(
        style_examples="\n".join(lines) if lines else NO_EXAMPLES,
        degree_word=selection.get("degree") or "碩士",
        author=values["author"],
        year=values["year"],
        title=values["title"],
        school=values["school"],
        dept=values["dept"],
    )


def write_batches(selections, examples_by_host, out_dir, batch_size=20, attempt=1) -> list[Path]:
    """batch-NNN.json prompt files (one renderer call each); refuses to overwrite."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selections = list(selections)
    paths: list[Path] = []
    for number, start in enumerate(range(0, len(selections), batch_size), 1):
        chunk = selections[start : start + batch_size]
        batch_id = f"batch-{number:03d}" if attempt == 1 else f"rerender-{number:03d}"
        path = out / f"{batch_id}.json"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        items = []
        for s in chunk:
            examples = examples_by_host.get(str(s["host_doc_id"])) or []
            items.append({
                "composite_id": s["composite_id"],
                "host_doc_id": str(s["host_doc_id"]),
                "degree": s.get("degree"),
                "values": s["values"],
                "example_indices": [ex.get("idx") for ex in examples if isinstance(ex, Mapping)],
                "prompt": build_prompt(s, examples),
            })
        batch = {
            "schema": "citelink.h1a.render-batch/1",
            "batch_id": batch_id,
            "attempt": attempt,
            "prompt_sha256": PROMPT_SHA256,
            "response_format": 'JSON lines {"composite_id": ..., "rendered": ...}',
            "items": items,
        }
        path.write_text(json.dumps(batch, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


# --- checks ------------------------------------------------------

def _title_span(text: str, key: str) -> tuple[int, int] | None:
    """First (earliest start, then shortest) substring of ``text`` whose norm_key equals ``key``."""

    if not key:
        return None
    for i in range(len(text)):
        head = norm_key(text[i])
        if not head or not key.startswith(head):
            continue
        for j in range(i + 1, len(text) + 1):
            k = norm_key(text[i:j])
            if k == key:
                return i, j
            if len(k) > len(key) or not key.startswith(k):
                break
    return None


def _year_runs(remainder: str) -> list[tuple[str, str, int | None]]:
    """(prefix 民國/民/'', digits, AD value) for every maximal digit run."""

    out = []
    for match in _DIGITS.finditer(remainder):
        before = remainder[: match.start()].rstrip()
        prefix = "民國" if before.endswith("民國") else "民" if before.endswith("民") else ""
        out.append((prefix, match.group(), to_ad_year(int(match.group()))))
    return out


def _year_check(values, rendered: str) -> tuple[bool, str | None]:
    """Check 3; returns (ok, printed year token '民105' / '2016' for check 4)."""

    text = unicodedata.normalize("NFKC", rendered)
    span = _title_span(text, norm_key(values["title"]))
    remainder = text if span is None else text[: span[0]] + " " + text[span[1] :]
    runs = _year_runs(remainder)
    hits = [(p, d) for p, d, ad in runs if ad == values["year"]]
    if len(hits) != 1:
        return False, None
    for prefix, digits, ad in runs:
        if (prefix, digits) == hits[0]:
            continue
        if len(digits) >= 2 and ad is not None and 1900 <= ad <= 2100 and ad != values["year"]:
            return False, None
    return True, hits[0][0] + hits[0][1]


def _residue(values, rendered: str, year_token: str) -> str:
    text = norm_key(rendered)
    keys = [norm_key(values["title"]), norm_key(values["author"]), norm_key(values["school"]),
            norm_key(values["dept"]), norm_key(year_token)]
    for key in sorted((k for k in keys if k), key=len, reverse=True):
        text = text.replace(key, "", 1)
    extras = {norm_key(p) for p in ALLOWED_PHRASES} | {norm_key(c) for c in TAIWAN_CITIES}
    for key in sorted((k for k in extras if k), key=len, reverse=True):
        text = text.replace(key, "")
    return text


def _parse_matches(values, rendered: str) -> bool:
    parsed = parse({"raw": rendered, "class": "zh_thesis", "doi": None})
    if not parsed.parse_ok:
        return False
    school = canon_school(values["school"])
    return (
        norm_key(parsed.title) == norm_key(values["title"])
        and [norm_key(a) for a in parsed.authors] == [norm_key(values["author"])]
        and parsed.year == values["year"]
        and school is not None
        and canon_school(parsed.venue) == school
    )


def standard_form(values, degree="碩士") -> str:
    """The prompt's fallback form (rule 4) with these values: 作者（年）。題名〔未出版之碩士論文〕。學校系所。"""

    return recombine(values, {"bracket": DEFAULT_BRACKET, "calendar": "AD"}, degree)


def check_render(values, rendered, degree="碩士") -> dict:
    """Checks 1-5 in order; the first failure is the reason.

    ``retry_useless`` is true iff the parser check fails and the standard fallback
    form of the same values fails it too (no rendering the prompt allows can pass).
    """

    result = {"ok": False, "reason": None, "retry_useless": False}
    if not isinstance(rendered, str):
        result["reason"] = "format"
        return result
    line = rendered.strip()
    lowered = line.casefold()
    if not line or "\n" in line or "\r" in line or len(line) > MAX_LENGTH or any(t in lowered for t in _FORBIDDEN_FORMAT):
        result["reason"] = "format"
        return result
    key = norm_key(line)
    if norm_key(values["title"]) not in key:
        result["reason"] = "preserve_title"
        return result
    if norm_key(values["author"]) not in key:
        result["reason"] = "preserve_author"
        return result
    if norm_key(values["school"]) + norm_key(values["dept"]) not in key:
        result["reason"] = "preserve_venue"
        return result
    ok, year_token = _year_check(values, line)
    if not ok:
        result["reason"] = "preserve_year"
        return result
    if _residue(values, line, year_token):
        result["reason"] = "residual"
        return result
    if not _parse_matches(values, line):
        result["reason"] = "parse_ok"
        result["retry_useless"] = not _parse_matches(values, standard_form(values, degree))
        return result
    result["ok"] = True
    return result


# --- ingest and re-render bookkeeping ---------------------

def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def ingest_batch(batch_path, response_path, log_path, *, model_id=None) -> list[dict]:
    """Check one batch's responses; append the batch log line; return one record per item."""

    batch = json.loads(Path(batch_path).read_text(encoding="utf-8"))
    raw_response = Path(response_path).read_text(encoding="utf-8")
    responses: dict[str, list] = defaultdict(list)
    n_malformed = 0
    for line in raw_response.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            n_malformed += 1
            continue
        if not isinstance(item, dict) or "composite_id" not in item:
            n_malformed += 1
            continue
        responses[str(item["composite_id"])].append(item.get("rendered"))
    expected = [item["composite_id"] for item in batch["items"]]
    records = []
    for item in batch["items"]:
        cid = item["composite_id"]
        got = responses.get(cid, [])
        rendered = got[0] if len(got) == 1 else None
        check = check_render(item["values"], rendered, item.get("degree") or "碩士")
        if len(got) != 1:
            check = {"ok": False, "reason": "format", "retry_useless": False}
        records.append({
            "composite_id": cid,
            "batch_id": batch["batch_id"],
            "attempt": batch.get("attempt", 1),
            "rendered": rendered,
            "n_responses": len(got),
            **check,
        })
    log = {
        "batch_id": batch["batch_id"],
        "attempt": batch.get("attempt", 1),
        "model_id": model_id,
        "prompt_sha256": batch.get("prompt_sha256"),
        "prompt_sha256_matches": batch.get("prompt_sha256") == PROMPT_SHA256,
        "ingested_at": _now(),
        "parameters": "harness defaults",
        "composite_ids": expected,
        "n_unexpected_ids": len(set(responses) - set(expected)),
        "n_malformed_lines": n_malformed,
        "n_ok": sum(r["ok"] for r in records),
        "raw_response": raw_response,
    }
    with Path(log_path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(log, ensure_ascii=False) + "\n")
    return records


def final_status(records: Iterable[Mapping]) -> dict[str, dict]:
    """Merge attempts per composite: accepted on the first ok attempt; discarded after two failures."""

    by_id: dict[str, list[Mapping]] = defaultdict(list)
    for record in records:
        by_id[record["composite_id"]].append(record)
    out = {}
    for cid, attempts in by_id.items():
        attempts = sorted(attempts, key=lambda r: r["attempt"])
        ok = next((r for r in attempts if r["ok"]), None)
        last = attempts[-1]
        if ok is not None:
            status = "accepted"
        elif len(attempts) >= 2:
            status = "discarded"
        else:
            status = "rerender"
        out[cid] = {
            "composite_id": cid,
            "status": status,
            "rendered": ok["rendered"] if ok else None,
            "attempts": len(attempts),
            "reason": None if ok else last["reason"],
            "first_reason": attempts[0]["reason"],
            "retry_useless": bool(not ok and last.get("retry_useless")),
        }
    return out


def rerender_ids(records: Iterable[Mapping]) -> list[str]:
    """Composite IDs owed their one re-render (failed once, never re-rendered)."""

    return sorted(cid for cid, s in final_status(records).items() if s["status"] == "rerender")


# --- recombination renderer -------------------------------------

def recombine(values, host_style, degree) -> str:
    opening, closing = (host_style or {}).get("bracket") or DEFAULT_BRACKET
    calendar = (host_style or {}).get("calendar") or "AD"
    year = values["year"]
    printed = f"民{year - 1911}" if calendar == "民" else str(year)
    return (
        f"{values['author']}（{printed}）。{values['title']}{opening}未出版之{degree or '碩士'}論文{closing}。"
        f"{values['school']}{values['dept']}。"
    )


# --- loss report -------------------------------------------------

_AXES = ("split", "collection", "host_year", "template", "reason")


def loss_report(records) -> dict:
    """Counts by split, collection, host year, template and reason; retry-useless failures separated.

    Each record: split, collection, host_year, template, status (accepted | discarded |
    rerender), reason (None when accepted), retry_useless.
    """

    records = list(records)
    lost = [r for r in records if r["status"] != "accepted"]
    report: dict = {
        "n": len(records),
        "accepted": len(records) - len(lost),
        "discarded": sum(r["status"] == "discarded" for r in records),
        "pending_rerender": sum(r["status"] == "rerender" for r in records),
        "retry_useless": sum(bool(r.get("retry_useless")) for r in lost),
        "render_failures": sum(not r.get("retry_useless") for r in lost),
    }
    for axis in _AXES:
        table: dict[str, dict] = {}
        for r in records:
            if axis == "reason" and r["status"] == "accepted":
                continue
            cell = table.setdefault(str(r.get(axis)), {"n": 0, "lost": 0, "retry_useless": 0, "by_reason": Counter()})
            cell["n"] += 1
            if r["status"] != "accepted":
                cell["lost"] += 1
                cell["retry_useless"] += bool(r.get("retry_useless"))
                cell["by_reason"][str(r.get("reason"))] += 1
        for cell in table.values():
            cell["by_reason"] = dict(sorted(cell["by_reason"].items()))
        report[f"by_{axis}"] = dict(sorted(table.items()))
    return report


__all__ = [
    "ALLOWED_PHRASES",
    "CHECKS",
    "PROMPT_SHA256",
    "PROMPT_TEMPLATE",
    "TAIWAN_CITIES",
    "build_prompt",
    "check_render",
    "final_status",
    "host_style",
    "ingest_batch",
    "loss_report",
    "read_style_rows",
    "recombine",
    "rerender_ids",
    "standard_form",
    "style_examples",
    "write_batches",
]
