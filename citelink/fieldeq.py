"""H1a field-equality predicates, school identity and record tokens.

One module shared by selection, entity resolution, pools and ambiguity so that
they agree by construction.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache

from . import linker
from .institutions import _DATA as _INSTITUTIONS
from .institutions import canon_dept, canon_school, normalize_dept, split_school
from .normalize import norm_key, norm_text, sim

CJK_RE: re.Pattern = linker._CJK
SUBTITLE_SEPARATORS = "：:－-—–─（(［[〔「"
_SIM_THRESHOLD = 0.85


# --- tokens -------------------------------------------------

def tokens(s: str) -> list[str]:
    """Bigrams with order and multiplicity kept."""

    out: list[str] = []
    if not s:
        return out
    for word in norm_text(s).split(" "):
        if not word:
            continue
        run: list[str] = []
        run_cjk: bool | None = None
        for char in word:
            is_cjk = CJK_RE.match(char) is not None
            if run and is_cjk != run_cjk:
                _emit(run, bool(run_cjk), out)
                run = []
            run.append(char)
            run_cjk = is_cjk
        if run:
            _emit(run, bool(run_cjk), out)
    return out


def _emit(run: list[str], is_cjk: bool, out: list[str]) -> None:
    text = "".join(run)
    if not is_cjk or len(text) == 1:
        out.append(text)
    else:
        out.extend(text[i : i + 2] for i in range(len(text) - 1))


def hex_token(t: str) -> str:
    """Token identity for FTS5 and the reference: "t" + UTF-8 hex."""

    return "t" + t.encode("utf-8").hex()


def unhex_token(h: str) -> str:
    if not h.startswith("t"):
        raise ValueError("not a hex token")
    return bytes.fromhex(h[1:]).decode("utf-8")


def record_tokens(row: Mapping) -> list[str]:
    """Record representation as plain tokens, in order."""

    title = row.get("title_zh") or row.get("title_en") or ""
    out = tokens(title)
    out.extend(tokens(row.get("author") or ""))
    year = row.get("year")
    if year is not None:
        out.extend((str(year + 1911), str(year + 1912)))
    for field in ("school", "dept"):
        key = norm_key(row.get(field) or "")
        if key:
            out.append(key)
    return out


def _value(values, field: str) -> str:
    if isinstance(values, str):
        return values
    return values.get(field) or ""


def title_query(values) -> list[str]:
    """Sorted token set of the title value (``values`` mapping or the string)."""

    return sorted(set(tokens(_value(values, "title"))))


def author_query(values) -> list[str]:
    """Sorted token set of the author value (``values`` mapping or the string)."""

    return sorted(set(tokens(_value(values, "author"))))


# --- school identity --------------------------------------

@lru_cache(maxsize=1)
def _rename_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for rename in _INSTITUTIONS["renames"]:
        source, target = rename.get("from"), rename.get("to")
        if not source or not target:
            continue
        key = canon_school(source) or source
        value = canon_school(target) or target
        if key == value:  # self-rename (from and to canonicalize to one school): identity, not a cycle
            continue
        mapping[key] = value
    return mapping


@lru_cache(maxsize=65536)
def school_id(raw: str | None) -> str | None:
    """canon_school followed through the rename table (from -> to, transitive)."""

    if not raw:
        return None
    current = canon_school(raw)
    if current is None:
        return None
    renames = _rename_map()
    seen = {current}
    while current in renames:
        current = renames[current]
        if current in seen:
            raise ValueError(f"rename cycle at {current}")
        seen.add(current)
    return current


# --- equality predicates -----------------------------------

def _prefix_end(raw: str, key: str) -> int | None:
    """Smallest i with norm_key(raw[:i]) == key, or None."""

    for i in range(1, len(raw) + 1):
        if norm_key(raw[:i]) == key:
            return i
    return None


def title_equal(a, b) -> bool:
    if not a or not b:
        return False
    ka, kb = norm_key(a), norm_key(b)
    if not ka or not kb:
        return False
    if ka == kb or sim(a, b) >= _SIM_THRESHOLD:
        return True
    if len(ka) == len(kb):
        return False
    (short_key, long_raw, long_key) = (ka, b, kb) if len(ka) < len(kb) else (kb, a, ka)
    if not long_key.startswith(short_key):
        return False
    end = _prefix_end(long_raw, short_key)
    if end is None:
        return False
    rest = long_raw[end:].lstrip()
    return bool(rest) and rest[0] in SUBTITLE_SEPARATORS


def author_equal(a, b) -> bool:
    if not a or not b:
        return False
    ka, kb = norm_key(a.replace("|", "")), norm_key(b.replace("|", ""))
    return bool(ka) and ka == kb


def year_equal(year: int | None, ad_years: Sequence[int]) -> bool:
    if year is None or not ad_years:
        return False
    return min(abs(year - t) for t in ad_years) <= 1


def venue_equal(school_a, dept_a, school_b, dept_b) -> bool:
    """None or unresolved school -> sim fallback on school + dept.

    An NCL record without 502 (venue None) is handled by the caller as different.
    """

    ia = school_id(school_a) if school_a else None
    ib = school_id(school_b) if school_b else None
    if ia is not None and ib is not None:
        if ia != ib:
            return False
        da, db = dept_a or "", dept_b or ""
        ca = canon_dept(da) if da else None
        cb = canon_dept(db) if db else None
        if ca is not None and cb is not None:
            return ca == cb
        return sim(normalize_dept(da), normalize_dept(db)) >= _SIM_THRESHOLD
    return sim(f"{school_a or ''}{dept_a or ''}", f"{school_b or ''}{dept_b or ''}") >= _SIM_THRESHOLD


def _row_titles(row: Mapping) -> list[str]:
    if "titles" in row:
        return [t for t in row["titles"] or () if t]
    return [t for t in (row.get("title_zh"),) if t]


def _row_authors(row: Mapping) -> list[str]:
    if "authors" in row:
        return [a for a in row["authors"] or () if a]
    return [a for a in (row.get("author"),) if a]


def _row_ad_years(row: Mapping) -> tuple[int, ...]:
    if row.get("ad_years") is not None:
        return tuple(row["ad_years"])
    year = row.get("year")
    if year is None:
        return ()
    if "titles" in row:  # NCL-shaped record: single AD year
        return (year,)
    return (year + 1911, year + 1912)  # NDLTD row: 學年 span


def _row_venue(row: Mapping) -> tuple[str | None, str | None] | None:
    """(school, dept) of a row, or None when the venue is unknown (counts as different)."""

    if "school" in row or "dept" in row:
        if not row.get("dept"):
            return None
        return row.get("school"), row.get("dept")
    venue = row.get("venue")
    if not venue:
        return None
    parts = split_school(venue)
    return venue, (parts[1] if parts is not None else "")


def n_diffs(values: Mapping, row: Mapping) -> int:
    """Number of the four fields (title, author, year, venue) not equal.

    ``row``: NDLTD shape (title_zh, author, year = 學年 or ad_years, school, dept;
    dept None -> venue differs) or NCL shape (titles, authors, year = AD, venue;
    venue None -> differs). For NCL, the title is equal if 245$a alone or
    245$a + " " + 245$b is equal.
    """

    titles = _row_titles(row)
    if "titles" in row and len(titles) > 1:
        titles = [titles[0], f"{titles[0]} {titles[1]}"]
    diffs = 0
    if not any(title_equal(values.get("title"), t) for t in titles):
        diffs += 1
    if not any(author_equal(values.get("author"), a) for a in _row_authors(row)):
        diffs += 1
    if not year_equal(values.get("year"), _row_ad_years(row)):
        diffs += 1
    venue = _row_venue(row)
    if venue is None or not venue_equal(values.get("school"), values.get("dept"), venue[0], venue[1]):
        diffs += 1
    return diffs


# --- shared constructions -------------------------------------------------

def to_pool_record(row: Mapping) -> linker.PoolRecord:
    """The construction linker._from_ndltd uses, from a row mapping."""

    titles = tuple(t for t in (row.get("title_zh"), row.get("title_en")) if t)
    year = row.get("year")
    years = (year + 1911, year + 1912) if year is not None else ()
    venue = f"{row.get('school') or ''}{row.get('dept') or ''}" or None
    author = row.get("author")
    return linker.PoolRecord(
        record_id=row["record_id"],
        source="ndltd",
        titles=titles,
        authors=(author,) if author else (),
        years=years,
        venue=venue,
        doi=None,
    )


def item_id(manifest_sha256: str, composite_id: str) -> str:
    digest = hashlib.sha256(f"{manifest_sha256}:{composite_id}".encode("utf-8")).hexdigest()
    return "item:" + digest[:12]


__all__ = [
    "CJK_RE",
    "SUBTITLE_SEPARATORS",
    "author_equal",
    "author_query",
    "hex_token",
    "item_id",
    "n_diffs",
    "record_tokens",
    "school_id",
    "title_equal",
    "title_query",
    "to_pool_record",
    "tokens",
    "unhex_token",
    "venue_equal",
    "year_equal",
]
