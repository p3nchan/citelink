"""The H1a attribution method (P9) and the frozen equality-join baseline.

Input: the rendered string and the ordered pool with each record's public fields.
Nothing else: no gold, donor IDs, template labels, composite IDs, oracle values
or work membership.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

from . import linker
from .fieldeq import author_equal, title_equal, to_pool_record, venue_equal, year_equal
from .institutions import canon_school, split_school
from .normalize import norm_key
from .parse import parse

ELEMENTS = ("title", "author", "year", "venue")
FORBIDDEN_ITEM_KEYS = ("composite_id", "donors", "gold", "template", "values", "works", "host_doc_id")


class NotParsed(ValueError):
    """The frozen parser rejects the rendered string (never the case for accepted composites)."""


# --- rule 1: values ------------------------------------------------------------------

def parsed_values(rendered: str) -> dict:
    parsed = parse({"raw": rendered, "class": "zh_thesis", "doi": None})
    if not parsed.parse_ok or not parsed.authors:
        raise NotParsed(f"frozen parser rejects the rendered string ({', '.join(parsed.parse_notes)})")
    parts = split_school(parsed.venue)
    school, dept = (parts[0], _raw_remainder(parsed.venue, parts[1])) if parts is not None else (None, parsed.venue)
    return {
        "title": parsed.title,
        "author": parsed.authors[0],
        "year": parsed.year,
        "venue": parsed.venue,
        "school": school,
        "dept": dept,
    }


def _raw_remainder(venue: str, remainder_key: str) -> str:
    """The unconverted venue text after the school: the longest suffix whose norm_key is ``remainder_key``.

    split_school's remainder is t2s-normalized, while normalize_dept/canon_dept expect the
    printed (traditional) form; the raw suffix goes through venue_equal as in the P1 filter.
    """

    if not remainder_key:
        return ""
    for i in range(len(venue)):
        if norm_key(venue[i:]) == remainder_key:
            return venue[i:]
    return remainder_key


# --- rules 2 and 3: explains and field scores -----------------------------------------

def _academic_year(record: Mapping):
    return record["學年"] if record.get("學年") is not None else record.get("year")


def _span(record: Mapping) -> tuple[int, ...]:
    y = _academic_year(record)
    return () if y is None else (y + 1911, y + 1912)


def _row(record: Mapping) -> dict:
    """The record in the shape fieldeq.to_pool_record reads (year = 學年)."""

    return {
        "record_id": record["record_id"],
        "title_zh": record.get("title_zh"),
        "title_en": record.get("title_en"),
        "author": record.get("author"),
        "year": _academic_year(record),
        "school": record.get("school"),
        "dept": record.get("dept"),
    }


def explains(values, record) -> frozenset[str]:
    out = set()
    if title_equal(values["title"], record.get("title_zh")):
        out.add("title")
    if author_equal(values["author"], record.get("author")):
        out.add("author")
    if year_equal(values["year"], _span(record)):
        out.add("year")
    if record.get("dept") and venue_equal(values["school"], values["dept"], record.get("school"), record.get("dept")):
        out.add("venue")
    return frozenset(out)


def field_scores(values, record) -> dict[str, float]:
    pool_record = to_pool_record(_row(record))
    return {
        "title": linker.score_title(values["title"], pool_record),
        "author": linker.score_author((values["author"],), pool_record),
        "year": linker.score_year(values["year"], pool_record),
        "venue": linker.score_venue(values["venue"], pool_record),
    }


# --- rules 4-6: covers, choice, output -------------------------------------------------

def attribute_values(values, pool_records: Sequence[Mapping]) -> dict:
    ids = [r["record_id"] for r in pool_records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate record in pool")
    ex = [explains(values, r) for r in pool_records]
    sc = [field_scores(values, r) for r in pool_records]
    n = len(pool_records)
    best_key = None
    best = None
    n_best = 0
    for size in (1, 2):
        for R in combinations(range(n), size):
            assign = {}
            for e in ELEMENTS:
                members = [i for i in R if e in ex[i]]
                if members:
                    assign[e] = min(members, key=lambda i: (-sc[i][e], i))
            total = round(sum(sc[i][e] for e, i in assign.items()), 6)
            triple = (len(assign), -len(R), total)
            if best_key is None or triple > best_key:
                best_key, best, n_best = triple, (R, assign), 1
            elif triple == best_key:
                n_best += 1  # R enumerated in increasing sorted-position order: the first kept is the smallest
    if best is None:  # empty pool
        return {
            "rankings": {e: [] for e in ELEMENTS},
            "cover": [],
            "explained_count": 0,
            "tie_broken_by_position": False,
            "assignment": {e: None for e in ELEMENTS},
            "unexplained": list(ELEMENTS),
        }
    R, assign = best
    rankings = {}
    for e in ELEMENTS:
        chosen = assign.get(e)
        order = sorted(range(n), key=lambda i: (0 if i == chosen else 1, -sc[i][e], i))
        rankings[e] = [ids[i] for i in order]
    return {
        "rankings": rankings,
        "cover": [ids[i] for i in R],
        "explained_count": len(assign),
        "tie_broken_by_position": n_best > 1,
        "assignment": {e: (ids[assign[e]] if e in assign else None) for e in ELEMENTS},
        "unexplained": [e for e in ELEMENTS if e not in assign],
    }


def attribute(rendered: str, pool_records: list[Mapping]) -> dict:
    return attribute_values(parsed_values(rendered), pool_records)


# --- equality-join baseline (frozen) ------------------------------------------------------

def _join_predicates(values, record) -> dict[str, bool]:
    venue_key = norm_key(values["venue"] or "")
    school = canon_school(values["venue"]) if values["venue"] else None
    record_school = canon_school(record["school"]) if record.get("school") else None
    dept_key = norm_key(record.get("dept") or "")
    y = _academic_year(record)
    return {
        "T": norm_key(record.get("title_zh") or "") == norm_key(values["title"]),
        "U": norm_key(record.get("author") or "") == norm_key(values["author"]),
        "Y": y is not None and y + 1912 == values["year"],
        "V": school is not None and school == record_school and bool(dept_key) and dept_key in venue_key,
    }


def equality_join_values(values, pool_records: Sequence[Mapping]) -> dict:
    ids = [r["record_id"] for r in pool_records]
    pred = {r["record_id"]: _join_predicates(values, r) for r in pool_records}
    first = None
    for a in sorted(ids):
        for b in sorted(ids):
            if a == b:
                continue
            pa, pb = pred[a], pred[b]
            if not (pa["T"] and pb["U"]):
                continue
            if pa["Y"] and pb["V"]:
                first = (a, b, "T1")
            elif pb["Y"] and pa["V"]:
                first = (a, b, "T2")
            if first:
                break
        if first:
            break
    if first is None:
        return {"rankings": {e: list(ids) for e in ELEMENTS}, "first_compatible": None, "fallback": True,
                "assignment": {e: None for e in ELEMENTS}}
    a, b, template = first
    assignment = {"title": a, "author": b, "year": a if template == "T1" else b, "venue": b if template == "T1" else a}
    rankings = {e: [assignment[e]] + [r for r in ids if r != assignment[e]] for e in ELEMENTS}
    return {"rankings": rankings, "first_compatible": [a, b, template], "fallback": False, "assignment": assignment}


def equality_join(rendered: str, pool_records: list[Mapping]) -> dict:
    return equality_join_values(parsed_values(rendered), pool_records)


# --- split runner --------------------------------------------------------------------------

def _pool_records(item: Mapping) -> list[Mapping]:
    records = item.get("records")
    pool = item.get("pool")
    if isinstance(records, Mapping):
        by_id = records
    else:
        by_id = {r["record_id"]: r for r in records or ()}
    if pool is None:
        return list(records or ())
    return [by_id[rid] for rid in pool]


def run_split(items, out_path, which="method") -> dict:
    """One ranked list per element for every item, keyed by item_id; writes ``out_path`` (never overwrites)."""

    if which not in ("method", "baseline"):
        raise ValueError("which must be 'method' or 'baseline'")
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    rankings, diagnostics, fallback = {}, {}, {}
    ties = 0
    explained: Counter = Counter()
    n_fallback = 0
    for item in items:
        bad = [k for k in FORBIDDEN_ITEM_KEYS if k in item]
        if bad:
            raise ValueError(f"item carries evaluator-only fields: {bad}")
        iid = item["item_id"]
        if iid in rankings:
            raise ValueError(f"duplicate item_id {iid}")
        pool = _pool_records(item)
        if which == "method":
            r = attribute(item["rendered"], pool)
            diagnostics[iid] = {k: r[k] for k in ("cover", "explained_count", "tie_broken_by_position", "unexplained")}
            ties += r["tie_broken_by_position"]
            explained[r["explained_count"]] += 1
        else:
            r = equality_join(item["rendered"], pool)
            diagnostics[iid] = {"first_compatible": r["first_compatible"], "fallback": r["fallback"]}
            fallback[iid] = r["fallback"]
            n_fallback += r["fallback"]
        rankings[iid] = r["rankings"]
    counts = {"which": which, "n_items": len(rankings)}
    if which == "method":
        counts.update({"ties": ties, "explained_count_histogram": {str(k): v for k, v in sorted(explained.items())}})
    else:
        counts.update({"fallbacks": n_fallback})
    payload = {"schema": f"citelink.h1a.{which}/1", "counts": counts, "rankings": rankings, "diagnostics": diagnostics}
    if which == "baseline":
        payload["fallback"] = fallback
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)
    return counts


__all__ = [
    "NotParsed",
    "attribute",
    "attribute_values",
    "equality_join",
    "equality_join_values",
    "explains",
    "field_scores",
    "parsed_values",
    "run_split",
]
