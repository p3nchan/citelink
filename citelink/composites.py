"""H1a hosts, feasibility, buckets, selection, backfill and gates.

Reads only class/script/doi counts from host bibliographies (never a reference
string) and never opens a calibration or test document of the H2 frame.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from . import render
from .fieldeq import author_equal, n_diffs, school_id, title_equal, venue_equal, year_equal
from .normalize import norm_key

Row = dict  # one NDLTD index row (record_id, rid, title_zh, author, year = 學年, school, dept,...)
Selection = dict
Control = dict

ELEMENTS = ("title", "author", "year", "venue")
FALLBACK_MIN = 500
MAX_ATTEMPTS = 200
CONTROLS_STORED = 100
TARGET_ACCEPTED = 360
AUTHOR_FORBIDDEN = "、,;&/"
DEGREES = ("碩士", "博士")
YEAR_RANGE = (102, 113)
_ROW_COLUMNS = (
    "rid", "record_id", "title_zh", "title_en", "author", "year", "school", "dept", "degree",
    "title_zh_key", "author_key", "dept_key",
)


# --- seeds -----------------------------------------------------------------

def seed_int(manifest_sha256: str, purpose: str) -> int:
    """int(sha256(manifest_sha256 + ":" + purpose)[:16], 16)."""

    return int(hashlib.sha256(f"{manifest_sha256}:{purpose}".encode("utf-8")).hexdigest()[:16], 16)


def seed_c(manifest_sha256: str) -> int:
    return seed_int(manifest_sha256, "composites:v1")


def seed_h(manifest_sha256: str) -> int:
    return seed_int(manifest_sha256, "hosts:v1")


# --- host fields -------------------------------------------------------------

def collection_id(raw) -> str | None:
    """"123456789/<id>" (crawl manifest) or "<id>" (host-fields.json) -> "<id>"."""

    if raw is None:
        return None
    return str(raw).strip().rsplit("/", 1)[-1] or None


def load_host_fields(path) -> dict[str, list[str]]:
    """Read ``g2b/host-fields.json``: ``{collection_id: [keywords]}`` with plain IDs as keys."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("host-fields.json must be an object {collection_id: [keywords]}")
    out: dict[str, list[str]] = {}
    for key, keywords in data.items():
        cid = collection_id(key)
        if cid is None or not isinstance(keywords, list) or not all(isinstance(k, str) for k in keywords):
            raise ValueError(f"host-fields.json: bad entry for {key!r}")
        if cid in out:
            raise ValueError(f"host-fields.json: duplicate collection {cid}")
        out[cid] = list(keywords)
    return out


def _keywords(host_fields: Mapping, collection) -> list[str]:
    cid = collection_id(collection)
    return [k for k in (host_fields.get(cid) or []) if norm_key(k)] if cid is not None else []


# --- donor rows ------------------------------------------------

def load_rows(index_path) -> list[Row]:
    """Every row of the frozen NDLTD sqlite (read-only), sorted by record_id."""

    connection = sqlite3.connect(f"file:{Path(index_path).resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in connection.execute(f"SELECT {', '.join(_ROW_COLUMNS)} FROM records")]
    finally:
        connection.close()
    rows.sort(key=lambda r: r["record_id"])
    return rows


def _author_key(row: Mapping) -> str:
    key = row.get("author_key")
    if key is None:
        key = norm_key((row.get("author") or "").replace("|", ""))
    return key or ""


def _title_key(row: Mapping) -> str:
    key = row.get("title_zh_key")
    if key is None:
        key = norm_key(row.get("title_zh") or "")
    return key or ""


def _dept_key(row: Mapping) -> str:
    key = row.get("dept_key")
    if key is None:
        key = norm_key(row.get("dept") or "")
    return key or ""


def ineligibility(row: Mapping) -> str | None:
    """First failed criterion, or None for an eligible donor row."""

    if not row.get("title_zh") or len(_title_key(row)) < 4:
        return "title"
    author = row.get("author") or ""
    if not author or any(c in author for c in AUTHOR_FORBIDDEN) or any(c.isspace() for c in author):
        return "author_chars"
    if not 2 <= len(_author_key(row)) <= 4:
        return "author_length"
    if not row.get("school") or school_id(row["school"]) is None:
        return "school"
    if not row.get("dept"):
        return "dept"
    year = row.get("year")
    if year is None or not YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
        return "year"
    if row.get("degree") not in DEGREES:
        return "degree"
    return None


def split_eligible(all_rows: Iterable[Row]) -> tuple[list[Row], dict]:
    eligible: list[Row] = []
    failures: Counter = Counter()
    unresolved: set[str] = set()
    n_total = 0
    for row in all_rows:
        n_total += 1
        if row.get("school") and school_id(row["school"]) is None:
            unresolved.add(row["school"])
        reason = ineligibility(row)
        if reason is None:
            eligible.append(row)
        else:
            failures[reason] += 1
    eligible.sort(key=lambda r: r["record_id"])
    stats = {
        "n_rows": n_total,
        "n_eligible": len(eligible),
        "first_failure": dict(sorted(failures.items())),
        "n_unresolved_school_strings": len(unresolved),
        "eligible_by_year": dict(sorted(Counter(r["year"] for r in eligible).items())),
        "eligible_by_degree": dict(sorted(Counter(r["degree"] for r in eligible).items())),
    }
    return eligible, stats


def eligible_rows(index_path) -> tuple[list[Row], dict]:
    """Eligible donor rows sorted by record_id, plus counts."""

    return split_eligible(load_rows(index_path))


# --- buckets and date feasibility ------------------------

def admissible(row: Mapping, host_year: int) -> bool:
    return row["year"] + 1912 <= host_year


def bucket(rows, keywords, host_year) -> tuple[list[Row], bool]:
    """L_h: admissible rows of bucket(c) sorted by record_id; whole-universe fallback if < 500."""

    keys = [k for k in (norm_key(kw) for kw in keywords or ()) if k]
    universe = [r for r in rows if admissible(r, host_year)]
    in_bucket = [r for r in universe if any(k in _dept_key(r) for k in keys)]
    fallback = len(in_bucket) < FALLBACK_MIN
    chosen = universe if fallback else in_bucket
    return sorted(chosen, key=lambda r: r["record_id"]), fallback


def date_feasible(admissible_rows) -> bool:
    """Two 學年 values differing by >= 2 among the admissible rows."""

    years = [r["year"] for r in admissible_rows if r.get("year") is not None]
    return bool(years) and max(years) - min(years) >= 2


# --- host inventory -------------------------------------------

def _frame_ids(splits_path) -> tuple[set[str], set[str]]:
    """(dev ∪ cal ∪ test doc_ids, cal ∪ test doc_ids) from splits.json."""

    splits = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    ids = {name: {str(item["doc_id"]) for item in splits.get(name) or ()} for name in ("dev", "cal", "test")}
    return ids["dev"] | ids["cal"] | ids["test"], ids["cal"] | ids["test"]


def _ledger_ids(ledger_path) -> set[str]:
    out = set()
    for line in Path(ledger_path).read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if value.startswith("tdr-"):
            value = value[4:]
        if value:
            out.add(value)
    return out


def _manifest(manifest_path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        handle = str(item.get("handle") or "").rsplit("/", 1)[-1]
        if handle:
            out[handle] = {"collection": collection_id(item.get("collection")), "year": item.get("year")}
    return out


def assert_not_cal_test(doc_id: str, forbidden: set[str]) -> None:
    if str(doc_id) in forbidden:
        raise PermissionError(f"refusing to read H2 cal/test document {doc_id}")


def count_refs(path: Path) -> dict:
    """Class/script counts of one refs.jsonl (no reference string is kept)."""

    by_class: Counter = Counter()
    n_rows = n_cjk = n_zh_thesis_nodoi = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            n_rows += 1
            cls = row.get("class")
            by_class[str(cls)] += 1
            n_cjk += row.get("script") == "cjk"
            n_zh_thesis_nodoi += cls == "zh_thesis" and row.get("doi") is None
    return {"n_rows": n_rows, "by_class": dict(sorted(by_class.items())), "n_cjk": n_cjk, "n_zh_thesis_nodoi": n_zh_thesis_nodoi}


def inventory_hosts(data_root, splits_path, ledger_path, manifest_path, host_fields, index_rows) -> dict:
    """hosts.json: per-doc counts, collection, year, flags, and funnel totals."""

    extracted = Path(data_root) / "extracted"
    frame, forbidden = _frame_ids(splits_path)
    ledger = _ledger_ids(ledger_path)
    manifest = _manifest(manifest_path)
    feasibility: dict[tuple, tuple[bool, bool, int]] = {}
    docs: list[dict] = []
    totals: Counter = Counter()
    infeasible_by_year: Counter = Counter()
    for path in sorted(extracted.glob("*.refs.jsonl")):
        if path.name.startswith("_"):
            continue
        doc_id = path.name[: -len(".refs.jsonl")]
        totals["n_files"] += 1
        if doc_id in frame:
            totals["n_frame_excluded"] += 1
            continue
        if doc_id in ledger:
            totals["n_ledger_excluded"] += 1
            continue
        assert_not_cal_test(doc_id, forbidden)
        counts = count_refs(path)
        meta = manifest.get(doc_id) or {}
        collection, year = meta.get("collection"), meta.get("year")
        keywords = _keywords(host_fields, collection)
        named = bool(keywords)
        feasible = fallback = False
        n_admissible = 0
        if named and isinstance(year, int):
            key = (collection, year)
            if key not in feasibility:
                chosen, fb = bucket(index_rows, keywords, year)
                feasibility[key] = (date_feasible(chosen), fb, len(chosen))
            feasible, fallback, n_admissible = feasibility[key]
        ge5 = counts["n_cjk"] >= 5
        usable = ge5 and named and feasible
        docs.append({
            "doc_id": doc_id,
            "collection": collection,
            "year": year,
            **counts,
            "in_manifest": bool(meta),
            "outside_frame": True,
            "ge5_cjk": ge5,
            "named_collection": named,
            "bucket_fallback": fallback,
            "n_admissible": n_admissible,
            "date_feasible": feasible,
            "usable": usable,
        })
        totals["n_outside_frame"] += 1
        if ge5:
            totals["n_ge5_cjk"] += 1
            if named:
                totals["n_named_collection"] += 1
                if feasible:
                    totals["n_date_feasible"] += 1
                else:
                    infeasible_by_year[str(year)] += 1
        totals["n_usable"] += usable
    for name in ("n_outside_frame", "n_ge5_cjk", "n_named_collection", "n_date_feasible", "n_usable"):
        totals.setdefault(name, 0)
    usable_docs = [d for d in docs if d["usable"]]
    return {
        "schema": "citelink.h1a.hosts/1",
        "totals": dict(totals),
        "funnel_note": "n_ge5_cjk, n_named_collection, n_date_feasible are cumulative over n_outside_frame",
        "infeasible_by_year": dict(sorted(infeasible_by_year.items())),
        "usable_by_collection": dict(sorted(Counter(d["collection"] for d in usable_docs).items())),
        "usable_by_year": dict(sorted(Counter(str(d["year"]) for d in usable_docs).items())),
        "docs": docs,
    }


def host_order(hosts, seed_h, n_primary=180, n_reserve=40) -> dict:
    """Usable doc_ids sorted ascending (string order), shuffled with Random(seed_h); primary, reserve, unused."""

    docs = hosts["docs"] if isinstance(hosts, Mapping) else hosts
    usable = sorted(str(d["doc_id"]) for d in docs if d.get("usable"))
    random.Random(seed_h).shuffle(usable)
    return {
        "seed_h": seed_h,
        "n_usable": len(usable),
        "primary": usable[:n_primary],
        "reserve": usable[n_primary : n_primary + n_reserve],
        "unused": usable[n_primary + n_reserve :],
    }


# --- value filter ---------------------------------------------

def _academic_window(ad_year: int) -> range:
    """學年 values whose AD span {學年+1911, 學年+1912} is within one year of ``ad_year``."""

    return range(ad_year - 1913, ad_year - 1909)


class FilterIndex:
    """Complete candidate sets over the whole index: exact-author rows ∪ (school_id, 學年 window) ∪ unresolved-school window."""

    def __init__(self, all_rows: Iterable[Row]) -> None:
        self.by_id: dict[str, Row] = {}
        self.by_author: dict[str, list[str]] = defaultdict(list)
        self.by_cell: dict[tuple[str | None, int], list[str]] = defaultdict(list)
        self.by_year: dict[int, list[str]] = defaultdict(list)
        for row in all_rows:
            rid = row["record_id"]
            if rid in self.by_id:
                raise ValueError(f"duplicate record_id {rid}")
            self.by_id[rid] = row
            key = _author_key(row)
            if key:
                self.by_author[key].append(rid)
            year = row.get("year")
            if year is not None:
                sid = school_id(row["school"]) if row.get("school") else None
                self.by_cell[(sid, year)].append(rid)
                self.by_year[year].append(rid)

    def candidates(self, values) -> set[str]:
        out: set[str] = set()
        key = norm_key((values.get("author") or "").replace("|", ""))
        if key:
            out.update(self.by_author.get(key, ()))
        year = values.get("year")
        if year is None:
            return out
        sid = school_id(values.get("school")) if values.get("school") else None
        for academic in _academic_window(year):
            if sid is None:  # unresolved value school: venue equality falls back to sim for every row
                out.update(self.by_year.get(academic, ()))
            else:
                out.update(self.by_cell.get((sid, academic), ()))
                out.update(self.by_cell.get((None, academic), ()))
        return out

    def matches(self, values, exclude=()) -> list[tuple[str, int]]:
        """(record_id, n_diffs) for every candidate with n_diffs <= 1, by record_id."""

        out = []
        for rid in sorted(self.candidates(values)):
            if rid in exclude:
                continue
            d = n_diffs(values, self.by_id[rid])
            if d <= 1:
                out.append((rid, d))
        return out


def _ad_span(row: Mapping) -> tuple[int, ...]:
    year = row.get("year")
    return () if year is None else (year + 1911, year + 1912)


def differing_fields(values: Mapping, row: Mapping) -> list[str]:
    """The fields counted by fieldeq.n_diffs for an NDLTD row, by name."""

    out = []
    if not title_equal(values.get("title"), row.get("title_zh")):
        out.append("title")
    if not author_equal(values.get("author"), row.get("author")):
        out.append("author")
    if not year_equal(values.get("year"), _ad_span(row)):
        out.append("year")
    if not row.get("dept") or not venue_equal(values.get("school"), values.get("dept"), row.get("school"), row.get("dept")):
        out.append("venue")
    return out


# --- assembly and selection ------------------------------

def template_of(slot: int) -> str:
    return "T1" if slot % 2 == 1 else "T2"


def composite_values(A: Mapping, B: Mapping, template: str) -> dict:
    year_src, venue_src = (A, B) if template == "T1" else (B, A)
    return {
        "title": A["title_zh"],
        "author": B["author"],
        "year": year_src["year"] + 1912,
        "school": venue_src["school"],
        "dept": venue_src["dept"],
        "venue": f"{venue_src['school']}{venue_src['dept']}",
    }


def _filter_reason(values, A, B, filter_index: FilterIndex) -> tuple[str, dict] | None:
    """Reason-5 check: donors directly, then the complete candidate scan.

    Among all rows with <= 1 differing field, a 0-difference row (accidental_real)
    takes precedence over a 1-difference row; within a class the lowest record_id
    is reported.
    """

    hits: dict[str, int] = {}
    for donor in (A, B):
        d = n_diffs(values, donor)
        if d <= 1:
            hits[donor["record_id"]] = d
    for rid, d in filter_index.matches(values, exclude=(A["record_id"], B["record_id"])):
        hits[rid] = d
    if not hits:
        return None
    rid = min(hits, key=lambda r: (hits[r], r))
    d = hits[rid]
    donor = rid in (A["record_id"], B["record_id"])
    reason = f"{'accidental_real' if d == 0 else 'single_work_error'}:{rid}:{'selected_donor' if donor else 'other_work'}"
    row = A if rid == A["record_id"] else B if rid == B["record_id"] else filter_index.by_id[rid]
    return reason, {"matched": rid, "n_diffs": d, "differing_fields": differing_fields(values, row), "selected_donor": donor}


def reason_class(reason: str) -> str:
    """Reason without record/work IDs, e.g. ``single_work_error:selected_donor``."""

    head = reason.split(":", 1)[0]
    if head in ("accidental_real", "single_work_error"):
        return f"{head}:{reason.rsplit(':', 1)[-1]}"
    return head


def _default_rng(seed: int) -> Callable[[str, int], random.Random]:
    return lambda doc_id, slot: random.Random(f"{seed}:{doc_id}:{slot}")


def select(
    host_plan,
    split,
    rows,
    work_of,
    used_works,
    seed_c,
    slots,
    fields,
    *,
    filter_index: FilterIndex | None = None,
    rng_factory: Callable[[str, int], object] | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    controls_stored: int = CONTROLS_STORED,
) -> tuple[list[Selection], list[Control], dict]:
    """Selection loop over ``host_plan`` (dicts with doc_id, collection, year) in order.

    ``rows``: eligible donor rows; ``fields``: host-fields mapping; ``slots``: an int
    (slots 1..n) or a sequence of slot numbers (odd = T1, even = T2); ``used_works``
    (a set) is updated in place and shared across splits; ``filter_index`` defaults to
    one over ``rows`` (production passes the whole-index FilterIndex).
    """

    slot_numbers = list(range(1, slots + 1)) if isinstance(slots, int) else [int(s) for s in slots]
    if filter_index is None:
        filter_index = FilterIndex(rows)
    rng_for = rng_factory or _default_rng(seed_c)
    author_counts = Counter(_author_key(r) for r in rows)
    selections: list[Selection] = []
    controls: list[Control] = []
    reasons_total: Counter = Counter()
    classes_total: Counter = Counter()
    per_host: dict[str, dict] = {}
    n_controls = n_unfilled = 0
    for host in host_plan:
        doc_id, host_year = str(host["doc_id"]), host["year"]
        L_h, fallback = bucket(rows, _keywords(fields, host.get("collection")), host_year)
        host_tally = {"bucket_fallback": fallback, "n_candidates": len(L_h), "slots": {}}
        per_host[doc_id] = host_tally
        for slot in slot_numbers:
            template = template_of(slot)
            rng = rng_for(doc_id, slot)
            slot_reasons: Counter = Counter()
            accepted = None
            attempts = 0
            if len(L_h) >= 2:
                while attempts < max_attempts:
                    attempts += 1
                    A = rng.choice(L_h)
                    B = rng.choice(L_h)
                    reason, control = _check_pair(A, B, template, work_of, used_works, filter_index)
                    if reason is None:
                        accepted = (A, B)
                        break
                    slot_reasons[reason] += 1
                    reasons_total[reason] += 1
                    classes_total[reason_class(reason)] += 1
                    if control is not None:
                        n_controls += 1
                        if len(controls) < controls_stored:
                            controls.append({
                                "split": split, "host_doc_id": doc_id, "slot": slot, "template": template,
                                "reason": reason, "values": composite_values(A, B, template),
                                "donors": [A["record_id"], B["record_id"]], **control,
                            })
            host_tally["slots"][str(slot)] = {
                "template": template, "attempts": attempts, "accepted": accepted is not None,
                "reasons": dict(sorted(slot_reasons.items())),
            }
            if accepted is None:
                n_unfilled += 1
                continue
            A, B = accepted
            year_src, venue_src = (A, B) if template == "T1" else (B, A)
            donors = {"title": A["record_id"], "author": B["record_id"], "year": year_src["record_id"], "venue": venue_src["record_id"]}
            used_works.add(work_of[A["record_id"]])
            used_works.add(work_of[B["record_id"]])
            selections.append({
                "composite_id": f"cmp:{doc_id}:{slot}",
                "split": split,
                "host_doc_id": doc_id,
                "collection": collection_id(host.get("collection")),
                "host_year": host_year,
                "slot": slot,
                "template": template,
                "degree": A.get("degree"),
                "values": composite_values(A, B, template),
                "donors": donors,
                "works": {e: work_of[r] for e, r in donors.items()},
                "attempts": attempts,
                "bucket_fallback": fallback,
                "author_shared": author_counts[_author_key(B)] - 1,
            })
    tallies = {
        "split": split,
        "n_hosts": len(per_host),
        "n_slots": len(per_host) * len(slot_numbers),
        "n_accepted": len(selections),
        "n_unfilled": n_unfilled,
        "reason_classes": dict(sorted(classes_total.items())),
        "n_controls": n_controls,
        "n_controls_stored": len(controls),
        "reasons": dict(sorted(reasons_total.items())),
        "per_host": per_host,
    }
    return selections, controls, tallies


def _check_pair(A, B, template, work_of, used_works, filter_index) -> tuple[str | None, dict | None]:
    """Checks 1-5 in order, then the parser check; (first failure reason, control payload or None).

    Check 6: the standard fallback rendering (P5) of the composite values
    must be recovered by the frozen parser (title, author, year, canonical school), else
    ``parser_standard_form`` and the slot resamples.
    """

    wa, wb = work_of[A["record_id"]], work_of[B["record_id"]]
    if wa == wb:
        return "same_work", None
    if _author_key(A) == _author_key(B):
        return "same_author", None
    if _title_key(A) == _title_key(B):
        return "same_title", None
    for work in (wa, wb):
        if work in used_works:
            return f"reuse_cap:{work}", None
    values = composite_values(A, B, template)
    found = _filter_reason(values, A, B, filter_index)
    if found is not None:
        return found
    if not parser_recovers(values, A.get("degree")):
        return "parser_standard_form", None
    return None, None


def parser_recovers(values, degree) -> bool:
    """The frozen parser recovers title, author, year and canonical school from render.standard_form(values)."""

    return render._parse_matches(values, render.standard_form(values, degree))


# --- backfill and gates ----------------------------------------

def backfill_plan(accepted_count, reserve_hosts, consumed, target=TARGET_ACCEPTED) -> list[str]:
    """Next reserve hosts, in order, while accepted < target.

    Takes ceil((target - accepted) / 2) unconsumed hosts (two slots each), so a
    round that fills every slot overshoots the target by at most one composite;
    the caller runs the pipeline on them and calls again with the new count.
    """

    if accepted_count >= target:
        return []
    used = set(consumed)
    remaining = [h for h in reserve_hosts if h not in used]
    need = -(-(target - accepted_count) // 2)
    return remaining[:need]


def _component_map(components) -> dict[str, str]:
    if isinstance(components, Mapping) and "component_of_composite" in components:
        return dict(components["component_of_composite"])
    return dict(components)


def gates(composites, mask, components) -> dict:
    """Both G2b gates, independently: >= 300 composites; >= 150 components with a primary composite."""

    ids = [c["composite_id"] if isinstance(c, Mapping) else str(c) for c in composites]
    elements: dict[str, set] = defaultdict(set)
    for cid, element in mask:
        elements[cid].add(element)
    primary = [cid for cid in ids if elements.get(cid, set()) >= set(ELEMENTS)]
    comp = _component_map(components)
    n_primary_components = len({comp[cid] for cid in primary})
    return {
        "n_composites": len(ids),
        "n_primary_composites": len(primary),
        "n_primary_components": n_primary_components,
        "gate_300": len(ids) >= 300,
        "gate_150": n_primary_components >= 150,
    }


__all__ = [
    "FilterIndex",
    "assert_not_cal_test",
    "backfill_plan",
    "bucket",
    "collection_id",
    "composite_values",
    "count_refs",
    "date_feasible",
    "differing_fields",
    "eligible_rows",
    "gates",
    "host_order",
    "inventory_hosts",
    "load_host_fields",
    "load_rows",
    "parser_recovers",
    "reason_class",
    "seed_c",
    "seed_h",
    "seed_int",
    "select",
    "split_eligible",
]
