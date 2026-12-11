"""H1a entity resolution: NDLTD merge, NCL attachment, stable IDs, audit helpers.

Work IDs are computed from NDLTD member record IDs; an attached
NCL record joins the work without changing its ID (fixture-h1a-edges
``members_after_attachment``); an unattached or ambiguous NCL record forms an
NCL-only work ``work_id([its record_id])``.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from .fieldeq import author_equal, school_id, title_equal, year_equal
from .normalize import norm_key, sim


# --- IDs -----------------------------------------------------------------

def work_id(member_ids) -> str:
    material = "\n".join(sorted(member_ids))
    return "work:" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


# --- NDLTD merge --------------------------------------------------

def _key(row: Mapping, field: str, raw_field: str) -> str | None:
    value = row.get(field)
    if value is None and row.get(raw_field):
        value = norm_key(row[raw_field])
    return value or None


def _school_identity(school: str | None) -> str | None:
    """school_id, or the raw school key when unresolved (identical strings only)."""

    if not school:
        return None
    resolved = school_id(school)
    if resolved is not None:
        return resolved
    key = norm_key(school)
    return f"raw:{key}" if key else None


def _same_work(r: Mapping, s: Mapping) -> bool:
    if r.get("year") is None or s.get("year") is None:
        return False
    if abs(r["year"] - s["year"]) > 1:
        return False
    ir, is_ = _school_identity(r.get("school")), _school_identity(s.get("school"))
    return ir is not None and ir == is_


def resolve_ndltd(rows) -> dict[str, str]:
    """record_id -> work_id by title key, author key, 學年 ±1 and school identity."""

    groups: dict[tuple[str, str], list[Mapping]] = defaultdict(list)
    ids: list[str] = []
    for row in rows:
        ids.append(row["record_id"])
        tk = _key(row, "title_zh_key", "title_zh")
        ak = _key(row, "author_key", "author")
        if tk and ak:
            groups[(tk, ak)].append(row)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate record_id in rows")
    uf = _UnionFind()
    for rid in ids:
        uf.find(rid)
    for members in groups.values():
        if len(members) < 2:
            continue
        for i, r in enumerate(members):
            for s in members[i + 1 :]:
                if _same_work(r, s):
                    uf.union(r["record_id"], s["record_id"])
    clusters: dict[str, list[str]] = defaultdict(list)
    for rid in ids:
        clusters[uf.find(rid)].append(rid)
    out: dict[str, str] = {}
    for member_ids in clusters.values():
        wid = work_id(member_ids)
        for rid in member_ids:
            out[rid] = wid
    return out


def _connect_ro(index_path) -> sqlite3.Connection:
    uri = f"file:{Path(index_path).resolve()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def resolve_index(index_path) -> dict[str, str]:
    """resolve_ndltd over the whole frozen sqlite (read-only)."""

    connection = _connect_ro(index_path)
    try:
        rows = connection.execute(
            "SELECT record_id, title_zh_key, author_key, year, school FROM records"
        ).fetchall()
    finally:
        connection.close()
    return resolve_ndltd(
        {
            "record_id": r["record_id"],
            "title_zh_key": r["title_zh_key"],
            "author_key": r["author_key"],
            "year": r["year"],
            "school": r["school"],
        }
        for r in rows
    )


# --- NCL attachment -----------------------------------------------

def _ncl_titles(record: Mapping) -> list[str]:
    titles = [t for t in record.get("titles") or () if t]
    if not titles and record.get("title"):
        titles = [record["title"]]
    if len(titles) > 1:
        return [titles[0], f"{titles[0]} {titles[1]}"]
    return titles


def _author_key(author: str | None) -> str:
    return norm_key(author.replace("|", "")) if author else ""


def _attaches(record: Mapping, member: Mapping) -> bool:
    title = member.get("title_zh")
    if not any(title_equal(t, title) for t in _ncl_titles(record)):
        return False
    if not any(author_equal(a, member.get("author")) for a in record.get("authors") or ()):
        return False
    year = member.get("year")
    span = (year + 1911, year + 1912) if year is not None else ()
    if not year_equal(record.get("year"), span):
        return False
    venue = record.get("venue")
    if venue is None:
        return True
    sid = school_id(venue)
    return sid is not None and sid == school_id(member.get("school"))


def attach_ncl(ncl_records, works: dict[str, list[Mapping]]) -> tuple[dict[str, str | None], list[str]]:
    """(record_id -> work_id or None, sorted ambiguous record IDs).

    ``ncl_records`` must already be restricted to the allowed-evidence manifest.
    ``works``: work_id -> NDLTD member rows (only works whose authors can match
    are needed; the result is the same).
    """

    by_author: dict[str, set[str]] = defaultdict(set)
    for wid, rows in works.items():
        for row in rows:
            key = _author_key(row.get("author"))
            if key:
                by_author[key].add(wid)
    result: dict[str, str | None] = {}
    ambiguous: list[str] = []
    for record in ncl_records:
        rid = record["record_id"]
        candidates = set()
        for author in record.get("authors") or ():
            candidates |= by_author.get(_author_key(author), set())
        matched = sorted(
            wid for wid in candidates if any(_attaches(record, row) for row in works[wid])
        )
        if len(matched) == 1:
            result[rid] = matched[0]
        else:
            result[rid] = None
            if len(matched) > 1:
                ambiguous.append(rid)
    return result, sorted(set(ambiguous))


def members(work_of) -> dict[str, list[str]]:
    """work_id -> sorted member IDs; a None value (unattached NCL) is its own work."""

    out: dict[str, list[str]] = defaultdict(list)
    for rid, wid in work_of.items():
        out[wid if wid is not None else work_id([rid])].append(rid)
    return {wid: sorted(ids) for wid, ids in sorted(out.items())}


def remap(selections, work_of_new) -> list[dict]:
    """Rewrite each selection's ``works`` from its ``donors``; the caller rechecks
    splits, reuse and gates."""

    out = []
    for selection in selections:
        new = json.loads(json.dumps(selection))
        donors = new.get("donors") or {}
        new["works"] = {element: work_of_new[rid] for element, rid in donors.items()}
        out.append(new)
    return out


# --- audit helpers -------------------------------------------------

def audit_sample(test_donor_work_ids, seed, n=50) -> list[str]:
    population = sorted(set(test_donor_work_ids))
    return random.Random(f"{seed}:er").sample(population, min(n, len(population)))


def _trigram_query(key: str) -> str | None:
    grams = sorted({key[i : i + 3] for i in range(len(key) - 2)})
    if not grams:
        return None
    return " OR ".join('"' + g.replace('"', '""') + '"' for g in grams)


def _member_title(row: Mapping) -> str:
    if row.get("title_zh"):
        return row["title_zh"]
    titles = [t for t in row.get("titles") or () if t]
    return titles[0] if titles else (row.get("title") or "")


def missed_duplicate_candidates(work, index, allowed_ncl_records, k=5, work_of=None) -> dict:
    """Bounded missed-duplicate screen for one work; never merges anything.

    ``work``: {"work_id", "members": [rows]} (NDLTD rows and attached NCL records).
    ``index``: sqlite3.Connection to the frozen NDLTD index (read-only).
    ``allowed_ncl_records``: the *unattached* NCL records of the allowed-evidence manifest.
    ``work_of``: optional record_id -> work_id to group neighbours by work.
    """

    member_ids = {row["record_id"] for row in work["members"]}
    titles = sorted({_member_title(row) for row in work["members"] if _member_title(row)})
    neighbours: list[dict] = []
    seen_works: set[str] = set()
    own = work.get("work_id")
    for title in titles:
        query = _trigram_query(norm_key(title))
        if query is None:
            continue
        cursor = index.execute(
            "SELECT r.record_id AS record_id, r.title_zh AS title_zh, bm25(titles_fts) AS s "
            "FROM titles_fts JOIN records r ON r.rid = titles_fts.rid "
            "WHERE titles_fts MATCH ? AND titles_fts.which = 'zh' ORDER BY s, r.record_id",
            (query,),
        )
        for row in cursor:
            rid = row["record_id"] if isinstance(row, sqlite3.Row) else row[0]
            if rid in member_ids:
                continue
            wid = work_of.get(rid, rid) if work_of is not None else rid
            if wid == own or wid in seen_works:
                continue
            seen_works.add(wid)
            neighbours.append({"work_id": wid, "record_id": rid, "title": row[1]})
            if len(neighbours) >= k:
                break
        if len(neighbours) >= k:
            break
    ncl = []
    for record in allowed_ncl_records:
        if record["record_id"] in member_ids:
            continue
        best = max(
            (sim(t, title) for t in _ncl_titles(record) for title in titles),
            default=0.0,
        )
        if best >= 0.8:
            ncl.append({"record_id": record["record_id"], "title": _ncl_titles(record)[0], "sim": best})
    ncl.sort(key=lambda item: (-item["sim"], item["record_id"]))
    return {
        "work_id": own,
        "members": sorted(member_ids),
        "ndltd_neighbours": neighbours[:k],
        "ncl_candidates": ncl,
    }


def _describe(row: Mapping) -> str:
    if "titles" in row or row.get("source") == "ncl":
        return " | ".join(
            str(x)
            for x in (
                row["record_id"],
                " / ".join(row.get("titles") or [row.get("title") or ""]),
                "、".join(row.get("authors") or ()),
                row.get("year"),
                row.get("venue") or "(no 502)",
            )
        )
    return " | ".join(
        str(x)
        for x in (
            row["record_id"],
            row.get("title_zh") or row.get("title_en") or "",
            row.get("author") or "",
            f"學年 {row.get('year')}",
            f"{row.get('school') or ''}{row.get('dept') or ''}",
        )
    )


def audit_report(sample, works, index, allowed_ncl_records, work_of=None) -> str:
    """Markdown worksheet plus a CSV skeleton (work_id,row_id,verdict)."""

    lines = ["# ER audit worksheet", ""]
    csv_rows = ["work_id,row_id,verdict"]
    for n, wid in enumerate(sample, 1):
        rows = works[wid]
        screen = missed_duplicate_candidates(
            {"work_id": wid, "members": rows}, index, allowed_ncl_records, work_of=work_of
        )
        lines += [f"## {n}. {wid}", "", "(a) Members: same work? y/n per row", ""]
        for row in sorted(rows, key=lambda r: r["record_id"]):
            lines.append(f"- [ ] {_describe(row)}")
            csv_rows.append(f"{wid},{row['record_id']},")
        lines += ["", "(b) Nearest non-members: same work as this one? y/n", ""]
        for item in screen["ndltd_neighbours"]:
            lines.append(f"- [ ] {item['record_id']} ({item['work_id']}) | {item['title']}")
            csv_rows.append(f"{wid},{item['record_id']},")
        for item in screen["ncl_candidates"]:
            lines.append(f"- [ ] {item['record_id']} | {item['title']} | sim {item['sim']}")
            csv_rows.append(f"{wid},{item['record_id']},")
        if not screen["ndltd_neighbours"] and not screen["ncl_candidates"]:
            lines.append("- (none)")
        lines.append("")
    lines += ["## CSV skeleton", "", "```csv", *csv_rows, "```", ""]
    return "\n".join(lines)


# --- NCL records from an allowed manifest --------------------------------

def load_ncl_records(snapshot_root, keys: Iterable[str]) -> list[dict]:
    """NCL records from exactly the named snapshot keys (``<root>/ncl/<key>.json``);
    never a directory glob. Deduplicated by record_id, first occurrence kept."""

    root = Path(snapshot_root) / "ncl"
    out: dict[str, dict] = {}
    for key in dict.fromkeys(keys):
        if not (isinstance(key, str) and len(key) == 32 and all(c in "0123456789abcdef" for c in key)):
            raise ValueError(f"bad snapshot key: {key!r}")
        payload = json.loads((root / f"{key}.json").read_text(encoding="utf-8"))
        if payload.get("status") != "hit":
            continue
        for item in payload.get("records") or ():
            raw = item.get("raw") if isinstance(item.get("raw"), dict) else {}
            titles = [t for t in raw.get("titles") or () if isinstance(t, str) and t.strip()]
            if not titles and item.get("title"):
                titles = [item["title"]]
            out.setdefault(
                str(item["record_id"]),
                {
                    "record_id": str(item["record_id"]),
                    "titles": titles,
                    "authors": list(item.get("authors") or ()),
                    "year": item.get("year"),
                    "venue": item.get("venue"),
                    "is_thesis": bool(raw.get("is_thesis", item.get("type") == "thesis")),
                },
            )
    return list(out.values())


__all__ = [
    "attach_ncl",
    "audit_report",
    "audit_sample",
    "load_ncl_records",
    "members",
    "missed_duplicate_candidates",
    "remap",
    "resolve_index",
    "resolve_ndltd",
    "work_id",
]
