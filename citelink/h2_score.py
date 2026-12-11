"""H2 support predicates, score s(c) and decision table.

Reads only a frozen-linker support map (``SupportMap.to_dict`` shape):
``channels`` and ``elements[e]["records"]``.  The witness lists,
``full_tuple`` (including the geography flag) and every other field are never
read for a verdict.  No data root, no network, no linker call.
"""

from __future__ import annotations

from collections.abc import Sequence

from citelink.linker import LinkerConfig
from citelink.stats import conformal_threshold

ELEMENTS = ("title", "author", "year", "venue")
H2_LINKER_CONFIG = LinkerConfig(top_k=1_000_000)  # the only registered deviation from LinkerConfig
BETAS = (0.01, 0.025)

SEARCH_OK = frozenset({"hit", "no_match"})
REQUIRED_CHANNELS = ("ndltd", "ncl")

UNPARSED = "Warning – unparsed"
NO_EVIDENCE = "Warning – no evidence"
PASSED = "Passed"
COMPOSITE = "Suspected composite"
UNSUPPORTED = "Unsupported (searched)"
PARTIAL = "Warning – partial match"

VERDICT_CLASSES = {
    PASSED: "passed",
    COMPOSITE: "accuse",
    UNSUPPORTED: "accuse",
    UNPARSED: "warning",
    NO_EVIDENCE: "warning",
    PARTIAL: "warning",
}


def supports(sm: dict) -> dict[str, dict[str, float]]:
    """Return record_id -> {element: score} from the support lists."""
    out: dict[str, dict[str, float]] = {}
    elements = sm.get("elements") or {}
    for element in ELEMENTS:
        for hit in (elements.get(element) or {}).get("records") or ():
            cover = out.setdefault(hit["record_id"], {})
            score = float(hit["score"])
            if score > cover.get(element, float("-inf")):
                cover[element] = score
    return out


def search_succeeded(sm: dict) -> bool:
    """Both required channels (ndltd, ncl) returned hit or no_match."""
    channels = sm.get("channels") or {}
    return all(channels.get(name) in SEARCH_OK for name in REQUIRED_CHANNELS)


def passed(sup: dict[str, dict[str, float]]) -> bool:
    """Some record supports title, author and year."""
    return any({"title", "author", "year"} <= cover.keys() for cover in sup.values())


def best1(sup: dict[str, dict[str, float]]) -> int:
    """Largest number of elements one record supports."""
    return max((len(cover) for cover in sup.values()), default=0)


def split_sets(sup: dict[str, dict[str, float]]) -> tuple[set[str], set[str]]:
    """Return (records supporting the title, records supporting the author)."""
    title = {rid for rid, cover in sup.items() if "title" in cover}
    author = {rid for rid, cover in sup.items() if "author" in cover}
    return title, author


def score(sm: dict) -> float:
    """Split-evidence score s(c)."""
    sup = supports(sm)
    title_ids, author_ids = split_sets(sup)
    if not title_ids or not author_ids or title_ids & author_ids or best1(sup) >= 3:
        return 0.0
    best = 0.0
    for rt in title_ids:
        for ra in author_ids:
            a, b = sup[rt], sup[ra]
            union = [e for e in ELEMENTS if e in a or e in b]
            q = sum(max(a.get(e, 0.0), b.get(e, 0.0)) for e in union) / len(union)
            best = max(best, len(union) - 1 + q)
    return round(best, 4)


def distinct_works(sup: dict[str, dict[str, float]]) -> int:
    """Distinct catalog record ids supporting >= 1 element."""
    return sum(1 for cover in sup.values() if cover)


def verdict(parse_ok: bool, sm: dict | None, s: float, t: float) -> str:
    """Decision table, rows in order."""
    if not parse_ok:
        return UNPARSED
    if sm is None:
        raise ValueError("support map is required when parse_ok is True")
    if not search_succeeded(sm):
        return NO_EVIDENCE
    sup = supports(sm)
    if passed(sup):
        return PASSED
    if s > t:
        return COMPOSITE if distinct_works(sup) >= 2 else UNSUPPORTED
    return PARTIAL


def verdict_class(v: str) -> str:
    """passed | accuse | warning (the input of stats.h2_decision)."""
    return VERDICT_CLASSES[v]


def threshold(cal_scores: Sequence[float], beta: float) -> float:
    """stats.conformal_threshold after asserting beta is a registered value."""
    if beta not in BETAS:
        raise ValueError("beta must be the registered value (0.01 or 0.025)")
    return conformal_threshold(cal_scores, beta)
