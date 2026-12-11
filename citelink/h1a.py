"""H1a evaluation contract: gold, mask, components, validation, evaluation, power, package.

This module computes no method, comparator or baseline ranking: those come from
P9 (``attribution``), P8 (the CiteTracer adapter) and the linker, and reach
``evaluate`` only after ``validate_rankings`` has passed on every one of them.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from . import custody, stats
from .fieldeq import item_id as _item_id
from .normalize import norm_key

PRIMARY = "composite_exact"  # fixed primary metric; not configurable
ELEMENTS = ("title", "author", "year", "venue")
B_BOOT = 10000
CONF = 0.975
MARGIN = 0.10
H1A_PACKAGE_ID = "h1a"
PACKAGE_FILES = (
    "composites-test.jsonl", "items-test.jsonl", "item-map.json", "pools.json", "gold.json", "mask.json",
    "components.json", "ambiguity.json", "recombination-test.jsonl", "works.json", "evidence-manifest.json",
)

Key = tuple[str, str]


# --- small helpers -------------------------------------------------------------

def nested(flat: Mapping[Key, object]) -> dict[str, dict[str, object]]:
    """{(cid, e): v} -> {cid: {e: v}} (serialization and fixture comparison)."""

    out: dict[str, dict[str, object]] = {}
    for (cid, e), value in flat.items():
        out.setdefault(cid, {})[e] = value
    return out


def flat(nest: Mapping[str, Mapping[str, object]]) -> dict[Key, object]:
    return {(cid, e): v for cid, per in nest.items() for e, v in per.items()}


def _gold_of(gold, cid: str, e: str) -> list[str]:
    if (cid, e) in gold:
        return list(gold[(cid, e)])
    return list(gold.get(cid, {}).get(e, []))


# --- gold, mask, primary set -------------------------------

def gold_sets(composites, work_of, members, native=False) -> dict[Key, list[str]]:
    """G_e = NDLTD members of work_of(donor); native = every member incl. attached NCL rows."""

    out: dict[Key, list[str]] = {}
    for c in composites:
        for e in ELEMENTS:
            work = work_of[c["donors"][e]]
            ids = members.get(work, [])
            if not native:
                ids = [r for r in ids if r.startswith("ndltd:")]
            out[(c["composite_id"], e)] = sorted(ids)
    return out


def element_mask(pools, gold) -> list[Key]:
    """M = {(c, e): G_e ∩ P_c ≠ ∅}, composites in ID order, elements in title/author/year/venue order."""

    out = []
    for cid in sorted(pools):
        pool = set(pools[cid])
        for e in ELEMENTS:
            if pool & set(_gold_of(gold, cid, e)):
                out.append((cid, e))
    return out


def primary_set(mask) -> list[str]:
    """M_c: composites with all four elements in M."""

    per: dict[str, set] = defaultdict(set)
    for cid, e in mask:
        per[cid].add(e)
    return sorted(cid for cid, es in per.items() if es >= set(ELEMENTS))


# --- components ----------------------------------------------------

class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def components(composites, mask=None) -> dict:
    """Host–work components; raises ValueError naming the work when any work donates to > 1 composite."""

    reuse: Counter = Counter()
    uf = _UnionFind()
    host_of: dict[str, str] = {}
    for c in composites:
        cid = c["composite_id"]
        host = f"h:{c['host_doc_id']}"
        host_of[cid] = host
        uf.find(host)
        for work in sorted(set(c["works"].values())):
            reuse[work] += 1
            uf.union(host, work)
    reused = sorted(w for w, n in reuse.items() if n > 1)
    if reused:
        raise ValueError(f"donor work reused (zero reuse): {reused[0]} donates to {reuse[reused[0]]} composites")
    members: dict[str, list[str]] = defaultdict(list)
    for node in list(uf.parent):
        members[uf.find(node)].append(node)
    members = {root: sorted(nodes) for root, nodes in members.items()}
    component_id = {root: nodes[0] for root, nodes in members.items()}  # smallest node ID
    out = {
        "component_of_composite": {cid: component_id[uf.find(h)] for cid, h in sorted(host_of.items())},
        "members": {component_id[root]: nodes for root, nodes in sorted(members.items(), key=lambda kv: component_id[kv[0]])},
        "reuse_counts": dict(sorted(reuse.items())),
    }
    if mask is not None:
        primary = set(primary_set(mask))
        elements: Counter = Counter()
        comps_primary: Counter = Counter()
        for cid, _ in mask:
            elements[out["component_of_composite"][cid]] += 1
        for cid in primary:
            comps_primary[out["component_of_composite"][cid]] += 1
        order = list(out["members"])
        out["primary_counts"] = {k: elements.get(k, 0) for k in order}
        out["primary_composites"] = {k: comps_primary.get(k, 0) for k in order}
        out["components_with_primary"] = sum(1 for k in order if comps_primary.get(k, 0) > 0)
    return out


def _component_map(comps) -> dict[str, str]:
    return dict(comps["component_of_composite"]) if "component_of_composite" in comps else dict(comps)


# --- value ambiguity, difficulty, pool recall ---------------

def _shares(e: str, values: Mapping, record: Mapping) -> bool:
    if e == "title":
        return norm_key(record.get("title_zh") or "") == norm_key(values["title"])
    if e == "author":
        return norm_key(record.get("author") or "") == norm_key(values["author"])
    if e == "year":
        y = record.get("year")
        return y is not None and values["year"] in (y + 1911, y + 1912)
    return (norm_key(record.get("school") or ""), norm_key(record.get("dept") or "")) == (
        norm_key(values["school"]), norm_key(values["dept"]))


def value_ambiguity(pools, gold, mask, records_by_id, work_of, composites) -> dict:
    """Per (c, e) in M: pool records outside work_of(donor) sharing the composite's value (pool order)."""

    by_id = {c["composite_id"]: c for c in composites}
    out: dict[str, dict] = {}
    for cid, e in mask:
        c = by_id[cid]
        donor_work = work_of[c["donors"][e]]
        sharing = [r for r in pools[cid] if work_of.get(r) != donor_work and _shares(e, c["values"], records_by_id[r])]
        out.setdefault(cid, {})[e] = {
            "records": len(sharing),
            "works": len({work_of.get(r, r) for r in sharing}),
            "sharing": sharing,
        }
    return out


def ambiguity_summary(ambiguity) -> dict:
    """Per type: primary elements, share with >= 1 sharing record, mean sharing records and works."""

    out = {}
    for e in ELEMENTS:
        cells = [per[e] for per in ambiguity.values() if e in per]
        n = len(cells)
        out[e] = {
            "n": n,
            "with_sharing": sum(c["records"] >= 1 for c in cells),
            "share_ge1": (sum(c["records"] >= 1 for c in cells) / n) if n else None,
            "mean_records": (sum(c["records"] for c in cells) / n) if n else None,
            "mean_works": (sum(c["works"] for c in cells) / n) if n else None,
        }
    return out


def _ranking(rankings, cid: str, e: str) -> list[str]:
    if (cid, e) in rankings:
        return list(rankings[(cid, e)])
    return list(rankings.get(cid, {}).get(e, []))


def difficulty(pools, gold, mask, comparator_rankings) -> dict:
    """Non-gold records ranked ahead of the first gold by the comparator (whole list when absent); share >= 5.

    ``pools`` is accepted for interface symmetry and not read: the count uses the comparator list only.
    """

    per_element: dict[str, dict[str, int]] = {}
    per_type: dict[str, list[int]] = defaultdict(list)
    for cid, e in mask:
        g = set(_gold_of(gold, cid, e))
        ranked = _ranking(comparator_rankings, cid, e)
        pos = next((i for i, r in enumerate(ranked) if r in g), len(ranked))
        per_element.setdefault(cid, {})[e] = pos
        per_type[e].append(pos)
    summary = {}
    for e in ELEMENTS:
        v = per_type.get(e, [])
        n = len(v)
        summary[e] = {
            "n": n,
            "mean_ahead": (sum(v) / n) if n else None,
            "share_ge1": (sum(x >= 1 for x in v) / n) if n else None,
            "share_ge5": (sum(x >= 5 for x in v) / n) if n else None,
        }
    return {"per_type": summary, "per_element": per_element}


def pool_recall(pools, gold, composites) -> dict:
    """Per type |{c: G_e ∩ P ≠ ∅}| / |composites|, rank of the first gold record, mask weights."""

    ids = sorted(c["composite_id"] if isinstance(c, Mapping) else c for c in composites)
    hits: Counter = Counter()
    first_rank: dict[str, dict[str, int | None]] = {}
    for cid in ids:
        pool = list(pools[cid])
        for e in ELEMENTS:
            g = set(_gold_of(gold, cid, e))
            pos = next((i + 1 for i, r in enumerate(pool) if r in g), None)
            first_rank.setdefault(cid, {})[e] = pos
            hits[e] += pos is not None
    total = sum(hits.values())
    return {
        "per_type": {e: [hits[e], len(ids)] for e in ELEMENTS},
        "mask_weights": {e: (hits[e] / total if total else None) for e in ELEMENTS},
        "first_gold_rank": first_rank,
    }


# --- items and structure validation -------------------------

def item_map(composites, manifest_sha256) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in composites:
        cid = c["composite_id"] if isinstance(c, Mapping) else str(c)
        iid = _item_id(manifest_sha256, cid)
        if iid in out:
            raise ValueError(f"item_id collision: {iid}")
        out[iid] = cid
    return dict(sorted(out.items()))


def _by_composite(rankings, item_map=None) -> dict[str, dict]:
    """Rankings keyed by composite_id (translating item_ids through ``item_map``)."""

    if item_map is None:
        return {k: v for k, v in rankings.items()}
    out = {}
    for iid, per in rankings.items():
        if iid not in item_map:
            raise ValueError(f"unknown item_id {iid!r}")
        out[item_map[iid]] = per
    return out


def validate_rankings(rankings, pools, keys, item_map=None) -> None:
    """STRUCTURE ONLY (reads no gold): every key present, lists of pool IDs, no duplicates, nothing outside the pool."""

    if not isinstance(rankings, Mapping):
        raise ValueError("rankings must be a mapping")
    inverse = {cid: iid for iid, cid in item_map.items()} if item_map is not None else None
    if item_map is not None:
        for iid in rankings:
            if iid not in item_map:
                raise ValueError(f"unknown item_id {iid!r}")
    for cid, e in keys:
        if inverse is not None and cid not in inverse:
            raise ValueError(f"composite {cid} has no item_id in the item map")
        rid = inverse[cid] if inverse is not None else cid
        label = f"({rid}, {e})"
        per = rankings.get(rid)
        if not isinstance(per, Mapping) or e not in per:
            raise ValueError(f"missing key {label}")
        ranked = per[e]
        if not isinstance(ranked, list) or not all(isinstance(r, str) for r in ranked):
            raise ValueError(f"not a list of record IDs at {label}")
        if len(set(ranked)) != len(ranked):
            raise ValueError(f"duplicate ID at {label}")
        pool = set(pools[cid])
        outside = [r for r in ranked if r not in pool]
        if outside:
            raise ValueError(f"ID outside the pool at {label}: {outside[0]}")


def all_keys(pools) -> list[Key]:
    return [(cid, e) for cid in sorted(pools) for e in ELEMENTS]


# --- indicators and paired totals ----------------------------

def composite_indicators(rankings, gold, primary) -> dict[str, int]:
    """x_c = Π_e stats.recall_at_k(top-1 list, G_e, k=1); an empty list gives 0."""

    out = {}
    for cid in primary:
        x = 1
        for e in ELEMENTS:
            x *= stats.recall_at_k(_ranking(rankings, cid, e), _gold_of(gold, cid, e), k=1)
        out[cid] = x
    return out


def _element_hit(rankings, gold, cid, e, k) -> int:
    return stats.recall_at_k(_ranking(rankings, cid, e), _gold_of(gold, cid, e), k=k)


def paired_component_totals(method, comparator, gold, mask, comps, unit="composite", k=1):
    """(component order, per-component (a, b) lists); components without entries are left out."""

    comp_of = _component_map(comps)
    grouped: dict[str, list] = defaultdict(list)
    if unit == "composite":
        primary = primary_set(mask)
        xm = composite_indicators(method, gold, primary)
        xc = composite_indicators(comparator, gold, primary)
        for cid in sorted(primary):
            grouped[comp_of[cid]].append((xm[cid], xc[cid]))
    elif unit == "element":
        order = {e: i for i, e in enumerate(ELEMENTS)}
        for cid, e in sorted(mask, key=lambda key: (key[0], order[key[1]])):
            grouped[comp_of[cid]].append((_element_hit(method, gold, cid, e, k), _element_hit(comparator, gold, cid, e, k)))
    else:
        raise ValueError(f"unknown unit {unit!r}")
    component_order = sorted(grouped)
    return component_order, [grouped[c] for c in component_order]


# --- evaluation --------------------------------------------------------

def _frac(num: int, den: int) -> dict:
    return {"num": num, "den": den, "value": (num / den) if den else None}


def _element_rows(rankings, gold, mask, all_keys_list) -> dict:
    rows = {}
    for k in (1, 5):
        hits = {key: _element_hit(rankings, gold, key[0], key[1], k) for key in mask}
        row = {"micro": _frac(sum(hits.values()), len(hits))}
        for e in ELEMENTS:
            sub = [v for (cid, el), v in hits.items() if el == e]
            row[e] = _frac(sum(sub), len(sub))
        ta = [v for (cid, el), v in hits.items() if el in ("title", "author")]
        row["title_author"] = _frac(sum(ta), len(ta))
        masked = set(mask)
        all_hits = sum(hits[key] for key in all_keys_list if key in masked)  # pool misses score 0
        row["all_elements"] = _frac(all_hits, len(all_keys_list))
        rows[f"k{k}"] = row
    return rows


def _rankings_and_flags(obj, item_map):
    """A method/baseline output: plain rankings, or {"rankings":..., "fallback": {...}}."""

    if isinstance(obj, Mapping) and "rankings" in obj and isinstance(obj["rankings"], Mapping):
        rankings = _by_composite(obj["rankings"], item_map)
        flags = obj.get("fallback") or {}
        flags = _by_composite(flags, item_map) if item_map is not None and flags else dict(flags)
        return rankings, flags
    return _by_composite(obj, item_map), {}


def evaluate(method, comparators: dict, baseline, gold, mask, comps, seed, item_map=None, *, pools=None, validated=False) -> dict:
    """Primary (composite exact assignment), superiority decision, baseline row, secondaries, difficulty.

    Refuses to run unless ``validated=True`` (the caller validated every input file)
    or ``pools`` is given, in which case every input is structure-validated first.
    """

    if not validated:
        if pools is None:
            raise RuntimeError("evaluate requires a prior structure validation of every input (validate_rankings)")
        keys = all_keys(pools)
        validate_rankings(_rankings_and_flags(method, None)[0], pools, keys, item_map)
        for name, ranking in comparators.items():
            validate_rankings(_rankings_and_flags(ranking, None)[0], pools, keys, item_map)
        if baseline is not None:
            validate_rankings(_rankings_and_flags(baseline, None)[0], pools, keys, item_map)
    if len(comparators) != 2:
        raise ValueError("the decision needs exactly two comparators")
    method_r, _ = _rankings_and_flags(method, item_map)
    comp_r = {name: _rankings_and_flags(r, item_map)[0] for name, r in comparators.items()}
    comp_of = _component_map(comps)
    composites_all = sorted(comp_of)
    keys_all = [(cid, e) for cid in composites_all for e in ELEMENTS]
    primary = primary_set(mask)
    if not primary:
        raise ValueError("empty primary set")
    xm = composite_indicators(method_r, gold, primary)
    result: dict = {
        "primary": PRIMARY,
        "n_primary_composites": len(primary),
        "n_components_with_primary": len({comp_of[c] for c in primary}),
        "method": {"composite_exact": _frac(sum(xm.values()), len(primary))},
        "comparators": {},
        "seed": seed,
    }
    for name, ranking in comp_r.items():
        xc = composite_indicators(ranking, gold, primary)
        order, totals = paired_component_totals(method_r, ranking, gold, mask, comps, unit="composite")
        boot = stats.paired_bootstrap(totals, B=B_BOOT, seed=seed, conf=CONF)
        score = sum(xc.values()) / len(primary)
        result["comparators"][name] = {
            "composite_exact": _frac(sum(xc.values()), len(primary)),
            "delta": boot["delta"],
            "lb_one_sided": boot["lb_one_sided"],
            "ci_low": boot["ci_low"],
            "ci_high": boot["ci_high"],
            "superior": boot["lb_one_sided"] > 0,
            "delta_ge_010": boot["delta"] >= MARGIN - 1e-12,
            "ceiling_1_minus_C": 1 - score,
            "n_components": boot["n_components"],
        }
    result["decision"] = {
        "rule": "supported iff lb_one_sided > 0 for both comparators (one-sided 97.5%, Bonferroni over two)",
        "supported": all(row["superior"] for row in result["comparators"].values()),
    }
    if baseline is not None:
        base_r, fallback = _rankings_and_flags(baseline, item_map)
        xb = composite_indicators(base_r, gold, primary)
        result["baseline"] = {
            "name": "equality_join",
            "composite_exact": _frac(sum(xb.values()), len(primary)),
            "delta_method_minus_baseline": (sum(xm.values()) - sum(xb.values())) / len(primary),
            "fallback_primary": _frac(sum(bool(fallback.get(c)) for c in primary), len(primary)),
            "fallback_all": _frac(sum(bool(fallback.get(c)) for c in composites_all), len(composites_all)),
        }
    secondaries = {"method": _element_rows(method_r, gold, mask, keys_all)}
    for name, ranking in comp_r.items():
        secondaries[name] = _element_rows(ranking, gold, mask, keys_all)
        for k in (1, 5):
            _, totals = paired_component_totals(method_r, ranking, gold, mask, comps, unit="element", k=k)
            boot = stats.paired_bootstrap(totals, B=B_BOOT, seed=seed, conf=CONF)
            secondaries[name][f"k{k}"]["paired_element_unit"] = {"delta": boot["delta"], "lb_one_sided": boot["lb_one_sided"]}
    all_composite = {"method": _frac(sum(composite_indicators(method_r, gold, primary).values()), len(composites_all))}
    for name, ranking in comp_r.items():
        all_composite[name] = _frac(sum(composite_indicators(ranking, gold, primary).values()), len(composites_all))
    secondaries["all_composite_accuracy"] = all_composite
    secondaries["retired_top5_element_micro"] = {name: rows["k5"]["micro"] for name, rows in secondaries.items() if isinstance(rows, dict) and "k5" in rows}
    result["secondaries"] = secondaries
    result["difficulty"] = {name: difficulty(None, gold, mask, ranking)["per_type"] for name, ranking in comp_r.items()}
    return result


# --- power -------------------------------------------------------------

DEFAULT_GRID = tuple(
    {"p1": p1, "p2": p2, "delta": d, "rho": rho, "kappa": kappa}
    for p2 in (0.75, 0.84, 0.90)
    for p1 in (0.16, p2)
    for d in (0.0, 0.05, 0.10, 0.15)
    for rho in (0.0, 0.3)
    for kappa in (1.0, 0.5)
)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def simulate_indicators(structure: Sequence[int], p1, p2, q, rho, kappa, rng: random.Random) -> list[list[tuple[int, int, int]]]:
    """One dataset: per-component and per-composite (b1, b2, m) under the joint simulation law."""

    sr, s1r = math.sqrt(rho), math.sqrt(1.0 - rho)
    sk, s1k = math.sqrt(kappa), math.sqrt(1.0 - kappa)
    out = []
    for size in structure:
        z_h = rng.gauss(0.0, 1.0)
        comp = []
        for _ in range(size):
            z_c = sr * z_h + s1r * rng.gauss(0.0, 1.0)
            w_c = sk * z_c + s1k * rng.gauss(0.0, 1.0)
            u, v = _phi(z_c), _phi(w_c)
            comp.append((int(u < p1), int(u < p2), int(v < q)))
        out.append(comp)
    return out


def _structure(structure) -> list[int]:
    if isinstance(structure, Mapping):
        if "primary_composites" in structure:
            structure = structure["primary_composites"]
        sizes = [structure[k] for k in sorted(structure)]
    else:
        sizes = list(structure)
    return [int(s) for s in sizes if s > 0]


def power_cell(sizes: Sequence[int], cell: Mapping, seed: int, datasets=300, B=1000) -> dict:
    p1, p2, delta, rho, kappa = cell["p1"], cell["p2"], cell["delta"], cell["rho"], cell["kappa"]
    q = p2 + delta
    row = {**cell, "q": q}
    if q > 1 + 1e-12:
        return {**row, "infeasible": True}
    rng = random.Random(f"{seed}:{p1}:{p2}:{delta}:{rho}:{kappa}")
    n1 = n2 = both = big = 0
    for _ in range(datasets):
        data = simulate_indicators(sizes, p1, p2, q, rho, kappa, rng)
        boot_seed = rng.getrandbits(63)
        t1 = [[(m, b1) for b1, _, m in comp] for comp in data]
        t2 = [[(m, b2) for _, b2, m in comp] for comp in data]
        r1 = stats.paired_bootstrap(t1, B=B, seed=boot_seed, conf=CONF)
        r2 = stats.paired_bootstrap(t2, B=B, seed=boot_seed, conf=CONF)
        a, b = r1["lb_one_sided"] > 0, r2["lb_one_sided"] > 0
        n1 += a
        n2 += b
        both += a and b
        big += r2["delta"] >= MARGIN - 1e-12
    return {**row, "infeasible": False, "datasets": datasets, "B": B,
            "P_lb1": n1 / datasets, "P_lb2": n2 / datasets, "P_both": both / datasets, "P_delta2_ge_010": big / datasets}


def power_table(structure, seed, grid=DEFAULT_GRID, datasets=300, B=1000) -> dict:
    """Power on the sealed primary-composite structure; rates hypothetical; infeasible cells labeled."""

    sizes = _structure(structure)
    cells = [power_cell(sizes, cell, seed, datasets=datasets, B=B) for cell in grid]
    return {
        "seed": seed,
        "n_components": len(sizes),
        "n_primary_composites": sum(sizes),
        "datasets": datasets,
        "B": B,
        "conf": CONF,
        "cells": cells,
    }


# --- also-reported tables -------------------------------------------------

def floor_and_native_tables(llm_rankings, floor_rankings, gold, mask, primary=None, native_rankings=None, gold_native=None, composites=None) -> dict:
    """Recombination floor (same pools and gold, recombination renders) and native-retrieval recall@5 (descriptive)."""

    primary = primary if primary is not None else primary_set(mask)
    out: dict = {"floor": {}, "native": {}}
    for name, floor in (floor_rankings or {}).items():
        llm = llm_rankings.get(name)
        f_x = composite_indicators(floor, gold, primary)
        row = {"composite_exact_floor": _frac(sum(f_x.values()), len(primary))}
        for k in (1, 5):
            row[f"element_k{k}_floor"] = _frac(sum(_element_hit(floor, gold, c, e, k) for c, e in mask), len(mask))
        if llm is not None:
            l_x = composite_indicators(llm, gold, primary)
            row["composite_exact_llm"] = _frac(sum(l_x.values()), len(primary))
            row["llm_minus_floor"] = (sum(l_x.values()) - sum(f_x.values())) / len(primary) if primary else None
        out["floor"][name] = row
    if native_rankings:
        ids = sorted(composites) if composites is not None else sorted({k[0] for k in gold_native})
        for name, ranking in native_rankings.items():
            row = {}
            for e in ELEMENTS:
                cells = [(cid, e) for cid in ids if _gold_of(gold_native, cid, e)]
                row[e] = _frac(sum(stats.recall_at_k(_ranking(ranking, c, el)[:5], _gold_of(gold_native, c, el), k=5) for c, el in cells), len(cells))
            out["native"][name] = row
    return out


# --- package -------------------------------------------------------------

def package_manifest(paths, base=None) -> dict:
    """SHA-256 and size of every file; which package files are missing."""

    files = []
    for path in paths:
        path = Path(path)
        name = path.resolve().relative_to(Path(base).resolve()).as_posix() if base is not None else path.name
        files.append({"path": name, "sha256": custody.sha256_file(path), "bytes": path.stat().st_size})
    files.sort(key=lambda f: f["path"])
    names = {Path(f["path"]).name for f in files}
    return {
        "package_id": H1A_PACKAGE_ID,
        "files": files,
        "missing_required": [n for n in PACKAGE_FILES if n not in names],
    }


def seal_package(paths, base, out_tar) -> str:
    """custody.seal of the files (package ID ``h1a``); refuses when a required file is missing."""

    manifest = package_manifest(paths, base)
    if manifest["missing_required"]:
        raise ValueError(f"package incomplete: {manifest['missing_required']}")
    return custody.seal([Path(p) for p in paths], Path(base), Path(out_tar), H1A_PACKAGE_ID)


__all__ = [
    "DEFAULT_GRID",
    "ELEMENTS",
    "PRIMARY",
    "all_keys",
    "ambiguity_summary",
    "components",
    "composite_indicators",
    "difficulty",
    "element_mask",
    "evaluate",
    "flat",
    "floor_and_native_tables",
    "gold_sets",
    "item_map",
    "nested",
    "package_manifest",
    "paired_component_totals",
    "pool_recall",
    "power_cell",
    "power_table",
    "primary_set",
    "seal_package",
    "simulate_indicators",
    "validate_rankings",
    "value_ambiguity",
]
