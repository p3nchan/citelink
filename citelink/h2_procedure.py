"""H2 procedure runner, dev feasibility check and freeze record.

Per item: parse (ditto carry, the collector's rule) → ``Linker.link`` in replay with
``H2_LINKER_CONFIG`` → ``h2_score.score`` → ``h2_score.verdict``.  Replay only: a
snapshot miss is an adapter ``error`` and surfaces as Warning – no evidence.

Firewall: nothing here prints a citation string, a parsed field or a record.  The
``__main__`` dev check prints counts only.  Support maps are written only for dev
items under ``DATA_ROOT/runs/``, for cal items under ``DATA_ROOT/h2-corpus/runs/``
with ``g2c_registered=True``, and for test items inside an opened ``h2`` package.
No cal/test/endoi item runs before ``procedure-record.json`` exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from . import custody
from .adapters import DoiOrgAdapter, NclAdapter, OpenAlexAdapter, SnapshotStore
from .h2_collect import Item, _carried, _is_dev_eligible, _read_rows
from .h2_score import (
    BETAS,
    H2_LINKER_CONFIG,
    best1,
    passed,
    score,
    search_succeeded,
    split_sets,
    supports,
    threshold,
    verdict,
    verdict_class,
)
from .linker import Linker, ParsedCitation
from .ndltd import NdltdIndex

N_COMPOSITES = 100
MISSING = "missing"
HOLDOUT_KINDS = frozenset({"cal", "test", "endoi"})
PACKAGE_ID = "h2-procedure"
_TZ = ZoneInfo("Asia/Taipei")


class ProcedureError(Exception):
    """A custody or firewall rule refuses the run."""


# --------------------------------------------------------------------------
# Linker and document sets


def make_linker(snapshot_root: Path, *, ndltd_db: Path | None = None) -> Linker:
    """Frozen linker in replay against ``snapshot_root`` (one shared replay store)."""
    store = SnapshotStore(Path(snapshot_root), "replay")
    return Linker(
        NdltdIndex(ndltd_db),
        OpenAlexAdapter(store),
        DoiOrgAdapter(store),
        H2_LINKER_CONFIG,
        ncl=NclAdapter(store),
    )


def _dev_ids(splits: dict) -> list[str]:
    return sorted(str(entry["doc_id"]) for entry in splits["dev"])


def qa_docs(splits: dict) -> list[str]:
    return random.Random(f"{splits['seed']}:genqa").sample(_dev_ids(splits), 10)


def non_qa_docs(splits: dict) -> list[str]:
    qa = set(qa_docs(splits))
    return [doc_id for doc_id in _dev_ids(splits) if doc_id not in qa]


def dev_rows(data_root: Path, doc_ids: Iterable[str]) -> tuple[list[Item], int]:
    """Parser-eligible dev items of ``doc_ids`` and the count of eligible rows that fail to parse."""
    items: list[Item] = []
    unparsed = 0
    for doc_id in sorted(doc_ids):
        rows = _read_rows(data_root, doc_id)
        for row, fields in zip(rows, _carried(rows)):
            if _is_dev_eligible(row, fields):
                items.append(("dev", doc_id, int(row["idx"])))
            elif row.get("class") == "zh_thesis" and row.get("doi") in (None, ""):
                unparsed += 1
    return items, unparsed


# --------------------------------------------------------------------------
# Runner


def item_id(item: Item) -> str:
    kind, doc_id, idx = item
    return f"{kind}:{doc_id}#{int(idx):03d}"


def band(year: object) -> str:
    if isinstance(year, bool) or not isinstance(year, int):
        return "unknown"
    return "pre_index" if year <= 2013 else "index"


def _citation(row: dict, fields: dict, cid: str) -> ParsedCitation:
    augmented = dict(row)
    augmented.update(fields)
    augmented["cid"] = cid
    return ParsedCitation.from_dict(augmented)


def _evaluate(cid: str, fields: dict | None, row: dict, linker: Linker, t: float,
              kind: str = "") -> dict:
    if fields is None:
        sm = None
        if kind == "endoi" and row.get("doi"):
            # EN-DOI control whose parse failed: its DOI lookups were collected (h2_collect
            # endoi_queries), so the linker still replays them on the DOI alone; the H2
            # verdict stays Warning – unparsed (the map feeds only the EN witness table).
            doi_only = {"doi": row["doi"], "source_type": "en_doi", "lang": "en", "raw": row.get("raw"),
                        "cid": cid}
            sm = linker.link(ParsedCitation.from_dict(doi_only)).to_dict()
        return {"parse_ok": False, "band": "unknown", "channels": dict(sm["channels"]) if sm else {},
                "s": None, "verdict": verdict(False, None, 0.0, t), "support_map": sm}
    sm = linker.link(_citation(row, fields, cid)).to_dict()
    s = score(sm)
    return {
        "parse_ok": True,
        "band": band(fields.get("year")),
        "channels": dict(sm["channels"]),
        "s": s,
        "verdict": verdict(True, sm, s, t),
        "support_map": sm,
    }


def _opened_h2_package(path: Path) -> bool:
    for parent in path.resolve().parents:
        marker = parent / "UNSEALED.json"
        if marker.is_file():
            try:
                record = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            return record.get("state") == "opened" and record.get("package_id") == "h2"
    return False


def _check_store_target(kinds: set[str], out: Path, data_root: Path, g2c_registered: bool) -> None:
    if len(kinds) > 1:
        raise ProcedureError("a stored run holds one item kind")
    kind = next(iter(kinds), "dev")
    resolved = out.resolve()
    root = Path(data_root).resolve()
    if kind == "dev":
        if not resolved.is_relative_to(root / "runs"):
            raise ProcedureError("dev support maps go under DATA_ROOT/runs/")
    elif kind == "cal":
        if not g2c_registered:
            raise ProcedureError("cal support maps are stored only after G2c")
        if not resolved.is_relative_to(root / "h2-corpus" / "runs"):
            raise ProcedureError("cal support maps go under DATA_ROOT/h2-corpus/runs/")
    else:
        if not _opened_h2_package(resolved):
            raise ProcedureError("test support maps are stored only inside the opened h2 package")


def run_items(
    items: Sequence[Item],
    data_root: Path,
    linker: Linker,
    out_support_path: Path | None,
    order_seed: str | None,
    *,
    store: bool,
    g2c_registered: bool = False,
    procedure_record_path: Path | None = None,
    t: float = math.inf,
) -> Iterator[dict]:
    """Yield one result per item (verdict at ``t``; default ∞ = no accusation).

    ``store=True`` streams every result into ``out_support_path`` (written atomically
    when the generator is exhausted); ``store=False`` keeps nothing.
    """
    items = [(str(k), str(d), int(i)) for k, d, i in items]
    kinds = {kind for kind, _, _ in items}
    if kinds & HOLDOUT_KINDS and (
        procedure_record_path is None or not Path(procedure_record_path).is_file()
    ):
        raise ProcedureError("no cal/test item runs before procedure-record.json exists")
    if store:
        if out_support_path is None:
            raise ProcedureError("store=True needs out_support_path")
        _check_store_target(kinds, Path(out_support_path), data_root, g2c_registered)
    elif out_support_path is not None:
        raise ProcedureError("store=False takes no out_support_path")

    by_id = {item_id(item): item for item in items}
    if len(by_id) != len(items):
        raise ValueError("duplicate items")
    order = sorted(by_id)
    if order_seed is not None:
        random.Random(order_seed).shuffle(order)
    # Checks above run at call time; the generator below runs lazily.
    return _run(order, by_id, data_root, linker, out_support_path if store else None, t)


def _run(order, by_id, data_root, linker, out_support_path, t) -> Iterator[dict]:
    stream = None
    temporary: Path | None = None
    if out_support_path is not None:
        out = Path(out_support_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        temporary = out.with_name(f".{out.name}.tmp")
        stream = temporary.open("x", encoding="utf-8")
    try:
        cached: tuple[str, list[dict], list[dict | None]] | None = None
        for iid in order:
            kind, doc_id, idx = by_id[iid]
            if cached is None or cached[0] != doc_id:
                rows = _read_rows(data_root, doc_id)
                cached = (doc_id, rows, _carried(rows))
            _, rows, carried = cached
            position = next((p for p, row in enumerate(rows) if row.get("idx") == idx), None)
            if position is None:
                raise ValueError(f"item not found: {iid}")
            result = {"id": iid, "kind": kind, "doc_id": doc_id, "idx": idx}
            result.update(_evaluate(iid, carried[position], rows[position], linker, t, kind))
            if stream is not None:
                stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":")) + "\n")
            yield result
        if stream is not None:
            stream.close()
            os.replace(temporary, Path(out_support_path))
            stream = None
    finally:
        if stream is not None:
            stream.close()
            temporary.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Dev feasibility


def dev_genuine_scores(splits: dict, data_root: Path, linker: Linker) -> list[float]:
    items, _ = dev_rows(data_root, non_qa_docs(splits))
    return [r["s"] for r in run_items(items, data_root, linker, None, None, store=False)]


def load_dev_composites(path: Path) -> list[dict]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(value, dict):
        value = value["composites"]
    if not isinstance(value, list) or len(value) > N_COMPOSITES:
        raise ValueError(f"dev composites must be a list of at most {N_COMPOSITES}")
    return value


def dev_composites(dev_composites_path: Path, linker: Linker) -> list[dict]:
    """Rendered string → frozen parser → link → score; padded to 100 with ``missing``."""
    results: list[dict] = []
    for entry in load_dev_composites(dev_composites_path):
        cid = str(entry["composite_id"])
        row = {"raw": entry["rendered"], "class": "zh_thesis", "doi": None}
        fields = _carried([row])[0]
        result = {"composite_id": cid, "missing": False}
        result.update(_evaluate(cid, fields, row, linker, math.inf))
        results.append(result)
    while len(results) < N_COMPOSITES:
        results.append({"composite_id": None, "missing": True, "parse_ok": False,
                        "s": None, "verdict": MISSING, "support_map": None})
    return results


def verdict_at(result: dict, t: float) -> str:
    if result.get("missing"):
        return MISSING
    return verdict(result["parse_ok"], result.get("support_map"), result.get("s") or 0.0, t)


def accused(result: dict, t: float) -> bool:
    v = verdict_at(result, t)
    return v != MISSING and verdict_class(v) == "accuse"


def _recall(composite_results: Sequence[dict], t: float) -> float:
    if len(composite_results) > N_COMPOSITES:
        raise ValueError(f"at most {N_COMPOSITES} dev composites")
    return sum(accused(r, t) for r in composite_results) / N_COMPOSITES


def feasibility(dev_scores: Sequence[float], composite_results: Sequence[dict]) -> dict:
    t_dev = {beta: threshold(dev_scores, beta) for beta in (0.025, 0.01)}
    recall = {beta: _recall(composite_results, t) for beta, t in t_dev.items()}
    present = sum(1 for r in composite_results if not r.get("missing"))
    return {
        "m_dev": len(dev_scores),
        "t_dev": t_dev,
        "recall": recall,
        "beta": 0.01 if recall[0.01] >= 0.5 else 0.025,
        "n_composites": N_COMPOSITES,
        "n_missing": N_COMPOSITES - present,
    }


def risk_coverage_curve(dev_items: Sequence[dict], composite_results: Sequence[dict]) -> list[dict]:
    """Dev-only curve; rates over all dev items given (unparsed included)."""
    candidates = {r["s"] for r in dev_items if r.get("s") is not None}
    candidates |= {r["s"] for r in composite_results if r.get("s") is not None}
    n = len(dev_items)
    curve = []
    for t in sorted(candidates) + [math.inf]:
        classes = Counter(verdict_class(verdict_at(r, t)) for r in dev_items)
        curve.append({
            "t": t,
            "dev_accusation_rate": classes["accuse"] / n if n else None,
            "decisive_share": (classes["accuse"] + classes["passed"]) / n if n else None,
            "composite_recall": _recall(composite_results, t),
        })
    return curve


# --------------------------------------------------------------------------
# Freeze record


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_hashes(code_dir: Path) -> dict[str, str]:
    """sha256 of every file under ``code_dir`` (the citelink package), bytecode excluded."""
    root = Path(code_dir)
    out = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        out[path.relative_to(root).as_posix()] = custody.sha256_file(path)
    return out


CLOSURE_DATA = ("data/institutions.json",)
_CLOSURE_SCRIPT = (
    "import json, sys; sys.path.insert(0, sys.argv[1]); import citelink.h2_cli; "
    "print(json.dumps(sorted(m.__file__ for n, m in sys.modules.items() "
    "if (n == 'citelink' or n.startswith('citelink.')) and getattr(m, '__file__', None))))"
)


def h2_closure(code_dir: Path) -> list[str]:
    """citelink files loaded by ``import citelink.h2_cli`` in a fresh interpreter, plus
    CLOSURE_DATA; paths relative to ``code_dir`` (the H2 check scope)."""
    import subprocess

    root = Path(code_dir).resolve()
    out = subprocess.run([sys.executable, "-c", _CLOSURE_SCRIPT, str(root.parent)], check=True,
                         capture_output=True, text=True, cwd=root.parent).stdout
    files = {Path(f).resolve().relative_to(root).as_posix() for f in json.loads(out)}
    return sorted(files | set(CLOSURE_DATA))


def check_code(record: dict, code_dir: Path | None = None) -> None:
    """Refuse unless the running code equals the frozen inventory on the H2 import
    closure (``record["check_scope"]``; every file when the record has no scope)."""
    root = Path(code_dir) if code_dir is not None else Path(__file__).resolve().parent
    frozen = record.get("code_hashes")
    if not isinstance(frozen, dict) or not frozen:
        raise ProcedureError("procedure record has no frozen code inventory")
    listing = "".join(f"{path} {digest}\n" for path, digest in sorted(frozen.items()))
    if record.get("code_digest") != _sha256_bytes(listing.encode("utf-8")):
        raise ProcedureError("code digest differs from the frozen inventory")
    running = code_hashes(root)
    scope = record.get("check_scope")
    paths = set(frozen) | set(running) if scope is None else set(scope)
    changed = sorted(p for p in paths if p not in frozen or frozen.get(p) != running.get(p))
    if changed:
        raise ProcedureError(f"running code differs from the frozen inventory: {', '.join(changed[:5])}")


def _jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value > 0 else "-inf"
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


CAL_MODES = ("labeled", "all_genuine")
ALL_GENUINE_BETA = 0.01


def check_cal_mode(cal_mode, beta) -> None:
    """The one cal_mode rule: a known mode; ``all_genuine`` only at β = 0.01 (h2_certificate doc)."""
    if cal_mode not in CAL_MODES:
        raise ValueError(f"cal_mode must be one of {CAL_MODES}")
    if cal_mode == "all_genuine" and (beta is None or float(beta) != ALL_GENUINE_BETA):
        raise ValueError("cal_mode 'all_genuine' needs the registered procedure beta = 0.01")


def registered_cal_mode(record: dict) -> str:
    """The cal_mode chosen at the procedure freeze; a record without one is refused."""
    cal_mode = record.get("cal_mode")
    if cal_mode is None:
        raise ValueError("the procedure record registers no cal_mode (freeze-procedure --cal-mode)")
    check_cal_mode(cal_mode, record.get("beta"))
    return cal_mode


def procedure_record(
    code_dir: Path,
    beta: float,
    feas: dict,
    corpus_digest: str,
    tool_hash: str,
    *,
    dev_composites_sha256: str | None = None,
    dev_composite_results_sha256: str | None = None,
    dev_composite_ids: Sequence[str] | None = None,
    dev_support_sha256: str | None = None,
    cal_mode: str,
) -> dict:
    if beta not in BETAS or beta != feas["beta"]:
        raise ValueError("beta must be the registered value chosen by the dev check")
    check_cal_mode(cal_mode, beta)
    hashes = code_hashes(code_dir)
    annotate_hash = hashes.get("annotate.py")
    if annotate_hash != tool_hash:
        raise ValueError("tool hash does not match annotate.py")
    listing = "".join(f"{path} {digest}\n" for path, digest in sorted(hashes.items()))
    return _jsonable({
        "schema": "citelink.h2-procedure/1",
        "code_hashes": hashes,
        "code_digest": _sha256_bytes(listing.encode("utf-8")),
        "check_scope": h2_closure(code_dir),
        "linker_config": asdict(H2_LINKER_CONFIG),
        "beta": beta,
        "cal_mode": cal_mode,
        "t_dev": feas["t_dev"],
        "recall": feas["recall"],
        "m_dev": feas["m_dev"],
        "n_composites": feas["n_composites"],
        "n_missing": feas["n_missing"],
        "corpus_digest": corpus_digest,
        "dev_composites_sha256": dev_composites_sha256,
        "dev_composite_results_sha256": dev_composite_results_sha256,
        "dev_composite_ids": sorted(dev_composite_ids) if dev_composite_ids is not None else None,
        "dev_support_sha256": dev_support_sha256,
        "annotate_sha256": annotate_hash,
        "tool_hash": tool_hash,
        "created_at": datetime.now(_TZ).isoformat(timespec="seconds"),
    })


def canonical_bytes(record: dict) -> bytes:
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def write_record(record: dict, out_path: Path, registry_path: Path) -> str:
    data = canonical_bytes(record)
    with Path(out_path).open("xb") as output:
        output.write(data)
    digest = _sha256_bytes(data)
    custody.register(Path(registry_path), PACKAGE_ID, digest)
    return digest


# --------------------------------------------------------------------------
# Dev check (counts only)


def _share(count: int, total: int) -> float | None:
    return round(count / total, 4) if total else None


def dev_summary(results: Sequence[dict], unparsed: int) -> dict:
    n = len(results)
    split = s_pos = n_passed = ok = 0
    best = Counter()
    for r in results:
        sm = r["support_map"]
        sup = supports(sm)
        title_ids, author_ids = split_sets(sup)
        split += bool(title_ids and author_ids and not title_ids & author_ids)
        s_pos += r["s"] > 0
        n_passed += passed(sup)
        ok += search_succeeded(sm)
        best[best1(sup)] += 1
    scores = sorted((r["s"] for r in results), reverse=True)
    return {
        "n": n,
        "unparsed_eligible_rows": unparsed,
        "search_succeeded": ok,
        "passed": n_passed,
        "passed_share": _share(n_passed, n),
        "split": split,
        "split_share": _share(split, n),
        "s_pos": s_pos,
        "s_pos_share": _share(s_pos, n),
        "max_s": scores[0] if scores else None,
        "top_scores": [s for s in scores[:5] if s > 0],
        "best1": {str(k): best[k] for k in sorted(best)},
        "bands": dict(Counter(r["band"] for r in results)),
    }


def dev_check(splits: dict, data_root: Path, linker: Linker, out_dir: Path) -> dict:
    qa = set(qa_docs(splits))
    items, unparsed_all = dev_rows(data_root, _dev_ids(splits))
    _, unparsed_37 = dev_rows(data_root, [d for d in _dev_ids(splits) if d not in qa])
    results = list(run_items(items, data_root, linker, Path(out_dir) / "support.jsonl", None,
                             store=True))
    non_qa = [r for r in results if r["doc_id"] not in qa]
    scores = [r["s"] for r in non_qa]
    report = {
        "qa_docs": sorted(qa),
        "all_47": dev_summary(results, unparsed_all),
        "non_qa_37": dev_summary(non_qa, unparsed_37),
        "t_dev_37": {str(beta): threshold(scores, beta) for beta in (0.025, 0.01)} if scores else None,
    }
    (Path(out_dir) / "dev-check.json").write_text(
        json.dumps(_jsonable(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m citelink.h2_procedure")
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--snapshot-root", type=Path, help="default DATA_ROOT/snapshots (dev store)")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory under DATA_ROOT/runs/")
    args = parser.parse_args(argv)
    snapshot_root = args.snapshot_root or args.data_root / "snapshots"
    if "h2-corpus" in snapshot_root.resolve().parts:
        raise SystemExit("dev check reads the standard store only")
    if args.out_dir.exists():
        raise SystemExit("out dir must be new")
    if not args.out_dir.resolve().is_relative_to((args.data_root / "runs").resolve()):
        raise SystemExit("out dir must be under DATA_ROOT/runs/")
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    os.environ.setdefault("CITELINK_DATA", str(args.data_root))
    args.out_dir.mkdir(parents=True)
    report = dev_check(splits, args.data_root, make_linker(snapshot_root), args.out_dir)
    print(json.dumps(_jsonable(report), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
