"""H1a command-line wiring and package-opening guards.

Run as ``python -m citelink.h1a_cli <cmd>``; this module owns the H1a parser.

Writes only under ``--g2b-dir`` (public, count-level files: hosts, host order, dev
list, generator-QA set, leakage, power, seal record) and ``DATA_ROOT/h1a/``
(everything that names a test composite). No command reads an H2 calibration or
test document, and no command computes linker, comparator, method or baseline
output on test composites before the package is opened.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from . import attribution, composites, custody, entity, h1a, h1a_pool, leakage, linker, render
from .adapters import ConfigError, NclAdapter, SnapshotStore
from .adapters.ncl import _normalize_cql
from .fieldeq import n_diffs, to_pool_record
from .normalize import norm_key
from .parse import parse

ELEMENTS = h1a.ELEMENTS
OUTPUT_NAMES = ("method", "baseline", "comparator1", "citetracer")
COMPARATORS = ("comparator1", "citetracer")
# Deviation C (P8 with a Unicode-preserving normalizer): a post-hoc sensitivity row only.
SENSITIVITY = "citetracer-unicode"
SENSITIVITY_LABEL = "Deviation C, not preregistered (post-hoc sensitivity; not used by the H1a decision)"
ALLOWED_EVIDENCE_SOURCES = ("composite_acquisition", "dev_citation")
QA_HOSTS = 10
DEV_SLOTS, QA_SLOTS, TEST_SLOTS = 4, 3, 2
DEV_LIST_SIZE = 100
TEST_PACKAGE_DIR_FILES = (
    "composites-test.jsonl", "items-test.jsonl", "item-map.json", "pools.json", "gold.json", "mask.json",
    "components.json", "ambiguity.json", "recombination-test.jsonl",
)
G2B_HASHED = ("host-fields.json", "design-h1a.md", "fixture-h1a.json", "fixture-h1a-edges.json")
_PUBLIC_FIELDS = ("record_id", "title_zh", "title_en", "author", "year", "school", "dept", "degree")


class Refused(Exception):
    """A guard of the procedure (or a write-once rule) refused the command."""


# --- context and small I/O helpers -------------------------------------------------

@dataclass
class Ctx:
    data_root: Path
    g2b: Path
    g2a: Path
    h: Path
    index: Path
    snapshot_root: Path
    manifest_sha256: str
    draw_seed: int

    @property
    def markers(self) -> Path:
        return self.h / "markers"

    @property
    def opened(self) -> Path:
        return self.h / "opened"


def _ctx(args) -> Ctx:
    freeze = json.loads(Path(args.freeze).read_text(encoding="utf-8"))
    manifest_sha256, draw_seed = freeze["manifest_sha256"], freeze["draw_seed"]
    if not isinstance(manifest_sha256, str) or not isinstance(draw_seed, int):
        raise ValueError("freeze needs manifest_sha256 (str) and draw_seed (int)")
    data_root = Path(args.data_root)
    g2b = Path(args.g2b_dir)
    return Ctx(
        data_root=data_root,
        g2b=g2b,
        g2a=Path(args.g2a_dir) if args.g2a_dir else g2b.parent / "g2a",
        h=data_root / "h1a",
        index=Path(args.index) if args.index else data_root / "ndltd-index" / "ndltd.sqlite",
        snapshot_root=Path(args.snapshot_root) if args.snapshot_root else data_root / "snapshots",
        manifest_sha256=manifest_sha256,
        draw_seed=draw_seed,
    )


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def _write(path: Path, text: str, *, new: bool) -> None:
    """Atomic write; ``new=True`` refuses an existing file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if new and path.exists():
        raise Refused(f"refusing to overwrite {path}")
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    if new:
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            tmp.unlink()
            raise Refused(f"refusing to overwrite {path}") from exc
        tmp.unlink()
    else:
        os.replace(tmp, path)


def _write_json(path: Path, value, *, new: bool) -> None:
    _write(path, _dumps(value), new=new)


def _write_jsonl(path: Path, rows: Iterable[Mapping], *, new: bool) -> None:
    _write(path, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), new=new)


def _append_jsonl(path: Path, rows: Iterable[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _tag(split: str, reserve_round: int | None, second_pass: bool = False) -> str:
    if second_pass:
        if split != "dev" or reserve_round is not None:
            raise Refused("--second-pass applies to the dev split only")
        return "dev-p2"
    if reserve_round is None:
        return split
    if split != "test":
        raise Refused("--reserve-round applies to the test split only")
    return f"test-r{reserve_round}"


def _args_tag(args) -> str:
    return _tag(args.split, args.reserve_round, bool(getattr(args, "second_pass", False)))


def _tag_order(tag: str) -> tuple:
    """Canonical commit order of selection tags: dev, qa, test, test-r1.., dev-p2."""

    split = _split_of_tag(tag)
    if tag == "dev-p2":
        return (3, 0)
    if split == "test" and tag != "test":
        return (2, int(tag.rsplit("r", 1)[1]))
    return ({"dev": 0, "qa": 1, "test": 2}[split], 0)


def _split_of_tag(tag: str) -> str:
    return tag.split("-", 1)[0]


def _tags(ctx: Ctx, split: str) -> list[str]:
    """The selection tags of a split (test plus its reserve rounds), in round order."""

    out = []
    for path in ctx.h.glob(f"selections-{split}*.jsonl"):
        tag = path.name[len("selections-") : -len(".jsonl")]
        if _split_of_tag(tag) == split:
            out.append(tag)
    return sorted(out, key=_tag_order)


def _splits_json(ctx: Ctx) -> dict:
    return _read_json(ctx.g2a / "split" / "splits.json")


def _dev_ids(ctx: Ctx) -> list[str]:
    return sorted(str(d["doc_id"]) for d in _splits_json(ctx).get("dev") or ())


def _forbidden_ids(ctx: Ctx) -> set[str]:
    s = _splits_json(ctx)
    return {str(d["doc_id"]) for name in ("cal", "test") for d in s.get(name) or ()}


def _qa_hosts(ctx: Ctx) -> list[str]:
    dev = _dev_ids(ctx)
    if len(dev) < QA_HOSTS:
        raise ValueError(f"need >= {QA_HOSTS} dev documents for the generator-QA set, have {len(dev)}")
    return sorted(random.Random(f"{ctx.draw_seed}:genqa").sample(dev, QA_HOSTS))


def _work_of(ctx: Ctx) -> dict[str, str]:
    path = ctx.h / "works.json"
    if not path.exists():
        raise Refused("works.json is missing: run `h1a works` first")
    return _read_json(path)["work_of"]


def _attach(ctx: Ctx) -> dict:
    path = ctx.h / "ncl-attach.json"
    return _read_json(path) if path.exists() else {"attached": {}, "ambiguous": [], "snapshot_keys": [], "records": []}


def _merged_work_of(ctx: Ctx) -> dict[str, str | None]:
    merged: dict[str, str | None] = dict(_work_of(ctx))
    merged.update(_attach(ctx)["attached"])
    return merged


def _connect_ro(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _rows_by_id(ctx: Ctx, record_ids: Iterable[str]) -> dict[str, dict]:
    ids = sorted(set(record_ids))
    out: dict[str, dict] = {}
    connection = _connect_ro(ctx.index)
    try:
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            cursor = connection.execute(
                f"SELECT {', '.join(_PUBLIC_FIELDS)} FROM records WHERE record_id IN ({','.join('?' * len(chunk))})", chunk
            )
            out.update({row["record_id"]: dict(row) for row in cursor})
    finally:
        connection.close()
    missing = [r for r in ids if r not in out]
    if missing:
        raise ValueError(f"record not in the index: {missing[0]}")
    return out


def _public(row: Mapping) -> dict:
    """Method-facing record fields: title_zh, title_en, author, 學年, school, dept, degree."""

    return {
        "record_id": row["record_id"], "title_zh": row.get("title_zh"), "title_en": row.get("title_en"),
        "author": row.get("author"), "學年": row.get("year"), "school": row.get("school"),
        "dept": row.get("dept"), "degree": row.get("degree"),
    }


def _sha256(path: Path) -> str:
    return custody.sha256_file(Path(path))


def _evidence(ctx: Ctx) -> dict:
    path = ctx.h / "evidence-manifest.json"
    return _read_json(path) if path.exists() else {"schema": "citelink.h1a.evidence-manifest/1", "entries": []}


def _ncl_dropped(ctx: Ctx, tag: str) -> dict[str, str]:
    path = ctx.h / f"ncl-filter-{tag}.json"
    if not path.exists():
        raise Refused(f"ncl-filter-{tag}.json is missing: run `h1a ncl-filter` first")
    return _read_json(path)["dropped"]


def _kept_composites(ctx: Ctx, split: str) -> list[dict]:
    """Accepted rendered composites of a split (all rounds) minus NCL-stage drops, works from the current map."""

    work_of = _work_of(ctx)
    out = []
    for tag in _tags(ctx, split):
        path = ctx.h / f"composites-{tag}.jsonl"
        if not path.exists():
            raise Refused(f"composites-{tag}.jsonl is missing: run `h1a render-check` first")
        dropped = _ncl_dropped(ctx, tag)
        out.extend(c for c in _read_jsonl(path) if c["composite_id"] not in dropped)
    return entity.remap(out, work_of)


def _opened_ok(ctx: Ctx) -> bool:
    return (ctx.opened / "UNSEALED.json").is_file()


def _inputs_dir(ctx: Ctx, split: str) -> Path:
    """Where items, pools and the evaluator files of a split are read: test only from the opened package."""

    if split == "test":
        if not _opened_ok(ctx):
            raise Refused("the h1a package has not been opened: test-split runs wait for G3 (`h1a open`)")
        return ctx.opened / "test"
    return ctx.h / split


def _scored(ctx: Ctx) -> Path:
    return ctx.markers / "scored.json"


# --- 1. hosts, works, selection --------------------------------------------------

def cmd_hosts(ctx: Ctx, args) -> int:
    rows, stats = composites.eligible_rows(ctx.index)
    fields = composites.load_host_fields(ctx.g2b / "host-fields.json")
    hosts = composites.inventory_hosts(
        ctx.data_root, ctx.g2a / "split" / "splits.json", ctx.g2a / "ledger-ids.txt",
        ctx.data_root / "crawl" / "manifest.jsonl", fields, rows,
    )
    hosts["eligible_stats"] = stats
    order = composites.host_order(hosts, composites.seed_h(ctx.manifest_sha256), args.n_primary, args.n_reserve)
    _write_json(ctx.g2b / "hosts.json", hosts, new=True)
    _write_json(ctx.g2b / "host-order.json", order, new=True)
    _print({"totals": hosts["totals"], "n_usable": order["n_usable"], "primary": len(order["primary"]),
            "reserve": len(order["reserve"])})
    return 0


def cmd_works(ctx: Ctx, args) -> int:
    work_of = entity.resolve_index(ctx.index)
    payload = {"schema": "citelink.h1a.works/1", "n_records": len(work_of), "n_works": len(set(work_of.values())),
               "work_of": dict(sorted(work_of.items()))}
    _write_json(ctx.h / "works.json", payload, new=True)
    _print({k: payload[k] for k in ("n_records", "n_works")})
    return 0


def _host_plan(ctx: Ctx, split: str, reserve_round: int | None, second_pass: bool = False) -> tuple[list[dict], list[int], list[str]]:
    meta = composites._manifest(ctx.data_root / "crawl" / "manifest.jsonl")
    if split == "dev":
        qa = set(_qa_hosts(ctx))
        ids, slots = [d for d in _dev_ids(ctx) if d not in qa], DEV_SLOTS
        if second_pass:  #: slots 5, 6 on the same hosts, same order
            hosts, skipped = _host_plan(ctx, "dev", None)[0], _host_plan(ctx, "dev", None)[2]
            return hosts, [DEV_SLOTS + 1, DEV_SLOTS + 2], skipped
    elif split == "qa":
        ids, slots = _qa_hosts(ctx), QA_SLOTS
    elif reserve_round is None:
        ids, slots = list(_read_json(ctx.g2b / "host-order.json")["primary"]), TEST_SLOTS
    else:
        plan = ctx.h / f"backfill-{reserve_round}.json"
        if not plan.exists():
            raise Refused(f"backfill-{reserve_round}.json is missing: run `h1a backfill` first")
        ids, slots = list(_read_json(plan)["hosts"]), TEST_SLOTS
    hosts, skipped = [], []
    for doc_id in ids:
        m = meta.get(doc_id) or {}
        if not isinstance(m.get("year"), int):
            skipped.append(doc_id)
            continue
        hosts.append({"doc_id": doc_id, "collection": m.get("collection"), "year": m["year"]})
    return hosts, list(range(1, slots + 1)), skipped


def _committed_tags(ctx: Ctx) -> list[str]:
    tags = [p.name[len("selections-") : -len(".jsonl")] for p in ctx.h.glob("selections-*.jsonl")]
    return sorted(tags, key=_tag_order)


def _rebuild_used_works(ctx: Ctx) -> dict:
    """The shared used_works ledger, derived from every committed selection file (current work IDs)."""

    tags = _committed_tags(ctx)
    works = sorted({w for tag in tags for s in _read_jsonl(ctx.h / f"selections-{tag}.jsonl") for w in s["works"].values()})
    used = {"splits": tags, "works": works, "derived_from": "committed selections", "at": _now()}
    _write_json(ctx.h / "used-works.json", used, new=False)
    return used


def _check_select_order(done: list[str], split: str, tag: str) -> None:
    if tag in done:
        raise Refused(f"selection {tag} already ran")
    need = {"dev": [], "qa": ["dev"], "test": ["dev", "qa"]}[split]
    if tag == "dev-p2":
        need = ["dev"]
    if split == "test" and tag != "test":
        need = ["dev", "qa", "test"] + [f"test-r{n}" for n in range(1, int(tag.rsplit("r", 1)[1]))]
    missing = [t for t in need if t not in done]
    if missing:
        raise Refused(f"selection order is dev -> qa -> test (one used_works); missing: {missing}")


def cmd_select(ctx: Ctx, args) -> int:
    tag = _args_tag(args)
    out = ctx.h / f"selections-{tag}.jsonl"
    if out.exists():
        raise Refused(f"refusing to select twice into {out}")
    used = _rebuild_used_works(ctx)  # recovers the ledger after an interrupted select, without redrawing
    _check_select_order(used["splits"], args.split, tag)
    if tag == "dev-p2":
        n_dev = len(_kept_composites(ctx, "dev"))
        if n_dev >= DEV_LIST_SIZE:
            raise Refused(f"{n_dev} dev composites survive: the second pass runs only when fewer than {DEV_LIST_SIZE} do")
    plan, slots, skipped = _host_plan(ctx, args.split, args.reserve_round, tag == "dev-p2")
    all_rows = composites.load_rows(ctx.index)
    rows, _ = composites.split_eligible(all_rows)
    used_works = set(used["works"])
    selections, controls, tallies = composites.select(
        plan, args.split, rows, _work_of(ctx), used_works, composites.seed_c(ctx.manifest_sha256), slots,
        composites.load_host_fields(ctx.g2b / "host-fields.json"), filter_index=composites.FilterIndex(all_rows),
    )
    for s in selections:
        s["tag"] = tag
    tallies["skipped_hosts_without_year"] = skipped
    # Side files are keyed by tag and rewritten idempotently; the selections file is the single
    # commit point; the ledger is derived from committed selections afterwards (and on every start).
    _write_jsonl(ctx.h / f"controls-{tag}.jsonl", ({**c, "tag": tag} for c in controls), new=False)
    tallies_path = ctx.h / "select-tallies.json"
    all_tallies = _read_json(tallies_path) if tallies_path.exists() else {}
    all_tallies[tag] = tallies
    _write_json(tallies_path, all_tallies, new=False)
    _write_jsonl(out, selections, new=True)
    _rebuild_used_works(ctx)
    _print({"tag": tag, "n_hosts": tallies["n_hosts"], "n_accepted": tallies["n_accepted"],
            "n_unfilled": tallies["n_unfilled"], "reason_classes": tallies["reason_classes"]})
    return 0


# --- 2. rendering -----------------------------------------------------------------

def _style_inputs(ctx: Ctx, host_ids: Iterable[str]) -> tuple[dict, dict]:
    allowed = set(_dev_ids(ctx))
    order_path = ctx.g2b / "host-order.json"
    if order_path.exists():
        order = _read_json(order_path)
        allowed |= set(order["primary"]) | set(order["reserve"])
    forbidden = _forbidden_ids(ctx)
    examples, styles = {}, {}
    for host in sorted(set(host_ids)):
        refs = render.read_style_rows(ctx.data_root, host, allowed, forbidden)
        examples[host] = render.style_examples(refs)
        styles[host] = render.host_style(refs)
    return examples, styles


def cmd_render_prep(ctx: Ctx, args) -> int:
    tag = _args_tag(args)
    selections = _read_jsonl(ctx.h / f"selections-{tag}.jsonl")
    if not selections:
        raise Refused(f"selections-{tag}.jsonl is missing or empty")
    out_dir = ctx.h / "render" / tag
    if args.rerender:
        if args.split == "qa":
            raise Refused("QA failures are counted, not re-rendered")
        ids = set(render.rerender_ids(_read_jsonl(ctx.h / f"render-records-{tag}.jsonl")))
        chosen = [s for s in selections if s["composite_id"] in ids]
        examples, _ = _style_inputs(ctx, (s["host_doc_id"] for s in chosen))
        paths = render.write_batches(chosen, examples, out_dir, attempt=2) if chosen else []
    else:
        if (out_dir / "host-styles.json").exists():
            raise Refused(f"render batches for {tag} already exist")
        examples, styles = _style_inputs(ctx, (s["host_doc_id"] for s in selections))
        paths = render.write_batches(selections, examples, out_dir)
        _write_json(out_dir / "host-styles.json", styles, new=True)
    _print({"tag": tag, "batches": [p.name for p in paths]})
    return 0


def cmd_render_check(ctx: Ctx, args) -> int:
    tag = _args_tag(args)
    if args.split == "qa" and not args.generator:
        raise Refused("QA renders come from two generators: pass --generator")
    suffix = f"{tag}-{args.generator}" if args.generator else tag
    if (ctx.h / f"ncl-acquire-{tag}.json").exists():
        raise Refused(f"NCL acquisition for {tag} has started: the rendered set is frozen")
    batch_dir = ctx.h / "render" / tag
    batches = sorted(batch_dir.glob("batch-*.json")) + sorted(batch_dir.glob("rerender-*.json"))
    if not batches:
        raise Refused(f"no render batches under {batch_dir}")
    records_path = ctx.h / f"render-records-{suffix}.jsonl"
    log_path = ctx.h / f"render-log-{suffix}.jsonl"
    done = {r["batch_id"] for r in _read_jsonl(records_path)}
    pending = []
    for batch in batches:
        if batch.stem in done:
            continue
        response = Path(args.responses) / f"{batch.stem}.jsonl"
        if not response.exists():
            pending.append(batch.stem)
            continue
        _append_jsonl(records_path, render.ingest_batch(batch, response, log_path, model_id=args.generator))
    status = render.final_status(_read_jsonl(records_path))
    styles = _read_json(batch_dir / "host-styles.json")
    accepted, recomb, loss = [], [], []
    for s in _read_jsonl(ctx.h / f"selections-{tag}.jsonl"):
        st = status.get(s["composite_id"])
        if st is None:
            continue
        loss.append({"split": tag, "collection": s.get("collection"), "host_year": s.get("host_year"),
                     "template": s["template"], "status": st["status"], "reason": st["reason"],
                     "retry_useless": st["retry_useless"]})
        if st["status"] == "accepted":
            accepted.append({**s, "rendered": st["rendered"], "generator": args.generator})
            recomb.append({"composite_id": s["composite_id"],
                           "recombined": render.recombine(s["values"], styles.get(s["host_doc_id"]), s.get("degree"))})
    _write_jsonl(ctx.h / f"composites-{suffix}.jsonl", accepted, new=False)
    _write_jsonl(ctx.h / f"recombination-{suffix}.jsonl", recomb, new=False)
    report = render.loss_report(loss)
    _write_json(ctx.h / f"loss-report-{suffix}.json", report, new=False)
    _print({"tag": suffix, "accepted": len(accepted), "pending_batches": pending,
            "pending_rerender": report["pending_rerender"], "discarded": report["discarded"]})
    return 0


# --- 3. NCL stage, attachment, remap, backfill, audit -------------------------------

def _ncl_split(split: str) -> None:
    if split not in ("dev", "test"):
        raise Refused("the NCL stage runs on dev and test composites")


def cmd_ncl_acquire(ctx: Ctx, args) -> int:
    """Adapter calls only (title ladder + author query per composite); appends to the evidence manifest; no scoring."""

    _ncl_split(args.split)
    tag = _args_tag(args)
    pending = _render_pending(ctx, tag)
    if pending:
        raise Refused(pending)
    comps = _read_jsonl(ctx.h / f"composites-{tag}.jsonl")
    if not comps:
        raise Refused(f"composites-{tag}.jsonl is missing or empty")
    state_path = ctx.h / f"ncl-acquire-{tag}.json"
    state = _read_json(state_path) if state_path.exists() else {"complete": [], "incomplete": {}, "runs": 0}
    try:
        store = SnapshotStore(ctx.snapshot_root, args.snapshot_mode)
        adapter = NclAdapter(store)
    except ConfigError as exc:
        raise Refused(str(exc)) from exc
    manifest = _evidence(ctx)
    seen = {(e["snapshot_key"], e.get("composite_id")) for e in manifest["entries"]}
    complete = set(state["complete"])
    incomplete: dict[str, list] = {}
    for c in comps:
        cid = c["composite_id"]
        if cid in complete:
            continue
        v = c["values"]
        errors = []
        for kind, query in (("title_ladder", {"title": v["title"], "author": v["author"], "year": v["year"]}),
                            ("author", {"author": v["author"], "year": v["year"]})):
            result = adapter.search(**query)
            for step in result.meta.get("trail") or ():
                if step["status"] not in ("hit", "no_match"):
                    continue
                key = store.key("ncl", "search", {"cql": _normalize_cql(step["cql"])})
                if not (ctx.snapshot_root / "ncl" / f"{key}.json").is_file() or (key, cid) in seen:
                    continue
                seen.add((key, cid))
                manifest["entries"].append({"snapshot_key": key, "source": "composite_acquisition",
                                            "query": {"kind": kind, "rung": step["rung"], "cql": step["cql"]},
                                            "composite_id": cid})
            if result.status in ("error", "rate_limited"):
                errors.append({"kind": kind, "status": result.status, "error": result.error})
        if errors:
            incomplete[cid] = errors
        else:
            complete.add(cid)
    _write_json(ctx.h / "evidence-manifest.json", manifest, new=False)
    state = {"complete": sorted(complete), "incomplete": incomplete, "runs": state["runs"] + 1, "last_run": _now()}
    _write_json(state_path, state, new=False)
    _print({"tag": tag, "complete": len(complete), "ncl_incomplete": len(incomplete), "runs": state["runs"]})
    return 0


def cmd_ncl_filter(ctx: Ctx, args) -> int:
    """Filter each composite against its own frozen NCL responses: 0 differences -> discard, 1 -> moved to controls.

    A tuple within one field of a record in its own NCL responses "is moved to the
    single-work-error controls, never the composite denominator"; both leave the kept set.
    """

    _ncl_split(args.split)
    tag = _args_tag(args)
    state_path = ctx.h / f"ncl-acquire-{tag}.json"
    if not state_path.exists():
        raise Refused(f"run `h1a ncl-acquire --split {args.split}` first")
    state = _read_json(state_path)
    keys_of: dict[str, list[str]] = defaultdict(list)
    for e in _evidence(ctx)["entries"]:
        if e.get("source") == "composite_acquisition" and e.get("composite_id"):
            keys_of[e["composite_id"]].append(e["snapshot_key"])
    dropped, controls, used_keys = {}, [], set()
    for c in _read_jsonl(ctx.h / f"composites-{tag}.jsonl"):
        cid = c["composite_id"]
        keys = keys_of.get(cid, [])
        used_keys.update(keys)
        diffs = sorted((n_diffs(c["values"], r), r["record_id"]) for r in entity.load_ncl_records(ctx.snapshot_root, keys))
        if diffs and diffs[0][0] == 0:
            dropped[cid] = f"accidental_real_ncl:{diffs[0][1]}"
        elif diffs and diffs[0][0] == 1:
            dropped[cid] = f"single_work_error_ncl:{diffs[0][1]}"
            controls.append({"composite_id": cid, "reason": dropped[cid], "matched": diffs[0][1],
                             "values": c["values"], "donors": c["donors"]})
    payload = {"dropped": dropped, "controls": controls, "ncl_incomplete": sorted(state["incomplete"]),
               "snapshot_keys": sorted(used_keys),
               "counts": {"discarded": sum(r.startswith("accidental_real_ncl") for r in dropped.values()),
                          "controls": len(controls), "excluded": len(dropped), "ncl_incomplete": len(state["incomplete"])}}
    _write_json(ctx.h / f"ncl-filter-{tag}.json", payload, new=False)
    _print({"tag": tag, **payload["counts"]})
    return 0


def cmd_attach(ctx: Ctx, args) -> int:
    keys = sorted({e["snapshot_key"] for e in _evidence(ctx)["entries"]})
    records = entity.load_ncl_records(ctx.snapshot_root, keys)
    work_of = _work_of(ctx)
    author_keys = sorted({norm_key(a.replace("|", "")) for r in records for a in r["authors"] if a})
    works_rows: dict[str, list[dict]] = defaultdict(list)
    connection = _connect_ro(ctx.index)
    try:
        for start in range(0, len(author_keys), 500):
            chunk = author_keys[start : start + 500]
            cursor = connection.execute(
                "SELECT record_id, title_zh, author, year, school FROM records"
                f" WHERE author_key IN ({','.join('?' * len(chunk))})", chunk,
            )
            for row in cursor:
                works_rows[work_of[row["record_id"]]].append(dict(row))
    finally:
        connection.close()
    attached, ambiguous = entity.attach_ncl(records, works_rows)
    payload = {"attached": dict(sorted(attached.items())), "ambiguous": ambiguous, "snapshot_keys": keys,
               "records": sorted(records, key=lambda r: r["record_id"])}
    _write_json(ctx.h / "ncl-attach.json", payload, new=False)
    _print({"n_ncl_records": len(records), "attached": sum(v is not None for v in attached.values()),
            "ambiguous": len(ambiguous)})
    return 0


def _selection_files(ctx: Ctx) -> list[Path]:
    return sorted(ctx.h.glob("selections-*.jsonl")) + sorted(ctx.h.glob("composites-*.jsonl"))


def _remap_inputs(ctx: Ctx) -> dict[str, str]:
    """SHA-256 of works.json and every selections file: a remap report is current iff these still match."""

    paths = [ctx.h / "works.json"] + sorted(ctx.h.glob("selections-*.jsonl"))
    return {p.name: _sha256(p) for p in paths if p.exists()}


def cmd_remap(ctx: Ctx, args) -> int:
    """Rewrite works in every selection from the current work map; recheck the three split pairs, zero reuse, gates."""

    work_of = _work_of(ctx)
    rewritten = []
    for path in _selection_files(ctx):
        rows = _read_jsonl(path)
        new = entity.remap(rows, work_of)
        if new != rows:
            _write_jsonl(path, new, new=False)
            rewritten.append(path.name)
    selections = {tag: _read_jsonl(ctx.h / f"selections-{tag}.jsonl")
                  for tag in (p.name[len("selections-") : -len(".jsonl")] for p in ctx.h.glob("selections-*.jsonl"))}
    works: dict[str, set] = defaultdict(set)
    for tag, rows in selections.items():
        for s in rows:
            works[_split_of_tag(tag)].update(s["works"].values())
    pairs = {}
    for a, b in (("dev", "qa"), ("dev", "test"), ("qa", "test")):
        overlap = sorted(works[a] & works[b])
        pairs[f"{a}-{b}"] = {"ok": not overlap, "overlap": overlap}
    try:
        h1a.components([s for rows in selections.values() for s in rows])
        reuse = {"ok": True, "error": None}
    except ValueError as exc:
        reuse = {"ok": False, "error": str(exc)}
    gates: dict = {"n_test_selections": sum(len(r) for t, r in selections.items() if _split_of_tag(t) == "test")}
    mask_path, comp_path = ctx.h / "test" / "mask.json", ctx.h / "test" / "components.json"
    if mask_path.exists() and comp_path.exists():
        comps = _read_jsonl(ctx.h / "test" / "composites-test.jsonl")
        gates.update(composites.gates(comps, [tuple(k) for k in _read_json(mask_path)["mask"]], _read_json(comp_path)))
    else:
        gates["pending"] = "test pools/contract not built yet"
    used = _rebuild_used_works(ctx)  # the shared ledger carries the remapped work IDs
    report = {"at": _now(), "pairs_checked": list(pairs), "pairs": pairs, "zero_reuse": reuse, "gates": gates,
              "inputs": _remap_inputs(ctx), "files_rewritten": rewritten, "used_works": len(used["works"]), "ok": all(p["ok"] for p in pairs.values()) and reuse["ok"]}
    _append_jsonl(ctx.h / "remap-log.jsonl", [report])
    _write_json(ctx.h / "remap-report.json", report, new=False)
    _print(report)
    return 0 if report["ok"] else 1


def cmd_backfill(ctx: Ctx, args) -> int:
    order = _read_json(ctx.g2b / "host-order.json")
    previous = sorted(ctx.h.glob("backfill-*.json"), key=lambda p: int(p.stem.split("-")[1]))
    consumed = [h for p in previous for h in _read_json(p)["hosts"]]
    accepted = len(_kept_composites(ctx, "test"))
    plan = composites.backfill_plan(accepted, order["reserve"], consumed)
    out = {"round": len(previous) + 1, "accepted_before": accepted, "hosts": plan,
           "reserve_remaining": len([h for h in order["reserve"] if h not in consumed])}
    if plan:
        _write_json(ctx.h / f"backfill-{out['round']}.json", out, new=True)
    _print(out)
    return 0


def _audit_sample(ctx: Ctx) -> list[str]:
    """The prescribed ER sample: random.Random(f"{seed}:er").sample(sorted(test donor works), 50)."""

    donor_works = sorted({w for c in _kept_composites(ctx, "test") for w in c["works"].values()})
    return entity.audit_sample(donor_works, ctx.draw_seed)


def cmd_audit(ctx: Ctx, args) -> int:
    suffix = "" if args.repeat is None else f"-{args.repeat}"
    md_path, csv_path = ctx.h / f"er-audit{suffix}.md", ctx.h / f"er-audit{suffix}.csv"
    if md_path.exists() or csv_path.exists():
        raise Refused(f"refusing to overwrite {md_path.name}")
    sample, report = _audit_worksheet(ctx)
    csv = report.split("```csv\n", 1)[1].split("```", 1)[0]
    _write(md_path, report, new=True)
    _write(csv_path, csv, new=True)
    _print({"sampled_works": len(sample), "worksheet": str(md_path), "csv": str(csv_path)})
    return 0


def _audit_worksheet(ctx: Ctx) -> tuple[list[str], str]:
    """(prescribed sample, entity.audit_report worksheet): deterministic from the frozen index and manifest."""

    work_of = _work_of(ctx)
    sample = _audit_sample(ctx)
    wanted = set(sample)
    member_ids = [rid for rid, w in work_of.items() if w in wanted]
    rows = _rows_by_id(ctx, member_ids)
    attach = _attach(ctx)
    works_rows: dict[str, list] = {w: [] for w in sample}
    for rid in member_ids:
        works_rows[work_of[rid]].append(rows[rid])
    unattached = []
    for record in attach["records"]:
        w = attach["attached"].get(record["record_id"])
        if w is None:
            unattached.append(record)
        elif w in wanted:
            works_rows[w].append(record)
    connection = _connect_ro(ctx.index)
    try:
        report = entity.audit_report(sample, works_rows, connection, unattached, work_of=work_of)
    finally:
        connection.close()
    return sample, report


def _audit_expected_pairs(ctx: Ctx) -> list[tuple[str, str]]:
    """Every (work_id, row_id) the worksheet asks about: all member rows and all nearest non-member rows."""

    csv = _audit_worksheet(ctx)[1].split("```csv\n", 1)[1].split("```", 1)[0]
    return [(r[0], r[1]) for r in (line.split(",") for line in csv.splitlines()[1:] if line.strip())]


# --- 4. pools, contract, dev list, leakage ---------------------------------------------

def _eval_split(split: str) -> None:
    if split not in ("dev", "test"):
        raise Refused("pools, contract, runs and evaluation exist for dev and test")


def _render_pending(ctx: Ctx, tag: str) -> str | None:
    """None iff every selection of ``tag`` has a terminal rendering outcome (accepted or discarded):
    every batch ingested and no re-render outstanding."""

    selections = _read_jsonl(ctx.h / f"selections-{tag}.jsonl")
    records = _read_jsonl(ctx.h / f"render-records-{tag}.jsonl")
    done = {r["batch_id"] for r in records}
    batch_dir = ctx.h / "render" / tag
    batches = [b.stem for b in sorted(batch_dir.glob("batch-*.json")) + sorted(batch_dir.glob("rerender-*.json"))]
    if not batches:
        return f"rendering of {tag} has not started"
    pending = [b for b in batches if b not in done]
    if pending:
        return f"render batches of {tag} pending: {pending}"
    status = render.final_status(records)
    rerender = sorted(c for c, st in status.items() if st["status"] == "rerender")
    if rerender:
        return f"{len(rerender)} re-renders of {tag} outstanding (render-prep --rerender, then render-check)"
    missing = [s["composite_id"] for s in selections if s["composite_id"] not in status]
    if missing:
        return f"{len(missing)} selections of {tag} have no rendering outcome"
    return None


def _split_render_pending(ctx: Ctx, split: str) -> str | None:
    for tag in _tags(ctx, split):
        pending = _render_pending(ctx, tag)
        if pending:
            return pending
    return None


def _second_pass_pending(ctx: Ctx) -> str | None:
    """When < 100 first-pass dev composites survive, slots 5-6 must finish their filters first."""

    first = ctx.h / "composites-dev.jsonl"
    render_first = _render_pending(ctx, "dev")
    if render_first:
        return render_first
    if not first.exists() or not (ctx.h / "ncl-filter-dev.json").exists():
        return "the first dev pass has not finished its filters"
    dropped = _ncl_dropped(ctx, "dev")
    n_first = sum(c["composite_id"] not in dropped for c in _read_jsonl(first))
    if n_first >= DEV_LIST_SIZE:
        return None
    if not (ctx.h / "selections-dev-p2.jsonl").exists():
        return f"{n_first} first-pass dev composites survive: run `select --split dev --second-pass` first"
    render_second = _render_pending(ctx, "dev-p2")
    if render_second:
        return render_second
    if not (ctx.h / "ncl-filter-dev-p2.json").exists():
        return "the second dev pass has not finished its filters (render-check, ncl-acquire, ncl-filter)"
    return None


def cmd_pools(ctx: Ctx, args) -> int:
    _eval_split(args.split)
    pending = _split_render_pending(ctx, args.split)
    if pending:
        raise Refused(pending)
    if args.split == "dev":
        pending = _second_pass_pending(ctx)
        if pending:
            raise Refused(pending)
    out_dir = ctx.h / args.split
    if (out_dir / "pools.json").exists():
        raise Refused(f"pools for {args.split} already exist")
    index_path = ctx.h / "pool-index.sqlite"
    if not index_path.exists():
        info = h1a_pool.build_pool_index(ctx.index, index_path)
        _write_json(ctx.h / "pool-index.json", info, new=False)
    kept = sorted(_kept_composites(ctx, args.split), key=lambda c: c["composite_id"])
    with h1a_pool.PoolIndex(index_path) as px:
        pools = {c["composite_id"]: px.pool(c["values"]) for c in kept}
    recomb = {}
    for tag in _tags(ctx, args.split):
        recomb.update({r["composite_id"]: r for r in _read_jsonl(ctx.h / f"recombination-{tag}.jsonl")})
    fields = ("composite_id", "split", "tag", "host_doc_id", "collection", "host_year", "slot", "template",
              "degree", "values", "donors", "works", "rendered")
    _write_jsonl(out_dir / f"composites-{args.split}.jsonl", ({k: c.get(k) for k in fields} for c in kept), new=True)
    _write_jsonl(out_dir / f"recombination-{args.split}.jsonl", (recomb[c["composite_id"]] for c in kept), new=True)
    _write_json(out_dir / "pools.json", pools, new=True)
    _print({"split": args.split, "n_composites": len(kept), "empty_pools": sum(not p for p in pools.values())})
    return 0


def cmd_contract(ctx: Ctx, args) -> int:
    """Gold, mask, primary set, components, value ambiguity, pool recall, both gates, items + item map.

    Computes no comparator-based count (dev difficulty inside `evaluate`, test only at G3).
    """

    _eval_split(args.split)
    d = ctx.h / args.split
    if not (d / "pools.json").exists():
        raise Refused(f"run `h1a pools --split {args.split}` first")
    if (d / "gold.json").exists():
        raise Refused(f"the {args.split} contract already exists")
    comps = _read_jsonl(d / f"composites-{args.split}.jsonl")
    pools = _read_json(d / "pools.json")
    work_of = _merged_work_of(ctx)
    members = entity.members(work_of)
    gold = h1a.gold_sets(comps, work_of, members)
    gold_native = h1a.gold_sets(comps, work_of, members, native=True)
    mask = h1a.element_mask(pools, gold)
    primary = h1a.primary_set(mask)
    comps_info = h1a.components(comps, mask)
    records = _rows_by_id(ctx, (r for p in pools.values() for r in p))
    ambiguity = h1a.value_ambiguity(pools, gold, mask, records, work_of, comps)
    recall = h1a.pool_recall(pools, gold, comps)
    gate = composites.gates(comps, mask, comps_info)
    gate["status"] = "confirmatory" if gate["gate_300"] and gate["gate_150"] else "exploratory"
    imap = h1a.item_map(comps, ctx.manifest_sha256)
    rendered = {c["composite_id"]: c["rendered"] for c in comps}
    items = [{"item_id": iid, "rendered": rendered[cid],
              "pool": pools[cid], "records": [_public(records[r]) for r in pools[cid]]}
             for iid, cid in imap.items()]
    _write_json(d / "gold.json", {"pool": h1a.nested(gold), "native": h1a.nested(gold_native)}, new=True)
    _write_json(d / "mask.json", {"mask": [list(k) for k in mask], "primary": primary}, new=True)
    _write_json(d / "components.json", comps_info, new=True)
    _write_json(d / "ambiguity.json", {"per_element": ambiguity, "summary": h1a.ambiguity_summary(ambiguity)}, new=True)
    _write_json(d / "pool-recall.json", recall, new=True)
    _write_json(d / "gates.json", gate, new=True)
    _write_jsonl(d / f"items-{args.split}.jsonl", items, new=True)
    _write_json(d / "item-map.json", imap, new=True)
    summary = {"split": args.split, "n_composites": len(comps), "n_mask": len(mask), "n_primary": len(primary),
               "n_components": len(comps_info["members"]), "pool_recall": recall["per_type"], "gates": gate}
    _write_json(d / f"contract-{args.split}.json", summary, new=True)
    print(f"gates ({args.split}): composites {gate['n_composites']} (gate_300={gate['gate_300']}), "
          f"components with a primary composite {gate['n_primary_components']} (gate_150={gate['gate_150']}) "
          f"-> {gate['status']}")
    return 0


def _with_sha(path: Path, value) -> None:
    _write_json(path, value, new=True)
    _write(path.with_name(path.name + ".sha256"), f"{_sha256(path)}  {path.name}\n", new=True)


def cmd_freeze_dev(ctx: Ctx, args) -> int:
    pending = _second_pass_pending(ctx) or _split_render_pending(ctx, "dev")
    if pending:
        raise Refused(pending)
    dev = _read_jsonl(ctx.h / "dev" / "composites-dev.jsonl")
    if not dev:
        raise Refused("run `h1a pools --split dev` first")
    current = {c["composite_id"] for c in _kept_composites(ctx, "dev")}
    if {c["composite_id"] for c in dev} != current:
        raise Refused("dev pools predate the current dev composites (e.g. the second pass): rebuild dev pools first")
    ordered = sorted(dev, key=lambda c: (c.get("tag") == "dev-p2", c["host_doc_id"], c["slot"]))
    ok = [c for c in ordered if render._parse_matches(c["values"], c["rendered"])]
    chosen = ok[:DEV_LIST_SIZE]
    dev_list = {"denominator": DEV_LIST_SIZE, "n": len(chosen), "complete": len(chosen) == DEV_LIST_SIZE,
                "second_pass": any(c.get("tag") == "dev-p2" for c in chosen),
                "n_not_parse_ok": len(ordered) - len(ok), "composites": chosen}
    gens = sorted(p.name[len("composites-qa-") : -len(".jsonl")] for p in ctx.h.glob("composites-qa-*.jsonl"))
    qa_items, qa_failures = [], {}
    for gen in gens:
        qa_items.extend(_read_jsonl(ctx.h / f"composites-qa-{gen}.jsonl"))
        records = _read_jsonl(ctx.h / f"render-records-qa-{gen}.jsonl")
        qa_failures[gen] = dict(Counter(s["reason"] for s in render.final_status(records).values() if s["status"] != "accepted"))
    genqa = {"hosts": _qa_hosts(ctx), "generators": gens, "n_selections": len(_read_jsonl(ctx.h / "selections-qa.jsonl")),
             "failures": qa_failures, "items": qa_items}
    _with_sha(ctx.g2b / "dev-composites.json", dev_list)
    _with_sha(ctx.g2b / "genqa.json", genqa)
    _print({"dev_list": {k: dev_list[k] for k in ("n", "complete", "n_not_parse_ok")}, "genqa_items": len(qa_items)})
    return 0


def cmd_leakage(ctx: Ctx, args) -> int:
    genqa = _read_json(ctx.g2b / "genqa.json")
    styles = _read_json(ctx.h / "render" / "qa" / "host-styles.json")
    donors = _rows_by_id(ctx, (c["donors"]["title"] for c in genqa["items"]))
    synthetic = []
    for c in genqa["items"]:
        A = donors[c["donors"]["title"]]
        own = {"title": A["title_zh"], "author": A["author"], "year": A["year"] + 1912, "school": A["school"], "dept": A["dept"]}
        synthetic.append({"item_id": f"{c['composite_id']}:{c['generator']}", "component_id": f"h:{c['host_doc_id']}",
                          "label": 1, "text": c["rendered"], "generator": c["generator"],
                          "donor_text": render.recombine(own, styles.get(c["host_doc_id"]), A.get("degree"))})
    genuine = []
    allowed, forbidden = set(_dev_ids(ctx)), _forbidden_ids(ctx)
    for host in genqa["hosts"]:
        for row in render.read_style_rows(ctx.data_root, host, allowed, forbidden):
            if row.get("class") == "zh_thesis" and isinstance(row.get("raw"), str) and \
                    parse({"raw": row["raw"], "class": "zh_thesis", "doi": row.get("doi")}).parse_ok:
                genuine.append({"item_id": f"genuine:{host}:{row.get('idx')}", "component_id": f"h:{host}",
                                "label": 0, "text": row["raw"]})
    results = {}
    for screen in ("surface", "format"):
        results[screen] = leakage.run_screen(synthetic + genuine, screen, ctx.manifest_sha256)
    recombined = [{"item_id": f"{c['composite_id']}:recombination", "component_id": f"h:{c['host_doc_id']}", "label": 0,
                   "text": render.recombine(c["values"], styles.get(c["host_doc_id"]), c.get("degree"))}
                  for c in {c["composite_id"]: c for c in genqa["items"]}.values()]
    llm = [{k: s[k] for k in ("item_id", "component_id", "text")} | {"label": 1} for s in synthetic]
    results["generator_id"] = leakage.run_screen(llm + recombined, "generator_id", ctx.manifest_sha256)
    results["donor_overlap"] = leakage.run_screen(synthetic, "donor_overlap", ctx.manifest_sha256)
    _write_json(ctx.g2b / "leakage.json", results, new=True)
    _print({k: {"status": v.get("status"), "auc": v.get("auc")} for k, v in results.items()})
    return 0


# --- 5. method, baseline and comparator runs ---------------------------------------------

def _out_dir(ctx: Ctx, split: str, exploratory: bool) -> Path:
    return ctx.h / "outputs" / (f"{split}-exploratory" if exploratory else split)


def _run_guard(ctx: Ctx, args) -> Path:
    """The guards for a method/baseline/comparator run; returns the items path."""

    _eval_split(args.split)
    exploratory = bool(getattr(args, "exploratory", False))
    if exploratory and args.split != "test":
        raise Refused("--exploratory applies to test reruns only")
    items = _inputs_dir(ctx, args.split) / f"items-{args.split}.jsonl"
    if not items.exists():
        raise Refused(f"{items} is missing: run `h1a contract --split {args.split}`")
    if args.split == "test" and not exploratory and _scored(ctx).exists():
        raise Refused("the scored marker is reserved: a test rerun counts only as --exploratory")
    if exploratory and not _scored(ctx).exists():
        raise Refused("--exploratory reruns exist only after the confirmatory attempt (no scored marker yet)")
    return items


def _prepare_run(ctx: Ctx, args, name: str) -> tuple[Path, Path]:
    """(items path, output path) after the guards; ``--regenerate`` moves the old file aside."""

    items = _run_guard(ctx, args)
    out = _out_dir(ctx, args.split, bool(getattr(args, "exploratory", False))) / f"{name}.json"
    if out.exists():
        if not args.regenerate:
            raise Refused(f"{out} exists (pass --regenerate to replace a file that failed validation)")
        aside = out.parent / "superseded"
        aside.mkdir(parents=True, exist_ok=True)
        n = len(list(aside.glob(f"{name}.*.json"))) + 1
        shutil.move(str(out), aside / f"{name}.{n}.json")
        (ctx.markers / f"validated-{args.split}-{name}.json").unlink(missing_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    return items, out


def cmd_method(ctx: Ctx, args) -> int:
    items, out = _prepare_run(ctx, args, "method")
    _print(attribution.run_split(_read_jsonl(items), out, which="method"))
    return 0


def cmd_baseline(ctx: Ctx, args) -> int:
    items, out = _prepare_run(ctx, args, "baseline")
    _print(attribution.run_split(_read_jsonl(items), out, which="baseline"))
    return 0


def comparator1_rankings(item: Mapping) -> dict[str, list[str]]:
    """Deterministic linkage: frozen parser, then linker.Linker.link(cit, pool=P); supported records only."""

    parsed = parse({"raw": item["rendered"], "class": "zh_thesis", "doi": None})
    if not parsed.parse_ok:
        return {e: [] for e in ELEMENTS}
    cit = linker.ParsedCitation.from_dict({
        "cid": item["item_id"], "raw": item["rendered"], "authors": list(parsed.authors), "title": parsed.title,
        "year": parsed.year, "venue": parsed.venue, "doi": None, "source_type": "zh_thesis", "lang": "zh",
    })
    pool = [to_pool_record(attribution._row(r)) for r in attribution._pool_records(item)]
    support = linker.Linker(None, None, None).link(cit, pool=pool)
    allowed = set(item["pool"])
    return {e: [h.record_id for h in support.elements[e].records if h.record_id in allowed] for e in ELEMENTS}


def run_comparator1(items: Sequence[Mapping], out_path: Path) -> dict:
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    rankings = {}
    for item in items:
        bad = [k for k in attribution.FORBIDDEN_ITEM_KEYS if k in item]
        if bad:
            raise ValueError(f"item carries evaluator-only fields: {bad}")
        if item["item_id"] in rankings:
            raise ValueError(f"duplicate item_id {item['item_id']}")
        rankings[item["item_id"]] = comparator1_rankings(item)
    abstain = {e: sum(not r[e] for r in rankings.values()) for e in ELEMENTS}
    counts = {"n_items": len(rankings), "abstentions": abstain}
    _write_json(out, {"schema": "citelink.h1a.comparator1/1", "counts": counts, "rankings": rankings}, new=True)
    return counts


def _load_factory(spec: str):
    module, _, attr = spec.partition(":")
    if not module or not attr:
        raise Refused("--p8-client takes MODULE:FACTORY")
    return getattr(importlib.import_module(module), attr)


def cmd_comparators(ctx: Ctx, args) -> int:
    """Comparator 1 (deterministic linkage) and comparator 2 (P8 adapter, when importable and given a client)."""

    _run_guard(ctx, args)
    if getattr(args, "p8_normalizer", "ascii") == "unicode":
        return _run_p8_unicode(ctx, args)
    run: dict = {}
    names = [args.only] if args.only else list(COMPARATORS)
    if "comparator1" in names:
        items_path, out1 = _prepare_run(ctx, args, "comparator1")
        run["comparator1"] = run_comparator1(_read_jsonl(items_path), out1)
    if "citetracer" in names:
        try:
            adapter = importlib.import_module("citelink.citetracer_adapter")
        except ImportError as exc:
            run["citetracer"] = {"status": "p8_missing", "error": str(exc)}
        else:
            if not args.p8_client:
                run["citetracer"] = {"status": "p8_no_client",
                                     "note": "pass --p8-client MODULE:FACTORY to run the adapter"}
            else:
                items_path, out2 = _prepare_run(ctx, args, "citetracer")
                client = _load_factory(args.p8_client)()
                payload = adapter.run_split(_read_jsonl(items_path), client, out2.with_name("citetracer-cache.json"), out2)
                run["citetracer"] = {"status": "ran", "counts": payload.get("counts") if isinstance(payload, Mapping) else payload}
    out_dir = _out_dir(ctx, args.split, bool(args.exploratory))
    _write_json(out_dir / "comparators-run.json", {"at": _now(), **run}, new=False)
    _print(run)
    return 0


def _run_p8_unicode(ctx: Ctx, args) -> int:
    """Deviation C: separate output and cache; the frozen citetracer files are only read (cache seed)."""

    if args.only != "citetracer" or not args.p8_client:
        raise Refused("--p8-normalizer unicode needs --only citetracer and --p8-client")
    adapter = importlib.import_module("citelink.citetracer_adapter")
    items_path, out = _prepare_run(ctx, args, SENSITIVITY)
    cache = out.with_name(f"{SENSITIVITY}-cache.json")
    frozen_cache = out.with_name("citetracer-cache.json")
    seeded = not cache.exists() and frozen_cache.exists()
    if seeded:
        _seed_copy(frozen_cache, cache)
    client = _load_factory(args.p8_client)()
    payload = adapter.run_split(_read_jsonl(items_path), client, cache, out, normalizer="unicode")
    run_path = out.parent / "comparators-run.json"
    run = _read_json(run_path) if run_path.exists() else {}
    run[SENSITIVITY] = {"status": "ran", "at": _now(), "normalizer": "unicode", "label": SENSITIVITY_LABEL,
                        "cache_seeded_from_frozen": seeded,
                        "counts": payload.get("counts") if isinstance(payload, Mapping) else payload}
    _write_json(run_path, run, new=False)
    _print({SENSITIVITY: run[SENSITIVITY]})
    return 0


def _seed_copy(source: Path, dest: Path) -> None:
    """Publish a complete copy atomically: an interrupted seed leaves no file at ``dest``."""

    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream, source.open("rb") as src:
            shutil.copyfileobj(src, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)


def _sensitivity_output(path: Path, pools, imap) -> tuple[dict | None, str | None]:
    """Read and structure-check the optional Deviation C output.

    Called before the scored marker is reserved and before any evaluator file is
    opened; any failure becomes a status row, never an error of the registered run.
    """

    if not path.exists():
        return None, None
    try:
        obj = _read_json(path)
        h1a.validate_rankings(_rankings_of(obj), pools, h1a.all_keys(pools), imap)
    except Exception as exc:  # optional post-hoc file: never blocks the registered evaluation
        return None, f"invalid: {type(exc).__name__}: {exc}"
    return obj, None


# --- 6. validation and evaluation --------------------------------------------------------

def _rankings_of(obj):
    return obj["rankings"] if isinstance(obj, Mapping) and isinstance(obj.get("rankings"), Mapping) else obj


def cmd_validate(ctx: Ctx, args) -> int:
    """Structure only (every key, no duplicate, nothing outside the pool); never opens gold, mask or components."""

    _eval_split(args.split)
    d = _inputs_dir(ctx, args.split)
    pools = _read_json(d / "pools.json")
    imap = _read_json(d / "item-map.json")
    keys = h1a.all_keys(pools)
    results = {}
    for name in OUTPUT_NAMES:
        path = _out_dir(ctx, args.split, False) / f"{name}.json"
        marker = ctx.markers / f"validated-{args.split}-{name}.json"
        if not path.exists():
            marker.unlink(missing_ok=True)
            results[name] = "missing"
            continue
        try:
            h1a.validate_rankings(_rankings_of(_read_json(path)), pools, keys, imap)
        except ValueError as exc:
            marker.unlink(missing_ok=True)
            results[name] = f"invalid: {exc}"
            continue
        _write_json(marker, {"file": str(path), "sha256": _sha256(path), "at": _now()}, new=False)
        results[name] = "validated"
    _print(results)
    return 0 if all(v == "validated" for v in results.values()) else 1


def _load_eval_inputs(d: Path) -> tuple[dict, list, dict]:
    """Gold, mask and components: read only after the scored marker is reserved (test)."""

    gold = _read_json(d / "gold.json")["pool"]
    mask = [tuple(k) for k in _read_json(d / "mask.json")["mask"]]
    comps = _read_json(d / "components.json")
    return gold, mask, comps


def _reserve_scored(path: Path, split: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise Refused("the scored marker exists: the confirmatory evaluation has been attempted") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"state": "reserved", "split": split, "at": _now()}, stream)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def cmd_evaluate(ctx: Ctx, args) -> int:
    _eval_split(args.split)
    exploratory = bool(args.exploratory)
    if exploratory and args.split != "test":
        raise Refused("--exploratory applies to test reruns only")
    d = _inputs_dir(ctx, args.split)
    pools = _read_json(d / "pools.json")
    imap = _read_json(d / "item-map.json")
    sens_dir = _out_dir(ctx, args.split, exploratory)
    if exploratory and not (sens_dir / f"{SENSITIVITY}.json").exists():
        sens_dir = _out_dir(ctx, args.split, False)
    sensitivity, sensitivity_error = _sensitivity_output(sens_dir / f"{SENSITIVITY}.json", pools, imap)
    outputs: dict[str, dict] = {}
    if exploratory:
        if not _scored(ctx).exists():
            raise Refused("--exploratory evaluation exists only after the confirmatory attempt (no scored marker yet)")
        keys = h1a.all_keys(pools)
        for name in OUTPUT_NAMES:
            alt, main = _out_dir(ctx, "test", True) / f"{name}.json", _out_dir(ctx, "test", False) / f"{name}.json"
            path = alt if alt.exists() else main
            if not path.exists():
                raise Refused(f"no {name} output for the exploratory rerun")
            outputs[name] = _read_json(path)
            try:  # structure before any evaluator file is opened
                h1a.validate_rankings(_rankings_of(outputs[name]), pools, keys, imap)
            except ValueError as exc:
                raise Refused(f"{path.name} fails structure validation: {exc}") from exc
    else:
        unvalidated = []
        for name in OUTPUT_NAMES:
            path = _out_dir(ctx, args.split, False) / f"{name}.json"
            marker = ctx.markers / f"validated-{args.split}-{name}.json"
            if not path.exists() or not marker.exists() or _read_json(marker)["sha256"] != _sha256(path):
                unvalidated.append(name)
        if args.split == "dev":
            for name in OUTPUT_NAMES:
                if name not in unvalidated:
                    _write_json(ctx.markers / f"outputs_complete_dev-{name}.json",
                                {"sha256": _read_json(ctx.markers / f"validated-dev-{name}.json")["sha256"], "at": _now()},
                                new=False)
        if unvalidated:
            raise Refused(f"no validated marker for {unvalidated}: run `h1a validate --split {args.split}` "
                          "(and regenerate any failing file) first")
        if args.split == "test":
            if _scored(ctx).exists():
                raise Refused("the scored marker exists: the confirmatory evaluation has been attempted")
            _reserve_scored(_scored(ctx), "test")  # before gold, mask or components are opened
        for name in OUTPUT_NAMES:
            outputs[name] = _read_json(_out_dir(ctx, args.split, False) / f"{name}.json")
    gold, mask, comps = _load_eval_inputs(d)
    seed = composites.seed_int(ctx.manifest_sha256, "H1a-bootstrap:v1")
    result = h1a.evaluate(
        outputs["method"], {n: outputs[n] for n in COMPARATORS}, outputs["baseline"], gold, mask, comps, seed,
        item_map=imap, validated=True,
    )
    if sensitivity is not None:
        # Same computation as the registered rows, with P8 replaced; result["decision"] is untouched.
        try:
            sens = h1a.evaluate(
                outputs["method"], {"comparator1": outputs["comparator1"], SENSITIVITY: sensitivity}, None,
                gold, mask, comps, seed, item_map=imap, validated=True,
            )
        except Exception as exc:  # the registered result is still written
            sensitivity_error = f"invalid: {type(exc).__name__}: {exc}"
        else:
            row = sens["comparators"][SENSITIVITY]
            row.pop("superior", None)
            result["sensitivity"] = {SENSITIVITY: {
                "label": SENSITIVITY_LABEL, "used_in_decision": False, **row,
                "secondaries": sens["secondaries"][SENSITIVITY],
                "difficulty": sens["difficulty"][SENSITIVITY],
            }}
    if sensitivity_error is not None:
        result["sensitivity"] = {SENSITIVITY: {"label": SENSITIVITY_LABEL, "status": sensitivity_error}}
    eligibility = None
    if args.split == "dev":
        label = "dev"
    elif exploratory:
        label = "exploratory"
    else:
        eligibility = _read_json(d / "eligibility.json") if (d / "eligibility.json").exists() else \
            {"eligible": False, "reasons": ["eligibility record missing from the package"]}
        label = "confirmatory" if eligibility["eligible"] else "exploratory_ineligible"
    result.update({"split": args.split, "label": label, "at": _now()})
    if eligibility is not None:
        result["eligibility"] = eligibility
        result["decision"]["confirmatory"] = bool(eligibility["eligible"])
    if args.split == "dev":
        out = ctx.h / "eval" / "dev" / "evaluation.json"
        _write_json(out, result, new=False)
    elif exploratory:
        base = ctx.h / "eval" / "test-exploratory"
        n = len(list(base.glob("run-*"))) + 1 if base.exists() else 1
        out = base / f"run-{n:03d}" / "evaluation.json"
        _write_json(out, result, new=True)
    else:
        out = ctx.h / "eval" / "test" / "evaluation.json"
        _write_json(out, result, new=True)
    summary = {"label": label, "out": str(out), "decision": result["decision"],
               "comparators": {k: {"delta": v["delta"], "lb_one_sided": v["lb_one_sided"]} for k, v in result["comparators"].items()}}
    for k, v in result.get("sensitivity", {}).items():
        summary.setdefault("sensitivity", {})[k] = {"label": v["label"], **{f: v[f] for f in ("delta", "lb_one_sided", "status") if f in v}}
    _print(summary)
    return 0


# --- 7. power, pre-seal, seal, open --------------------------------------------------------

def cmd_power(ctx: Ctx, args) -> int:
    comps = _read_json(ctx.h / "test" / "components.json")
    grid = h1a.DEFAULT_GRID[: args.cells] if args.cells else h1a.DEFAULT_GRID
    table = h1a.power_table(comps, composites.seed_int(ctx.manifest_sha256, "power:v1"), grid=grid,
                            datasets=args.datasets, B=args.boot)
    table["n_cells_run"], table["n_cells_grid"] = len(grid), len(h1a.DEFAULT_GRID)
    _write_json(ctx.g2b / "power.json", table, new=True)
    _print({k: table[k] for k in ("n_components", "n_primary_composites", "n_cells_run", "n_cells_grid")})
    return 0


def _referenced_snapshot_keys(ctx: Ctx) -> dict[str, set]:
    out: dict[str, set] = {}
    for path in sorted(ctx.h.glob("ncl-filter-*.json")) + [ctx.h / "ncl-attach.json"]:
        if path.exists():
            out[path.name] = set(_read_json(path).get("snapshot_keys") or ())
    return out


def _preseal_checks(ctx: Ctx) -> tuple[list[str], dict]:
    failures: list[str] = []
    for name in OUTPUT_NAMES:
        if not (ctx.markers / f"outputs_complete_dev-{name}.json").is_file():
            failures.append(f"dev-run marker missing: outputs_complete_dev-{name}")
    manifest_path = ctx.h / "evidence-manifest.json"
    keys: set = set()
    if not manifest_path.exists():
        failures.append("evidence manifest missing")
    else:
        entries = _read_json(manifest_path)["entries"]
        keys = {e["snapshot_key"] for e in entries}
        bad = sorted({str(e.get("source")) for e in entries if e.get("source") not in ALLOWED_EVIDENCE_SOURCES})
        if bad:
            failures.append(f"evidence manifest has sources outside {ALLOWED_EVIDENCE_SOURCES}: {bad}")
    for name, refs in _referenced_snapshot_keys(ctx).items():
        for key in sorted(refs - keys):
            failures.append(f"snapshot key outside the manifest referenced by {name}: {key}")
    for d in (ctx.h / "outputs" / "test", ctx.h / "outputs" / "test-exploratory"):
        if d.exists():
            for path in sorted(p for p in d.rglob("*") if p.is_file()):
                failures.append(f"test-split output exists before G3: {path.relative_to(ctx.h)}")
    for name in TEST_PACKAGE_DIR_FILES:
        if not (ctx.h / "test" / name).is_file():
            failures.append(f"package file missing: test/{name}")
    if not (ctx.h / "works.json").is_file():
        failures.append("package file missing: works.json")
    if not (ctx.g2b / "leakage.json").is_file():
        failures.append("leakage screens not run (g2b/leakage.json missing)")
    audit_csv = _latest_audit_csv(ctx)
    if audit_csv is None:
        failures.append("ER audit not run (er-audit.csv missing)")
    elif not er_audit_result(audit_csv.read_text(encoding="utf-8"), _merged_work_of(ctx), _audit_expected_pairs(ctx))["complete"]:
        failures.append(f"ER audit incomplete: {audit_csv.name} lacks a y/n verdict on some row or a prescribed sample work")
    hashes: dict[str, str] = {}
    inputs = {"ndltd.sqlite": ctx.index, "pool-index.sqlite": ctx.h / "pool-index.sqlite"}
    inputs.update({f"g2b/{n}": ctx.g2b / n for n in G2B_HASHED})
    inputs.update({f"snapshots/ncl/{k}.json": ctx.snapshot_root / "ncl" / f"{k}.json" for k in sorted(keys)})
    for label, path in inputs.items():
        if path.is_file():
            hashes[label] = _sha256(path)
        else:
            failures.append(f"input missing for hashing: {label}")
    return failures, hashes


REQUIRED_SCREENS = ("surface", "format")
ER_ERROR_LIMIT = 0.10


def _latest_audit_csv(ctx: Ctx) -> Path | None:
    paths = [ctx.h / "er-audit.csv"] + sorted(ctx.h.glob("er-audit-*.csv"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
    paths = [p for p in paths if p.exists()]
    return paths[-1] if paths else None


def er_audit_result(csv_text: str, work_of: Mapping, expected_pairs: Sequence[tuple[str, str]] | None = None) -> dict:
    """Error = 'n' on a member row or 'y' on a non-member row; rate = works with >= 1 error / works audited.

    Complete only when the answered (work_id, row_id) pairs are exactly ``expected_pairs`` (every member and
    nearest-non-member row of every prescribed work), each once, each with a y/n verdict.
    """

    rows = [line.split(",") for line in csv_text.splitlines()[1:] if line.strip()]
    pending = sum(1 for r in rows if len(r) < 3 or r[2].strip().lower() not in ("y", "n"))
    errors: dict[str, bool] = {}
    for r in rows:
        if len(r) < 3:
            continue
        work, rid, verdict = r[0], r[1], r[2].strip().lower()
        member = work_of.get(rid) == work
        errors[work] = errors.get(work, False) or (member and verdict == "n") or (not member and verdict == "y")
    n = len(errors)
    rate = sum(errors.values()) / n if n else None
    answered = [(r[0], r[1]) for r in rows if len(r) >= 2]
    duplicates = sorted({pair for pair in answered if answered.count(pair) > 1})
    expected_set = {tuple(x) for x in expected_pairs} if expected_pairs is not None else set(answered)
    expected = {w for w, _ in expected_set}
    missing_rows = sorted(expected_set - set(answered))
    extra_rows = sorted(set(answered) - expected_set)
    missing, extra = sorted(expected - set(errors)), sorted(set(errors) - expected)
    complete = bool(expected) and pending == 0 and not missing_rows and not extra_rows and not duplicates
    return {"n_works": n, "n_expected": len(expected), "missing_works": missing, "unexpected_works": extra,
            "n_rows_expected": len(expected_set), "missing_rows": missing_rows, "unexpected_rows": extra_rows,
            "duplicate_rows": duplicates,
            "n_with_error": sum(errors.values()), "rate": rate, "pending_rows": pending,
            "complete": complete, "passed": complete and rate <= ER_ERROR_LIMIT}


def eligibility_record(gates: Mapping | None, leakage_results: Mapping | None, audit: Mapping | None,
                       remap: Mapping | None) -> dict:
    """Confirmatory H1a needs both gates, the required screens passed, the ER audit within 10%,
    and no unresolved cross-split duplicate."""

    reasons = []
    if not gates:
        reasons.append("gates missing")
    else:
        reasons += [f"{g} failed" for g in ("gate_300", "gate_150") if not gates.get(g)]
    if not leakage_results:
        reasons.append("leakage screens missing")
    else:
        for screen in REQUIRED_SCREENS:
            status = (leakage_results.get(screen) or {}).get("status")
            if status != "passed":
                reasons.append(f"leakage screen {screen}: {status}")
    if not audit:
        reasons.append("ER audit missing")
    elif not audit["passed"]:
        reasons.append(f"ER audit not passed (rate {audit['rate']}, pending rows {audit['pending_rows']}, "
                       f"missing works {len(audit.get('missing_works') or ())}, missing rows {len(audit.get('missing_rows') or ())})")
    if remap is None:
        reasons.append("remap recheck missing")
    elif not remap.get("ok", False):
        reasons.append("remap recheck failed (cross-split duplicate or reuse)")
    elif not remap.get("current", False):
        reasons.append("remap recheck stale: works or selections changed after it")
    return {"eligible": not reasons, "reasons": reasons, "gates": gates, "audit": audit,
            "leakage": {k: (v or {}).get("status") for k, v in (leakage_results or {}).items()}}


def _eligibility(ctx: Ctx) -> dict:
    gates_path, leak_path, remap_path = ctx.h / "test" / "gates.json", ctx.g2b / "leakage.json", ctx.h / "remap-report.json"
    audit_csv = _latest_audit_csv(ctx)
    audit = er_audit_result(audit_csv.read_text(encoding="utf-8"), _merged_work_of(ctx), _audit_expected_pairs(ctx)) \
        if audit_csv else None
    if audit is not None:
        audit["file"] = audit_csv.name
    remap = None
    if remap_path.exists():
        remap = _read_json(remap_path)
        remap["current"] = remap.get("inputs") == _remap_inputs(ctx)
    return eligibility_record(
        _read_json(gates_path) if gates_path.exists() else None,
        _read_json(leak_path) if leak_path.exists() else None,
        audit,
        remap,
    )


def cmd_preseal(ctx: Ctx, args) -> int:
    failures, hashes = _preseal_checks(ctx)
    report = {"at": _now(), "ok": not failures, "failures": failures, "hashes": hashes}
    _write_json(ctx.h / "preseal.json", report, new=False)
    _print({"ok": report["ok"], "failures": failures, "n_hashes": len(hashes)})
    return 0 if report["ok"] else 1


def cmd_seal(ctx: Ctx, args) -> int:
    failures, hashes = _preseal_checks(ctx)
    if failures:
        raise Refused(f"pre-seal checks fail: {failures}")
    tar = ctx.h / "package" / "h1a.tar"
    if tar.exists():
        raise Refused(f"{tar} exists: the package is sealed once")
    _write_json(ctx.h / "input-hashes.json", hashes, new=False)
    eligibility = _eligibility(ctx)
    _write_json(ctx.h / "test" / "eligibility.json", eligibility, new=False)
    files = [ctx.h / "test" / n for n in TEST_PACKAGE_DIR_FILES] + [ctx.h / "test" / "eligibility.json",
                                                                    ctx.h / "test" / "gates.json"]
    files += [ctx.h / n for n in ("works.json", "evidence-manifest.json", "input-hashes.json", "ncl-attach.json")
              if (ctx.h / n).exists()]
    tar.parent.mkdir(parents=True, exist_ok=True)
    sha = h1a.seal_package(files, ctx.h, tar)
    custody.register(ctx.h / "package" / "registry.json", h1a.H1A_PACKAGE_ID, sha)
    manifest = h1a.package_manifest(files, ctx.h)
    _write_json(ctx.g2b / "h1a-seal.json", {"package_id": h1a.H1A_PACKAGE_ID, "sha256": sha, "sealed_at": _now(),
                                            "files": manifest["files"], "input_hashes": hashes,
                                            "eligible_for_confirmatory": eligibility["eligible"],
                                            "eligibility_reasons": eligibility["reasons"]}, new=True)
    _print({"package_id": h1a.H1A_PACKAGE_ID, "sha256": sha, "n_files": len(files),
            "eligible_for_confirmatory": eligibility["eligible"], "reasons": eligibility["reasons"]})
    return 0


def cmd_open(ctx: Ctx, args) -> int:
    try:
        dest = custody.unseal(ctx.h / "package" / "h1a.tar", ctx.h / "package" / "registry.json",
                              h1a.H1A_PACKAGE_ID, ctx.opened, Path(args.abort_checks))
    except custody.CustodyError as exc:
        raise Refused(f"unseal refused: {exc}") from exc
    _print({"opened": str(dest)})
    return 0


# --- parser ------------------------------------------------------------------------------

COMMANDS = (
    ("hosts", cmd_hosts, "test-host inventory + feasibility -> g2b/hosts.json, host-order.json"),
    ("works", cmd_works, "NDLTD work resolution -> works.json"),
    ("select", cmd_select, "dev -> qa -> test selection (one used_works); refuses to run twice"),
    ("render-prep", cmd_render_prep, "render prompt batches -> render/<split>/batch-NNN.json"),
    ("render-check", cmd_render_check, "ingest responses -> composites, render-log, loss-report"),
    ("ncl-acquire", cmd_ncl_acquire, "NCL adapter calls only; appends to the evidence manifest"),
    ("ncl-filter", cmd_ncl_filter, "NCL-stage drops and controls from manifest records"),
    ("attach", cmd_attach, "NCL attachments from manifest records"),
    ("remap", cmd_remap, "rewrite works in all selections; recheck the three split pairs, zero reuse, gates"),
    ("backfill", cmd_backfill, "next reserve hosts per the frozen rule"),
    ("audit", cmd_audit, "ER audit worksheet -> er-audit.md/.csv"),
    ("pools", cmd_pools, "retrieval pools for a split"),
    ("contract", cmd_contract, "gold, mask, components, ambiguity, pool recall, gates, items + item map"),
    ("freeze-dev", cmd_freeze_dev, "g2b/dev-composites.json, g2b/genqa.json + sha256"),
    ("leakage", cmd_leakage, "generator-QA leakage screens -> g2b/leakage.json"),
    ("method", cmd_method, "P9 attribution method on items-<split>.jsonl"),
    ("baseline", cmd_baseline, "equality-join baseline on items-<split>.jsonl"),
    ("comparators", cmd_comparators, "comparator 1 (deterministic linkage) + P8 adapter"),
    ("validate", cmd_validate, "structure check of every output file; validated markers"),
    ("evaluate", cmd_evaluate, "evaluation tables; test reserves the scored marker at entry"),
    ("power", cmd_power, "power table -> g2b/power.json"),
    ("preseal", cmd_preseal, "the pre-seal checks"),
    ("seal", cmd_seal, "seal the h1a package (after the pre-seal checks)"),
    ("open", cmd_open, "custody.unseal into an empty package directory (G3)"),
)

_SPLIT_COMMANDS = {
    "select": ("dev", "qa", "test"), "render-prep": ("dev", "qa", "test"), "render-check": ("dev", "qa", "test"),
    "ncl-acquire": ("dev", "test"), "ncl-filter": ("dev", "test"), "pools": ("dev", "test"),
    "contract": ("dev", "test"), "method": ("dev", "test"), "baseline": ("dev", "test"),
    "comparators": ("dev", "test"), "validate": ("dev", "test"), "evaluate": ("dev", "test"),
}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", required=True, type=Path, help="DATA_ROOT (outputs go to DATA_ROOT/h1a)")
    common.add_argument("--g2b-dir", required=True, type=Path, help="directory for H1a records and tables")
    common.add_argument("--freeze", required=True, type=Path, help="path to the data-freeze JSON record")
    common.add_argument("--g2a-dir", type=Path, default=None, help="default: <g2b-dir>/../g2a")
    common.add_argument("--index", type=Path, default=None, help="default: DATA_ROOT/ndltd-index/ndltd.sqlite")
    common.add_argument("--snapshot-root", type=Path, default=None, help="default: DATA_ROOT/snapshots")
    parser = argparse.ArgumentParser(prog="citelink h1a", description="H1a composite construction, evaluation and package procedure.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<cmd>")
    for name, func, help_text in COMMANDS:
        p = sub.add_parser(name, parents=[common], help=help_text, description=help_text)
        p.set_defaults(func=func)
        if name in _SPLIT_COMMANDS:
            p.add_argument("--split", required=True, choices=_SPLIT_COMMANDS[name])
        if name in ("select", "render-prep", "render-check", "ncl-acquire", "ncl-filter"):
            p.add_argument("--reserve-round", type=int, default=None, metavar="N")
            p.add_argument("--second-pass", action="store_true",
                           help="dev only: slots 5-6 on the same hosts when < 100 dev composites survive")
        if name == "hosts":
            p.add_argument("--n-primary", type=int, default=180)
            p.add_argument("--n-reserve", type=int, default=40)
        if name == "render-prep":
            p.add_argument("--rerender", action="store_true", help="write the one re-render batch")
        if name == "render-check":
            p.add_argument("--responses", required=True, type=Path, help="directory of <batch_id>.jsonl responses")
            p.add_argument("--generator", default=None, help="generator label (required for qa)")
        if name == "ncl-acquire":
            p.add_argument("--snapshot-mode", choices=("replay", "record"), default="replay")
        if name == "audit":
            p.add_argument("--repeat", type=int, default=None, help="the one permitted repeat audit (writes er-audit-N)")
        if name in ("method", "baseline", "comparators"):
            p.add_argument("--regenerate", action="store_true", help="replace a file that failed validation")
            p.add_argument("--exploratory", action="store_true", help="test rerun into a separate, labeled directory")
        if name == "comparators":
            p.add_argument("--only", choices=COMPARATORS, default=None)
            p.add_argument("--p8-client", default=None, metavar="MODULE:FACTORY",
                           help="factory returning the P8 classifier client; without it only comparator 1 runs")
            p.add_argument("--p8-normalizer", choices=("ascii", "unicode"), default="ascii",
                           help="unicode = Deviation C sensitivity run (needs --only citetracer); writes "
                                f"{SENSITIVITY}.json and its own cache, never the frozen P8 files")
        if name == "evaluate":
            p.add_argument("--exploratory", action="store_true", help="labeled rerun after the scored marker")
        if name == "power":
            p.add_argument("--datasets", type=int, default=300)
            p.add_argument("--boot", type=int, default=1000)
            p.add_argument("--cells", type=int, default=None, help="run only the first N grid cells")
        if name == "open":
            p.add_argument("--abort-checks", required=True, type=Path, help="caller-attested custody abort checks")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        ctx = _ctx(args)
        return args.func(ctx, args)
    except Refused as exc:
        print(f"citelink h1a {args.command}: refused: {exc}", file=sys.stderr)
        return 2
    except (FileExistsError, PermissionError, custody.CustodyError) as exc:
        print(f"citelink h1a {args.command}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
