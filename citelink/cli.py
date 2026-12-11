"""Command-line entry point for citelink."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from . import annotate
from . import ndltd
from . import crawl as tdr_crawl
from .adapters import ConfigError, DoiOrgAdapter, NclAdapter, OpenAlexAdapter, SnapshotStore
from .linker import Linker, ParsedCitation, SupportMap
from .parse import parse_jsonl
from .splits import canonical_bytes, make_splits


LOGGER = logging.getLogger(__name__)


def _years(value: str) -> range:
    try:
        start_text, end_text = value.split("-", 1)
        start, end = int(start_text), int(end_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("years must be START-END, for example 105-113") from exc
    if start > end:
        raise argparse.ArgumentTypeError("the first year must not exceed the last year")
    return range(start, end + 1)


def _crawl_years(value: str) -> range:
    if "-" not in value:
        try:
            year = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("years must be YYYY or START-END") from exc
        return range(year, year + 1)
    return _years(value)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be an integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return number


def _json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _print_candidates(candidates: list[ndltd.Candidate]) -> None:
    print("SCORE\tDECISION\tRECORD_ID\tYEAR\tAUTHOR\tTITLE")
    for candidate in candidates:
        record = candidate.record
        title = record.title_zh or record.title_en or ""
        print(
            f"{candidate.score:.4f}\t{candidate.decision}\t{record.record_id}\t"
            f"{record.year if record.year is not None else ''}\t{record.author or ''}\t{title}"
        )


def _cmd_fetch(args: argparse.Namespace) -> int:
    try:
        manifest = ndltd.fetch_csvs(years=args.years)
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 3
    _json(manifest)
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    try:
        report = ndltd.build_index()
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 3
    _json(report)
    return 0


def _open_index() -> ndltd.NdltdIndex:
    return ndltd.NdltdIndex()


def _cmd_lookup(args: argparse.Namespace) -> int:
    try:
        index = _open_index()
    except ndltd.IndexUnavailable as exc:
        LOGGER.error("%s", exc)
        return 3
    result = index.lookup(
        title=args.title,
        author=args.author,
        year=args.year,
        school=args.school,
    )
    if args.json:
        _json(result.to_dict())
    else:
        print(f"status: {result.status}")
        if result.error:
            print(f"error: {result.error}")
        _print_candidates(result.candidates)
    return 3 if result.status == "error" else 0


def _cmd_search(args: argparse.Namespace) -> int:
    try:
        index = _open_index()
    except ndltd.IndexUnavailable as exc:
        LOGGER.error("%s", exc)
        return 3
    candidates = index.search(author=args.author, limit=args.limit)
    if args.json:
        _json([ndltd._candidate_dict(candidate) for candidate in candidates])
    else:
        _print_candidates(candidates)
    return 0


def _cmd_crawl_run(args: argparse.Namespace) -> int:
    try:
        report = tdr_crawl.run(
            collection=args.collection,
            years=args.years,
            max_items=args.max_items,
        )
    except (OSError, ValueError, tdr_crawl.CrawlError) as exc:
        LOGGER.error("%s", exc)
        return 3
    _json(report)
    return 1 if report["errors"] else 0


def _cmd_crawl_status(args: argparse.Namespace) -> int:
    try:
        report = tdr_crawl.status()
    except (OSError, tdr_crawl.CrawlError) as exc:
        LOGGER.error("%s", exc)
        return 3
    _json(report)
    return 1 if report["missing_pdfs"] or report["invalid_pdfs"] else 0


def _cmd_parse_file(args: argparse.Namespace) -> int:
    try:
        parse_jsonl(args.input, output=os.sys.stdout)
    except (OSError, UnicodeError, TypeError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 3
    return 0


def _cmd_splits_make(args: argparse.Namespace) -> int:
    try:
        if args.out.exists():
            raise ValueError(f"output already exists: {args.out}")
        freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
        seed = freeze["draw_seed"]
        frozen_digest = freeze["manifest_sha256"]
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("freeze draw_seed must be an integer")
        if not isinstance(frozen_digest, str):
            raise ValueError("freeze manifest_sha256 must be a string")
        manifest = args.data_root / "crawl" / "manifest.jsonl"
        actual_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if actual_digest != frozen_digest:
            raise ValueError(
                "manifest SHA-256 mismatch: "
                f"freeze has {frozen_digest}, actual is {actual_digest}"
            )
        burn = args.burn.split(",") if args.burn else ()
        ledger_ids = args.ledger_ids.read_text(encoding="utf-8").splitlines()
        result = make_splits(
            args.data_root,
            args.sample,
            args.fixtures,
            burn,
            ledger_ids,
            args.n_cal,
            seed,
            frozen_digest,
        )
        payload = canonical_bytes(result)
        with args.out.open("xb") as output:
            output.write(payload)
        digest = hashlib.sha256(payload).hexdigest()
        checksum = args.out.with_name(args.out.name + ".sha256")
        checksum.write_text(f"{digest}  {args.out.name}\n", encoding="utf-8")
        fixture_lines = []
        for path in sorted(
            (path for path in args.fixtures.iterdir() if path.is_file()),
            key=lambda path: path.name,
        ):
            fixture_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            fixture_lines.append(f"{path.name} {fixture_digest}\n")
        invocation = {
            "argv": args.invocation_argv,
            "inputs": {
                "freeze": hashlib.sha256(args.freeze.read_bytes()).hexdigest(),
                "ledger_ids": hashlib.sha256(args.ledger_ids.read_bytes()).hexdigest(),
                "sample": hashlib.sha256(args.sample.read_bytes()).hexdigest(),
                "fixtures_dir_digest": hashlib.sha256(
                    "".join(fixture_lines).encode("utf-8")
                ).hexdigest(),
            },
        }
        invocation_path = args.out.with_name(args.out.name + ".invocation.json")
        invocation_path.write_bytes(canonical_bytes(invocation))
    except (OSError, UnicodeError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"citelink splits: {exc}", file=os.sys.stderr)
        return 2
    _json(result["counts"])
    return 0


def _snapshot_root() -> Path:
    configured = os.environ.get("CITELINK_SNAPSHOTS")
    if configured:
        return Path(configured)
    data_root = Path(
        os.environ.get("CITELINK_DATA", "./data")
    )
    return data_root / "snapshots"


def _adapter(provider: str, mode: str):
    store = SnapshotStore(_snapshot_root(), mode)
    if provider == "openalex":
        return OpenAlexAdapter(store)
    if provider == "doiorg":
        return DoiOrgAdapter(store)
    raise ValueError(f"unknown adapter: {provider}")


def _print_adapter_result(result) -> int:
    _json(result.to_dict())
    if result.status == "error":
        return 3
    if result.status == "rate_limited":
        return 4
    return 0


def _cmd_openalex_by_doi(args: argparse.Namespace) -> int:
    try:
        adapter = _adapter("openalex", args.mode)
    except ConfigError as exc:
        LOGGER.error("%s", exc)
        return 3
    return _print_adapter_result(adapter.by_doi(args.doi))


def _cmd_openalex_search(args: argparse.Namespace) -> int:
    try:
        adapter = _adapter("openalex", args.mode)
    except ConfigError as exc:
        LOGGER.error("%s", exc)
        return 3
    return _print_adapter_result(
        adapter.search(title=args.title, author=args.author, year=args.year)
    )


def _cmd_doiorg_resolve(args: argparse.Namespace) -> int:
    try:
        adapter = _adapter("doiorg", args.mode)
    except ConfigError as exc:
        LOGGER.error("%s", exc)
        return 3
    return _print_adapter_result(adapter.resolve(args.doi))


def _cmd_doiorg_ra(args: argparse.Namespace) -> int:
    try:
        adapter = _adapter("doiorg", args.mode)
    except ConfigError as exc:
        LOGGER.error("%s", exc)
        return 3
    return _print_adapter_result(adapter.registration_agency(args.doi))


def _make_linker(mode: str, snapshot_root: Path | None = None) -> Linker:
    try:
        index: ndltd.NdltdIndex | None = _open_index()
    except ndltd.IndexUnavailable as exc:
        LOGGER.warning("%s", exc)
        index = None

    store = SnapshotStore(snapshot_root or _snapshot_root(), mode)
    try:
        openalex: OpenAlexAdapter | None = OpenAlexAdapter(store)
        doiorg: DoiOrgAdapter | None = DoiOrgAdapter(store)
        ncl: NclAdapter | None = NclAdapter(store)
    except ConfigError as exc:
        LOGGER.warning("external adapters not configured: %s", exc)
        openalex = None
        doiorg = None
        ncl = None
    return Linker(index, openalex, doiorg, ncl=ncl)


def _print_support_map(result: SupportMap) -> None:
    print("ELEMENT\tSTATUS\tSUPPORT")
    for element in ("title", "author", "year", "venue", "doi"):
        support = result.elements[element]
        rendered = []
        for hit in support.records[:3]:
            title = f" | {hit.record_title}" if hit.record_title else ""
            rendered.append(f"{hit.record_id} ({hit.score:.4f}){title}")
        print(f"{element}\t{support.status}\t{' ; '.join(rendered)}")
    record_ids = ", ".join(result.full_tuple.record_ids) or "none"
    print(
        f"full_tuple\t{result.full_tuple.status}\t{record_ids}"
        f"\tdoi_title_conflict={str(result.full_tuple.doi_title_conflict).lower()}"
    )
    print("STEP\tCHANNEL\tOP\tSTATUS\tN\tSNAPSHOT\tELAPSED_MS\tQUERY")
    for step in result.trail:
        query = json.dumps(step.query, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        print(
            f"{step.step}\t{step.channel}\t{step.op}\t{step.status}\t"
            f"{step.n_records}\t{str(step.from_snapshot).lower()}\t{step.elapsed_ms}\t{query}"
        )


def _cmd_link_one(args: argparse.Namespace) -> int:
    citation = ParsedCitation.from_dict(
        {
            "cid": args.cid,
            "raw": args.raw,
            "authors": args.author or [],
            "title": args.title,
            "year": args.year,
            "venue": args.venue,
            "doi": args.doi,
            "source_type": args.source_type,
            "lang": args.lang,
        }
    )
    result = _make_linker(args.mode).link(citation)
    if args.json:
        _json(result.to_dict())
    else:
        _print_support_map(result)
    return 0


def _cmd_link_file(args: argparse.Namespace) -> int:
    linker = _make_linker(args.mode)
    try:
        counts = linker.link_file(args.input, args.out, parse=args.parse)
    except (OSError, UnicodeError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 3
    _json(counts)
    return 1 if counts["errors"] else 0


def _cmd_annotate_queue(args: argparse.Namespace) -> int:
    try:
        count = annotate.run_queue_command(args.support, args.refs, args.out)
    except (OSError, UnicodeError, KeyError, ValueError, TypeError) as exc:
        LOGGER.error("%s", exc)
        return 3
    print(f"wrote {count} case(s) to {args.out}")
    return 0


def _cmd_annotate_serve(args: argparse.Namespace) -> int:
    try:
        annotate.serve(args.queue, args.labels, args.host, args.port, repair=args.repair)
    except annotate.TornLogError as exc:
        LOGGER.error("labels file is torn: %s (pass --repair to archive the bad tail)", exc)
        return 3
    except (OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 3
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citelink",
        description="Deterministic citation-linking tools.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    ndltd_parser = commands.add_parser("ndltd", help="work with the local NDLTD index")
    ndltd_commands = ndltd_parser.add_subparsers(dest="ndltd_command", metavar="COMMAND")

    fetch = ndltd_commands.add_parser("fetch", help="fetch NDLTD open-data CSVs")
    fetch.add_argument("--years", type=_years, default=range(105, 114), metavar="START-END")
    fetch.set_defaults(handler=_cmd_fetch)

    build = ndltd_commands.add_parser("build", help="build the local SQLite index")
    build.set_defaults(handler=_cmd_build)

    lookup = ndltd_commands.add_parser("lookup", help="resolve a thesis citation")
    lookup.add_argument("--title", required=True)
    lookup.add_argument("--author")
    lookup.add_argument("--year", type=int)
    lookup.add_argument("--school")
    lookup.add_argument("--json", action="store_true")
    lookup.set_defaults(handler=_cmd_lookup)

    search = ndltd_commands.add_parser("search", help="list exact-author candidates")
    search.add_argument("--author", required=True)
    search.add_argument("--limit", type=int, default=50)
    search.add_argument("--json", action="store_true")
    search.set_defaults(handler=_cmd_search)

    crawl_parser = commands.add_parser("crawl", help="crawl NTU TDR thesis PDFs")
    crawl_commands = crawl_parser.add_subparsers(dest="crawl_command", metavar="COMMAND")

    crawl_run = crawl_commands.add_parser("run", help="crawl collection browse pages")
    crawl_run.add_argument("--collection", required=True, metavar="HANDLE")
    crawl_run.add_argument(
        "--years", type=_crawl_years, default=range(2015, 2026), metavar="START-END"
    )
    crawl_run.add_argument("--max", dest="max_items", type=_positive_int, metavar="N")
    crawl_run.set_defaults(handler=_cmd_crawl_run)

    crawl_status = crawl_commands.add_parser("status", help="show crawl manifest statistics")
    crawl_status.set_defaults(handler=_cmd_crawl_status)

    parse_parser = commands.add_parser("parse", help="parse extracted citation records")
    parse_commands = parse_parser.add_subparsers(dest="parse_command", metavar="COMMAND")
    parse_file = parse_commands.add_parser("file", help="parse an extracted-reference JSONL file")
    parse_file.add_argument("input", type=Path, metavar="REFS.jsonl")
    parse_file.set_defaults(handler=_cmd_parse_file)

    class _InvocationParser(argparse.ArgumentParser):
        def parse_known_args(
            self,
            args: Sequence[str] | None = None,
            namespace: argparse.Namespace | None = None,
        ) -> tuple[argparse.Namespace, list[str]]:
            parsed, remaining = super().parse_known_args(args, namespace)
            parsed.invocation_argv = ["splits", "make", *(args or ())]
            return parsed, remaining

    splits_parser = commands.add_parser("splits", help="make document-level data splits")
    splits_commands = splits_parser.add_subparsers(
        dest="splits_command",
        metavar="COMMAND",
        parser_class=_InvocationParser,
    )
    splits_make = splits_commands.add_parser("make", help="make a frozen split and test draw")
    splits_make.add_argument("--freeze", type=Path, required=True)
    splits_make.add_argument("--ledger-ids", type=Path, required=True)
    splits_make.add_argument("--sample", type=Path, required=True)
    splits_make.add_argument("--fixtures", type=Path, required=True)
    splits_make.add_argument("--burn", default="", metavar="ID,ID")
    splits_make.add_argument("--n-cal", type=int, required=True, metavar="N")
    splits_make.add_argument("--out", type=Path, required=True)
    splits_make.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("CITELINK_DATA", "./data")),
        metavar="DIR",
    )
    splits_make.set_defaults(handler=_cmd_splits_make)

    adapter_parser = commands.add_parser(
        "adapters", help="query OpenAlex and doi.org with snapshot support"
    )
    adapter_commands = adapter_parser.add_subparsers(
        dest="adapter_command", metavar="COMMAND"
    )

    openalex_parser = adapter_commands.add_parser("openalex", help="query OpenAlex")
    openalex_commands = openalex_parser.add_subparsers(
        dest="openalex_command", metavar="COMMAND"
    )
    openalex_by_doi = openalex_commands.add_parser("by-doi", help="look up a DOI")
    openalex_by_doi.add_argument("doi", metavar="DOI")
    openalex_by_doi.add_argument(
        "--mode", choices=("live", "record", "replay"), default="record"
    )
    openalex_by_doi.set_defaults(handler=_cmd_openalex_by_doi)
    openalex_search = openalex_commands.add_parser("search", help="search works")
    openalex_search.add_argument("--title")
    openalex_search.add_argument("--author")
    openalex_search.add_argument("--year", type=int)
    openalex_search.add_argument(
        "--mode", choices=("live", "record", "replay"), default="record"
    )
    openalex_search.set_defaults(handler=_cmd_openalex_search)

    doiorg_parser = adapter_commands.add_parser("doiorg", help="query doi.org")
    doiorg_commands = doiorg_parser.add_subparsers(
        dest="doiorg_command", metavar="COMMAND"
    )
    doiorg_resolve = doiorg_commands.add_parser("resolve", help="resolve CSL metadata")
    doiorg_resolve.add_argument("doi", metavar="DOI")
    doiorg_resolve.add_argument(
        "--mode", choices=("live", "record", "replay"), default="record"
    )
    doiorg_resolve.set_defaults(handler=_cmd_doiorg_resolve)
    doiorg_ra = doiorg_commands.add_parser("ra", help="look up the registration agency")
    doiorg_ra.add_argument("doi", metavar="DOI")
    doiorg_ra.add_argument(
        "--mode", choices=("live", "record", "replay"), default="record"
    )
    doiorg_ra.set_defaults(handler=_cmd_doiorg_ra)

    link_parser = commands.add_parser(
        "link", help="build deterministic per-element support maps"
    )
    link_commands = link_parser.add_subparsers(dest="link_command", metavar="COMMAND")

    link_one = link_commands.add_parser("one", help="link one parsed citation")
    link_one.add_argument("--type", dest="source_type", required=True)
    link_one.add_argument("--title")
    link_one.add_argument("--author", action="append")
    link_one.add_argument("--year", type=int)
    link_one.add_argument("--venue")
    link_one.add_argument("--doi")
    link_one.add_argument("--lang", choices=("zh", "en"))
    link_one.add_argument("--cid", default="cli#one")
    link_one.add_argument("--raw", default="")
    link_one.add_argument(
        "--mode", choices=("live", "record", "replay"), default="record"
    )
    link_one.add_argument("--json", action="store_true")
    link_one.set_defaults(handler=_cmd_link_one)

    link_file = link_commands.add_parser(
        "file", help="link a parsed-citation or extracted-reference JSONL file"
    )
    link_file.add_argument("--in", dest="input", type=Path, required=True)
    link_file.add_argument("--out", type=Path, required=True)
    link_file.add_argument(
        "--mode", choices=("live", "record", "replay"), default="record"
    )
    link_file.add_argument(
        "--parse",
        action="store_true",
        help="parse eligible zh-thesis entries from an extracted .refs.jsonl file",
    )
    link_file.set_defaults(handler=_cmd_link_file)

    annotate_parser = commands.add_parser(
        "annotate", help="human annotation tool for zh-thesis citation existence"
    )
    annotate_commands = annotate_parser.add_subparsers(
        dest="annotate_command", metavar="COMMAND"
    )

    annotate_queue = annotate_commands.add_parser(
        "queue", help="build an annotation queue from linker output"
    )
    annotate_queue.add_argument("--support", type=Path, required=True)
    annotate_queue.add_argument("--refs", type=Path, required=True)
    annotate_queue.add_argument("--out", type=Path, required=True)
    annotate_queue.set_defaults(handler=_cmd_annotate_queue)

    annotate_serve = annotate_commands.add_parser(
        "serve", help="serve the keyboard-first annotation UI"
    )
    annotate_serve.add_argument("--queue", type=Path, required=True)
    annotate_serve.add_argument("--labels", type=Path, required=True)
    annotate_serve.add_argument("--host", default="127.0.0.1")
    annotate_serve.add_argument("--port", type=int, default=3811)
    annotate_serve.add_argument(
        "--repair",
        action="store_true",
        help="archive a torn labels-file tail (last line only) before serving",
    )
    annotate_serve.set_defaults(handler=_cmd_annotate_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        if getattr(args, "command", None) == "ndltd":
            for action in parser._actions:
                if isinstance(action, argparse._SubParsersAction):
                    action.choices["ndltd"].print_help()
                    break
        else:
            parser.print_help()
        return 0
    return int(handler(args))
