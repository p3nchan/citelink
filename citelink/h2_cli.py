"""H2 command-line wiring.

Run as ``python -m citelink.h2_cli <cmd>``; this module owns the H2 parser.

Commands, in execution order: collect · freeze-corpus · dev-check · freeze-procedure · queue · g2c ·
threshold · certify · tables.

Writes only under ``DATA_ROOT/h2-corpus/`` (manifest, snapshots, registry, queue,
package, cal runs, opened package), ``DATA_ROOT/runs/`` (dev runs) and ``--h2-dir``
(procedure, G2c, threshold and certificate records, tables).
Firewall: stdout carries counts, ids, hashes and statistics only; no command computes
linker output on a cal/test item before ``procedure-record.json`` is registered
(``queue``, ``g2c``, ``threshold``, ``certify`` and ``tables`` check the registry); ``threshold``
refuses without the registered G2c record; ``collect``
refuses the standard store for cal/test; ``certify`` refuses without the threshold
registration.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import custody
from . import h2_certificate as hc
from . import h2_collect as hcol
from . import h2_procedure as hp
from . import h2_queue as hq
from .ndltd import NdltdIndex

CORPUS_ID = "h2-corpus"
PROCEDURE_NAME = "procedure-record.json"
G2C_NAME = "g2c-record.json"
THRESHOLD_NAME = "threshold-record.json"
DESCRIPTIVE_NAME = "descriptive-record.json"
ABORT_NAME = "abort-checks.json"
CERTIFICATE_NAME = "certificate.json"
TABLES_NAME = "tables.json"
FEASIBILITY_NAME = "feasibility.json"
COMPOSITE_RESULTS_NAME = "dev-composite-results.jsonl"


class Refused(Exception):
    """A protocol rule refuses the command."""


@dataclass(frozen=True)
class Ctx:
    data_root: Path
    splits_path: Path
    h2_dir: Path
    index: Path
    registry: Path

    @property
    def corpus(self) -> Path:
        return self.data_root / "h2-corpus"

    @property
    def h2_snapshots(self) -> Path:
        return self.corpus / "snapshots"

    @property
    def package_dir(self) -> Path:
        return self.corpus / "package"

    @property
    def opened(self) -> Path:
        return self.corpus / "opened"

    def splits(self) -> dict:
        return json.loads(self.splits_path.read_text(encoding="utf-8"))


def _ctx(args) -> Ctx:
    data_root = Path(args.data_root)
    return Ctx(
        data_root=data_root,
        splits_path=Path(args.splits),
        h2_dir=Path(args.h2_dir),
        index=Path(args.index) if args.index else data_root / "ndltd-index" / "ndltd.sqlite",
        registry=Path(args.registry) if args.registry else data_root / "h2-corpus" / "registry.json",
    )


def _dumps(value) -> str:
    return json.dumps(hp._jsonable(value), ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def _write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256_file(path: Path) -> str:
    return custody.sha256_file(Path(path))


def _under(path: Path, root: Path) -> bool:
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def _linker(ctx: Ctx, snapshot_root: Path):
    os.environ.setdefault("CITELINK_DATA", str(ctx.data_root))
    return hp.make_linker(snapshot_root, ndltd_db=ctx.index)


def _procedure(ctx: Ctx) -> tuple[dict, Path, str]:
    """The registered procedure record (refuses when missing or unregistered)."""
    path = ctx.h2_dir / PROCEDURE_NAME
    if not path.is_file():
        raise Refused("procedure-record.json does not exist (freeze-procedure first)")
    try:
        record, digest = hc._load_procedure(path, ctx.registry)
    except hc.HarnessError as exc:
        raise Refused(f"procedure record is not registered: {exc}") from exc
    return record, path, digest


def _registered_record(ctx: Ctx, name: str, package_id: str, what: str) -> dict:
    path = ctx.h2_dir / name
    if not path.is_file():
        raise Refused(f"{name} does not exist ({what})")
    record = json.loads(path.read_text(encoding="utf-8"))
    try:
        hc._require_registered(ctx.registry, package_id, hc.record_sha256(record))
    except hc.HarnessError as exc:
        raise Refused(str(exc)) from exc
    return record


def _print(value) -> None:
    print(_dumps(value), end="")


# --------------------------------------------------------------------------
# Commands


def cmd_collect(ctx: Ctx, args) -> int:
    kinds = {part.strip() for part in args.which.split(",") if part.strip()}
    holdout = bool(kinds & hcol.HOLDOUT_KINDS)
    corpus_root = args.corpus_root or (ctx.h2_snapshots if holdout else ctx.data_root / "snapshots")
    if holdout and Path(corpus_root).resolve() != ctx.h2_snapshots.resolve():
        raise Refused("cal/test/endoi collect only into DATA_ROOT/h2-corpus/snapshots")
    argv = ["--splits", str(ctx.splits_path), "--data-root", str(ctx.data_root), "--which", args.which,
            "--corpus-root", str(corpus_root), "--night", str(args.night)]
    if not holdout:
        if args.out_dir is None or not _under(args.out_dir, ctx.data_root / "runs"):
            raise Refused("a dev collect writes its manifest under DATA_ROOT/runs/ (--out-dir)")
        argv += ["--out-dir", str(args.out_dir)]
    elif args.out_dir is not None:
        raise Refused("cal/test/endoi manifests go to DATA_ROOT/h2-corpus/ (no --out-dir)")
    return hcol.main(argv)


def cmd_freeze_corpus(ctx: Ctx, args) -> int:
    if not ctx.h2_snapshots.is_dir():
        raise Refused("DATA_ROOT/h2-corpus/snapshots does not exist")
    digest = hcol.freeze_corpus(ctx.h2_snapshots, ctx.index, ctx.corpus / hcol.CORPUS_DIGEST_NAME)
    custody.register(ctx.registry, CORPUS_ID, digest)
    residual = _read_jsonl(ctx.corpus / hcol.RESIDUAL_NAME)
    _print({"corpus_digest": digest, "residual_keys": len(residual), "registered": CORPUS_ID})
    return 0


def cmd_dev_check(ctx: Ctx, args) -> int:
    snapshot_root = args.snapshot_root or ctx.data_root / "snapshots"
    if "h2-corpus" in Path(snapshot_root).resolve().parts:
        raise Refused("the dev check reads the standard store only")
    out = Path(args.out_dir)
    if out.exists():
        raise Refused("--out-dir must be new")
    if not _under(out, ctx.data_root / "runs"):
        raise Refused("--out-dir must be under DATA_ROOT/runs/")
    splits = ctx.splits()
    linker = _linker(ctx, snapshot_root)
    out.mkdir(parents=True)
    report = hp.dev_check(splits, ctx.data_root, linker, out)
    summary = {"dev_check": report}
    if args.dev_composites is not None:
        qa = set(hp.qa_docs(splits))
        scores = [r["s"] for r in _read_jsonl(out / "support.jsonl")
                  if r["doc_id"] not in qa and r["s"] is not None]
        composites = hp.dev_composites(args.dev_composites, linker)
        feas = hp.feasibility(scores, composites)
        feas["dev_composites_sha256"] = _sha256_file(args.dev_composites)
        _write_new(out / COMPOSITE_RESULTS_NAME, "".join(
            json.dumps(hp._jsonable(r), ensure_ascii=False, sort_keys=True) + "\n" for r in composites))
        _write_new(out / FEASIBILITY_NAME, _dumps(feas))
        summary["feasibility"] = feas
    _print(summary)
    return 0


def cmd_freeze_procedure(ctx: Ctx, args) -> int:
    feas_path = Path(args.dev_run) / FEASIBILITY_NAME
    if not feas_path.is_file():
        raise Refused("the dev run has no feasibility.json (dev-check --dev-composites first)")
    digest_path = ctx.corpus / hcol.CORPUS_DIGEST_NAME
    if not digest_path.is_file():
        raise Refused("the corpus is not frozen (freeze-corpus first)")
    corpus_digest = _sha256_file(digest_path)
    try:
        registered = custody._registered_digest(ctx.registry, CORPUS_ID)
    except custody.CustodyError as exc:
        raise Refused(f"corpus digest is not registered: {exc}") from exc
    if registered != corpus_digest:
        raise Refused("CORPUS.sha256 does not match its registered digest")
    feas = json.loads(feas_path.read_text(encoding="utf-8"))
    composites = _composite_results(args.dev_run)
    code_dir = Path(hp.__file__).resolve().parent
    tool_hash = _sha256_file(code_dir / "annotate.py")
    record = hp.procedure_record(code_dir, feas["beta"], feas, corpus_digest, tool_hash,
                                 dev_composites_sha256=feas.get("dev_composites_sha256"),
                                 dev_composite_results_sha256=hc.composite_results_sha256(composites),
                                 dev_composite_ids=[r["composite_id"] for r in composites if not r.get("missing")],
                                 dev_support_sha256=_sha256_file(Path(args.dev_run) / "support.jsonl"),
                                 cal_mode=args.cal_mode)
    ctx.h2_dir.mkdir(parents=True, exist_ok=True)
    digest = hp.write_record(record, ctx.h2_dir / PROCEDURE_NAME, ctx.registry)
    _print({"procedure_sha256": digest, "beta": record["beta"], "cal_mode": record["cal_mode"],
            "t_dev": record["t_dev"],
            "recall": record["recall"], "code_digest": record["code_digest"]})
    return 0


def cmd_queue(ctx: Ctx, args) -> int:
    procedure, record_path, _ = _procedure(ctx)
    cal_mode = hp.registered_cal_mode(procedure)
    splits = ctx.splits()
    linker = _linker(ctx, ctx.h2_snapshots)
    count = hq.build(hq.confirmation_items(splits, cal_mode), ctx.data_root, linker, record_path,
                     ctx.corpus / "queue", seed=splits["seed"], registry_path=ctx.registry,
                     ndltd_index=NdltdIndex(ctx.index), snapshot_root=ctx.h2_snapshots)
    _print({"cal_mode": cal_mode, "queue_rows": count, "queue": str(ctx.corpus / "queue" / hq.QUEUE_NAME)})
    return 0


def cmd_g2c(ctx: Ctx, args) -> int:
    """G2c: cohorts (n, α, m by the registered cal_mode) → seal and register the H2 package → register the G2c record."""
    procedure, _, _ = _procedure(ctx)
    splits = ctx.splits()
    labels_path = Path(args.labels) if args.labels else ctx.corpus / "labels" / "labels.jsonl"
    labels = hc.final_labels(labels_path)
    cohort = hc.cohorts(labels, splits, procedure_record=procedure, data_root=ctx.data_root)
    try:
        hc.require_complete(cohort)
    except hc.HarnessError as exc:
        raise Refused(str(exc)) from exc
    descriptive = hc.descriptive_record(cohort)
    if descriptive is not None:
        _write_new(ctx.h2_dir / DESCRIPTIVE_NAME, _dumps(descriptive))
        _print(descriptive)
        return 0
    tar = ctx.package_dir / "h2.tar"
    for path in (tar, ctx.package_dir / "work", ctx.h2_dir / G2C_NAME):
        if path.exists():
            raise Refused(f"{path.name} already exists; G2c runs once")
    files = hc.package_files(cohort, labels_path, ctx.package_dir / "work")
    custody.register(ctx.registry, hc.PACKAGE_ID, custody.seal(files, ctx.package_dir / "work", tar, hc.PACKAGE_ID))
    g2c = hc.g2c_record(cohort, _sha256_file(tar))
    record_digest = hc.register_g2c(g2c, ctx.h2_dir / G2C_NAME, ctx.registry)
    _print({"cal_mode": cohort["cal_mode"], "m": cohort["m"], "n": cohort["n"], "alpha": cohort["alpha"],
            "excluded": cohort["excluded"], "package_sha256": g2c["package_sha256"],
            "g2c_record_sha256": record_digest,
            "next": "mail the package hash, then run threshold"})
    return 0


def cmd_threshold(ctx: Ctx, args) -> int:
    """Registered G2c record → calibration run → threshold record → abort-checks template."""
    procedure, record_path, proc_hash = _procedure(ctx)
    g2c = _registered_record(ctx, G2C_NAME, hc.G2C_ID, "g2c first")
    if g2c.get("cal_mode") != hp.registered_cal_mode(procedure):
        raise Refused("the G2c record cal_mode differs from the registered procedure")
    if (ctx.h2_dir / THRESHOLD_NAME).exists():
        raise Refused("threshold-record.json already exists; the threshold is computed once")
    tar = ctx.package_dir / "h2.tar"
    if not tar.is_file() or _sha256_file(tar) != g2c["package_sha256"]:
        raise Refused("the sealed H2 package does not match the G2c record")
    cal_mode = g2c["cal_mode"]
    # cal ids from the labels sealed into the package at G2c; the work copy must equal the tar member
    sealed_labels = ctx.package_dir / "work" / hc.CONFIRMATIONS_NAME
    with tarfile.open(tar, mode="r:") as archive:
        member = archive.extractfile(hc.CONFIRMATIONS_NAME)
        sealed = member.read() if member is not None else None
    if not sealed_labels.is_file() or sealed != sealed_labels.read_bytes():
        raise Refused("the labels copy differs from the sealed package")
    labels = hc.final_labels(sealed_labels)
    cohort = hc.cohorts(labels, ctx.splits(), procedure_record=procedure,
                        data_root=ctx.data_root)
    if (cohort["n"], cohort["alpha"], cohort["m"]) != (g2c["n"], g2c["alpha"], g2c["m"]):
        raise Refused("cohorts differ from the registered G2c record")
    cal_dir = ctx.corpus / "runs" / f"cal-{proc_hash}"
    cal = hc.calibration_run(cohort["cal_genuine_ids"], ctx.data_root, _linker(ctx, ctx.h2_snapshots), g2c,
                             cal_dir, registry_path=ctx.registry, procedure_record_path=record_path,
                             cal_mode=cal_mode)
    trec = hc.threshold_record(cal, procedure, cal_mode=cal_mode)
    hc.register_threshold(trec, ctx.h2_dir / THRESHOLD_NAME, ctx.registry)
    abort = ctx.h2_dir / ABORT_NAME
    if not abort.exists():
        hc.abort_checks_template(abort)
    _print({"cal_mode": cal_mode, "m": trec["m"], "beta": trec["beta"], "k": trec["k"], "t": trec["t"],
            "abort_checks": str(abort)})
    return 0


def _composite_results(dev_run: Path) -> list[dict]:
    path = Path(dev_run) / COMPOSITE_RESULTS_NAME
    if not path.is_file():
        raise Refused(f"the dev run has no {COMPOSITE_RESULTS_NAME}")
    return _read_jsonl(path)


def cmd_certify(ctx: Ctx, args) -> int:
    procedure, record_path, _ = _procedure(ctx)
    trec = _registered_record(ctx, THRESHOLD_NAME, hc.THRESHOLD_ID, "threshold first")
    composites = _composite_results(args.dev_run)
    cert = hc.certify(ctx.package_dir / "h2.tar", ctx.registry, ctx.opened, Path(args.abort_checks), trec,
                      procedure, ctx.splits(), ctx.data_root, composites,
                      procedure_record_path=record_path, linker=_linker(ctx, ctx.h2_snapshots))
    _write_new(ctx.h2_dir / CERTIFICATE_NAME, _dumps(cert))
    _print({"decision": cert["decision"], "n": cert["n"], "x": cert["x"],
            "recall_final": cert["recall_final"], "recall_dev_freeze": cert["recall_dev_freeze"],
            "verdict_counts": cert["verdict_counts"]})
    return 0


def cmd_tables(ctx: Ctx, args) -> int:
    procedure, record_path, proc_hash = _procedure(ctx)
    trec = _registered_record(ctx, THRESHOLD_NAME, hc.THRESHOLD_ID, "threshold first")
    t = hc.check_threshold(trec, procedure)
    if not (ctx.h2_dir / CERTIFICATE_NAME).is_file() or not hp._opened_h2_package(ctx.opened / "support.jsonl"):
        raise Refused("tables come after certify (opened package and certificate.json)")
    splits = ctx.splits()
    draws = _read_jsonl(ctx.opened / "support.jsonl")
    # labels = the confirmations sealed at G2c, read from the opened package only
    sealed = ctx.opened / hc.CONFIRMATIONS_NAME
    if args.labels is not None and Path(args.labels).read_bytes() != sealed.read_bytes():
        raise Refused("--labels differs from the confirmations sealed in the H2 package")
    labels = hc.sealed_labels(ctx.opened)
    # the EN-DOI replay and the dev curve use only frozen code and frozen dev outputs
    hc._check_code(procedure)
    composites = _composite_results(args.dev_run)
    hc.check_dev_composites(composites, procedure)
    dev_support = Path(args.dev_run) / "support.jsonl"
    if procedure.get("dev_support_sha256") is None or _sha256_file(dev_support) != procedure["dev_support_sha256"]:
        raise Refused("dev support.jsonl differs from the one frozen in the procedure record")
    cal = _read_jsonl(ctx.corpus / "runs" / f"cal-{proc_hash}" / "support.jsonl")
    endoi_items = hcol.load_items(splits, ctx.data_root, {"endoi"})
    endoi = list(hp.run_items(endoi_items, ctx.data_root, _linker(ctx, ctx.h2_snapshots), None, None,
                              store=False, procedure_record_path=record_path, t=t))
    tables = hc.descriptive_tables(draws, labels, endoi, cal)

    qa = set(hp.qa_docs(splits))
    dev = [r for r in _read_jsonl(dev_support) if r["doc_id"] not in qa]
    tables["dev_risk_coverage"] = {
        "label": "dev (37 non-QA documents), uncertified",
        "n_dev_items": len(dev),
        "curve": hp.risk_coverage_curve(dev, composites),
    }
    _write_new(ctx.h2_dir / TABLES_NAME, _dumps(tables))
    _print({"tables": str(ctx.h2_dir / TABLES_NAME), "test_draws": len(draws), "endoi_items": len(endoi),
            "cal_units": len(cal), "dev_curve_points": len(tables["dev_risk_coverage"]["curve"]),
            "endoi_missing_controls": tables["endoi_missing_controls"]})
    return 0


COMMANDS = (
    ("collect", cmd_collect, "blind evidence collection night (h2_collect; counts only)"),
    ("freeze-corpus", cmd_freeze_corpus, "G2b: CORPUS.sha256 over h2-corpus, registered as h2-corpus"),
    ("dev-check", cmd_dev_check, "dev replay + dev composites -> feasibility (t_dev, recall, beta)"),
    ("freeze-procedure", cmd_freeze_procedure, "procedure-record.json (hashes, config, beta, corpus digest), registered"),
    ("queue", cmd_queue, "confirmation queue in memory -> candidates.json + queue.jsonl"),
    ("g2c", cmd_g2c, "G2c: cohorts -> sealed H2 package + G2c record (registered); prints the hash to mail"),
    ("threshold", cmd_threshold, "calibration run -> threshold record (registered; needs the G2c record)"),
    ("certify", cmd_certify, "open the H2 package once -> verdicts -> decision -> certificate.json"),
    ("tables", cmd_tables, "descriptive tables + dev risk-coverage curve (uncertified) -> tables.json"),
)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", required=True, type=Path, help="DATA_ROOT")
    common.add_argument("--splits", required=True, type=Path, help="g2a/split/splits.json")
    common.add_argument("--h2-dir", required=True, type=Path, help="directory for H2 records and tables")
    common.add_argument("--index", type=Path, default=None, help="default: DATA_ROOT/ndltd-index/ndltd.sqlite")
    common.add_argument("--registry", type=Path, default=None, help="default: DATA_ROOT/h2-corpus/registry.json")
    parser = argparse.ArgumentParser(prog="citelink h2", description="H2 evidence collection and certification procedure.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<cmd>")
    for name, func, help_text in COMMANDS:
        p = sub.add_parser(name, parents=[common], help=help_text, description=help_text)
        p.set_defaults(func=func)
        if name == "collect":
            p.add_argument("--which", required=True, help="dev | any of cal,test,endoi")
            p.add_argument("--night", required=True, type=int)
            p.add_argument("--corpus-root", type=Path, default=None,
                           help="default: DATA_ROOT/h2-corpus/snapshots (cal/test/endoi), DATA_ROOT/snapshots (dev)")
            p.add_argument("--out-dir", type=Path, default=None, help="dev only: manifest dir under DATA_ROOT/runs/")
        if name == "dev-check":
            p.add_argument("--out-dir", required=True, type=Path, help="new directory under DATA_ROOT/runs/")
            p.add_argument("--snapshot-root", type=Path, default=None, help="default: DATA_ROOT/snapshots")
            p.add_argument("--dev-composites", type=Path, default=None, help="g2b/dev-composites.json")
        if name in ("freeze-procedure", "certify", "tables"):
            p.add_argument("--dev-run", required=True, type=Path, help="the dev-check --out-dir")
        if name == "freeze-procedure":
            p.add_argument("--cal-mode", required=True, choices=hc.CAL_MODES,
                           help="labeled | all_genuine (only at beta 0.01; the queue then holds test draws only)")
        if name == "g2c":
            p.add_argument("--labels", type=Path, default=None,
                           help="default: DATA_ROOT/h2-corpus/labels/labels.jsonl")
        if name == "tables":
            p.add_argument("--labels", type=Path, default=None,
                           help="optional check: must equal the sealed confirmations (tables read the package)")
        if name == "certify":
            p.add_argument("--abort-checks", required=True, type=Path, help="caller-attested custody abort checks")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(_ctx(args), args)
    except Refused as exc:
        print(f"citelink h2 {args.command}: refused: {exc}", file=sys.stderr)
        return 2
    except (ValueError, FileExistsError, PermissionError, custody.CustodyError,
            hcol.CollectError, hp.ProcedureError, hq.QueueError) as exc:
        print(f"citelink h2 {args.command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
