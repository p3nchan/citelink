"""H2 production caller and certificate harness.

labels → confirmed-genuine cohorts (m, n) → α by rule → G2c record → calibration
scores → threshold record (registered) → H2 package opened once → verdicts →
one-to-one assertion → ``stats.h2_decision`` → PPV scenarios → descriptive tables.

``stats.h2_decision`` is the only place the decision is computed; α comes from
``stats.alpha_rule`` and β from the registered procedure record.  Verdicts come from
``h2_score.verdict`` (via ``h2_procedure.run_items``); the linker's ``full_tuple`` is
never read.  Cal support maps are stored only in ``calibration_run`` (after G2c),
test support maps only inside ``certify`` after ``custody.unseal``; neither function
accepts a pre-existing support file.

Labels are keyed by the confirmation tool's case id, ``h2_queue.case_id`` = ``doc#idx``
(no kind); ``case_key`` maps an internal item id (``kind:doc#idx``) to it, and cal vs
test comes from ``splits.json``.

Calibration modes (``cal_mode``): ``"labeled"`` = the confirmed-genuine cal labels.  ``"all_genuine"`` = every parser-eligible cal citation counts as
genuine, no researcher labels for cal; allowed only when the registered procedure β
is 0.01 (a reported deviation: at β = 1% the threshold is the maximum
cal score for m in 99–178, so counting non-genuine units can only raise it; this holds
only when labeled calibration would keep m ≥ 99 — below 99 labeled t = ∞ while
all_genuine can give a finite t).  The mode is registered in the procedure record at
``freeze-procedure`` (``h2_procedure.registered_cal_mode``; under ``all_genuine`` the
queue holds the test draws only); cohorts, calibration and the threshold record refuse
any other mode, and it is written into the G2c and threshold records.  Test units need labels in both.

Bindings checked before any holdout replay or opening: the running citelink package
equals the procedure record's frozen code inventory (``h2_procedure.check_code``);
dev-composite results match the hash and composite ids frozen in the procedure record;
G2c needs a final label on every test draw (and every cal item in labeled mode).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from fractions import Fraction
from pathlib import Path

from . import annotate, custody, stats
from . import h2_procedure as hp
from . import h2_queue as hq
from .h2_collect import Item, _carried, _is_dev_eligible, _read_rows
from .h2_score import BETAS, threshold, verdict_class

CAL_MODES = hp.CAL_MODES
ALL_GENUINE_BETA = hp.ALL_GENUINE_BETA
PI_SCENARIOS = (0.01, 0.05, 0.20)
MANIFEST_NAME = "test-manifest.json"
CONFIRMATIONS_NAME = "confirmations.jsonl"
PACKAGE_ID = "h2"
G2C_ID = "h2-g2c"
THRESHOLD_ID = "h2-threshold"
DESCRIPTIVE = "descriptive, no certificate"


class HarnessError(ValueError):
    """The harness refuses: a one-to-one, registration or custody rule failed."""


# --------------------------------------------------------------------------
# Small helpers


def _num(value) -> float:
    if isinstance(value, str):
        return float(value)            # "inf" / "-inf" from hp._jsonable
    return float(value)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_sha256(record: dict) -> str:
    return _sha256(hp.canonical_bytes(hp._jsonable(record)))


def _registry(registry_path: Path) -> dict:
    try:
        value = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HarnessError("registry is missing or invalid") from exc
    if not isinstance(value, dict):
        raise HarnessError("registry must be a JSON object")
    return value


def _require_registered(registry_path: Path, package_id: str, digest: str) -> None:
    if _registry(registry_path).get(package_id) != digest:
        raise HarnessError(f"{package_id} is not registered with this digest")


def parse_item_id(iid: str) -> Item:
    kind, rest = iid.split(":", 1)
    doc_id, idx = rest.rsplit("#", 1)
    return (kind, doc_id, int(idx))


def case_key(iid: str) -> str:
    """Internal item id ``kind:doc#idx`` → the tool's case id ``doc#idx`` (labels key)."""
    return hq.case_id(parse_item_id(iid))


def item_labels(labels: dict, item_ids: Iterable[str]) -> dict[str, str | None]:
    """Labels keyed by the tool's case id → labels keyed by internal item id."""
    return {iid: labels.get(case_key(iid)) for iid in item_ids}


def cal_ids(splits: dict) -> list[str]:
    return sorted(hp.item_id(("cal", str(e["doc_id"]), int(i)))
                  for e in splits.get("cal", []) for i in e["citations"])


def test_ids(splits: dict) -> list[str]:
    return sorted(hp.item_id(("test", str(e["doc_id"]), int(e["idx"])))
                  for e in splits.get("test", []))


# --------------------------------------------------------------------------
# Labels and cohorts


def final_labels(labels_path: Path) -> dict[str, str]:
    """annotate.final_labels semantics: last row per case, clears honoured."""
    rows = annotate.load_and_validate_labels(Path(labels_path))
    return {case_id: row["label"] for case_id, row in annotate.final_labels(rows).items()}


def is_genuine(label: str | None) -> bool:
    return isinstance(label, str) and annotate._is_genuine_family(label)


def genuine_ids(labels: dict, item_ids: Iterable[str]) -> list[str]:
    """genuine, genuine:venue_variant, genuine_with_error(<element>) only."""
    return sorted(i for i in item_ids if is_genuine(labels.get(i)))


def _excluded(labels: dict, item_ids: Iterable[str]) -> dict[str, int]:
    counts = Counter(labels.get(i) or "unlabeled" for i in item_ids if not is_genuine(labels.get(i)))
    return dict(sorted(counts.items()))


def _check_cal_mode(cal_mode: str, procedure_record: dict) -> None:
    """``cal_mode`` must equal the mode registered in the procedure record."""
    if cal_mode != hp.registered_cal_mode(procedure_record):
        raise ValueError("cal_mode differs from the registered procedure")


def eligible_cal_ids(splits: dict, data_root: Path) -> list[str]:
    """Parser-eligible cal citations (zh_thesis, no DOI, parse ok after ditto carry)."""
    out: list[str] = []
    for entry in splits.get("cal", []):
        doc_id = str(entry["doc_id"])
        rows = _read_rows(data_root, doc_id)
        by_idx = {row.get("idx"): (row, fields) for row, fields in zip(rows, _carried(rows))}
        for idx in entry["citations"]:
            row, fields = by_idx.get(int(idx), ({}, None))
            if _is_dev_eligible(row, fields):
                out.append(hp.item_id(("cal", doc_id, int(idx))))
    return sorted(out)


def cohorts(labels: dict, splits: dict, *, procedure_record: dict, data_root: Path | None = None) -> dict:
    """Cohorts under the cal_mode registered in ``procedure_record`` (the only source of the mode)."""
    cal_mode = hp.registered_cal_mode(procedure_record)
    known = {hq.case_id(item) for item in hq.confirmation_items(splits)}
    unknown = sorted(set(labels) - known)
    if unknown:
        raise ValueError(f"labels name case ids outside the confirmation set: {unknown[:3]}")
    cal, test = cal_ids(splits), test_ids(splits)
    labels = item_labels(labels, cal + test)
    if cal_mode == "labeled":
        cal_genuine = genuine_ids(labels, cal)
        cal_excluded = _excluded(labels, cal)
    else:
        if data_root is None:
            raise ValueError("cal_mode 'all_genuine' needs data_root (parser eligibility)")
        cal_genuine = eligible_cal_ids(splits, data_root)
        cal_excluded = {"parse_ineligible": len(cal) - len(cal_genuine)} if len(cal) > len(cal_genuine) else {}
    test_genuine = genuine_ids(labels, test)
    n = len(test_genuine)
    unlabeled = {"cal": sum(labels[i] is None for i in cal) if cal_mode == "labeled" else 0,
                 "test": sum(labels[i] is None for i in test)}
    return {
        "unlabeled": unlabeled,
        "cal_mode": cal_mode,
        "cal_genuine_ids": cal_genuine,
        "test_genuine_ids": test_genuine,
        "test_excluded_ids": {i: labels.get(i) or "unlabeled" for i in test if i not in set(test_genuine)},
        "m": len(cal_genuine),
        "n": n,
        "alpha": stats.alpha_rule(n),
        "excluded": {"cal": cal_excluded, "test": _excluded(labels, test)},
    }


def require_complete(cohort: dict) -> None:
    """G2c gate: every test draw (and, in labeled mode, every cal item) has a final label."""
    pending = cohort.get("unlabeled")
    if pending is None:
        raise HarnessError("cohort has no label-completeness record")
    if pending["test"] or pending["cal"]:
        raise HarnessError(f"confirmations unfinished: {pending['test']} test, {pending['cal']} cal "
                           "without a final label")


def descriptive_record(cohort: dict) -> dict | None:
    """None when a certificate can be attempted; else the descriptive record (no β, no t)."""
    if cohort["alpha"] is not None and cohort["m"] > 0:
        return None
    return {
        "record": DESCRIPTIVE,
        "reason": "n < 93" if cohort["alpha"] is None else "m = 0",
        "n": cohort["n"],
        "m": cohort["m"],
        "alpha": cohort["alpha"],
        "label": "no certificate (n < 93)" if cohort["alpha"] is None else DESCRIPTIVE,
        "beta_applied": False,
        "threshold_computed": False,
        "calibrated_run": False,
    }


# --------------------------------------------------------------------------
# G2c: package files, G2c record (n, α, package hash, m, cal_mode)


def package_files(cohort: dict, labels_path: Path, work_dir: Path) -> list[Path]:
    """Write the H2 package payload (test manifest + confirmations) for custody.seal."""
    require_complete(cohort)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "citelink.h2-package/1",
        "n": cohort["n"],
        "alpha": cohort["alpha"],
        "m": cohort["m"],
        "cal_mode": cohort["cal_mode"],
        "genuine_ids": cohort["test_genuine_ids"],
        "excluded_ids": cohort["test_excluded_ids"],
    }
    out = work_dir / MANIFEST_NAME
    out.write_bytes(hp.canonical_bytes(manifest))
    confirmations = work_dir / CONFIRMATIONS_NAME
    confirmations.write_bytes(Path(labels_path).read_bytes())
    return [out, confirmations]


def g2c_record(cohort: dict, package_sha256: str) -> dict:
    require_complete(cohort)
    if cohort["alpha"] is None:
        raise ValueError("n < 93: descriptive record, no G2c certificate record")
    return {"schema": "citelink.h2-g2c/1", "n": cohort["n"], "alpha": cohort["alpha"],
            "m": cohort["m"], "cal_mode": cohort["cal_mode"], "package_sha256": package_sha256}


def _write_registered(record: dict, out_path: Path, registry_path: Path, package_id: str) -> str:
    data = hp.canonical_bytes(hp._jsonable(record))
    with Path(out_path).open("xb") as output:
        output.write(data)
    digest = _sha256(data)
    custody.register(Path(registry_path), package_id, digest)
    return digest


def register_g2c(record: dict, out_path: Path, registry_path: Path) -> str:
    return _write_registered(record, out_path, registry_path, G2C_ID)


# --------------------------------------------------------------------------
# Calibration and threshold


def _check_code(record: dict) -> None:
    try:
        hp.check_code(record)
    except hp.ProcedureError as exc:
        raise HarnessError(str(exc)) from exc


def _load_procedure(procedure_record_path: Path, registry_path: Path) -> tuple[dict, str]:
    data = Path(procedure_record_path).read_bytes()
    digest = _sha256(data)
    _require_registered(registry_path, hp.PACKAGE_ID, digest)
    return json.loads(data), digest


def calibration_run(cal_genuine_ids: Sequence[str], data_root: Path, linker, g2c_record: dict,
                    out_dir: Path, *, registry_path: Path, procedure_record_path: Path,
                    cal_mode: str = "labeled") -> list[dict]:
    """First stored cal support maps, into DATA_ROOT/h2-corpus/runs/cal-<procedure hash>/."""
    record, proc_hash = _load_procedure(procedure_record_path, registry_path)
    _check_code(record)
    _check_cal_mode(cal_mode, record)
    _require_registered(registry_path, G2C_ID, record_sha256(g2c_record))
    _require_registered(registry_path, PACKAGE_ID, g2c_record["package_sha256"])
    if g2c_record["alpha"] is None or g2c_record["alpha"] != stats.alpha_rule(g2c_record["n"]):
        raise HarnessError("G2c record α does not follow alpha_rule(n)")
    if g2c_record.get("cal_mode") != cal_mode:
        raise HarnessError("cal_mode differs from the G2c record")
    ids = sorted(set(cal_genuine_ids))
    if len(ids) != len(cal_genuine_ids) or len(ids) != g2c_record["m"]:
        raise HarnessError("cal ids do not match the registered m")
    if not ids:
        raise HarnessError("m = 0: descriptive record, no calibrated run")
    expected = (Path(data_root) / "h2-corpus" / "runs" / f"cal-{proc_hash}").resolve()
    if Path(out_dir).resolve() != expected:
        raise HarnessError("cal out dir must be DATA_ROOT/h2-corpus/runs/cal-<procedure hash>/")
    items = [parse_item_id(i) for i in ids]
    if any(kind != "cal" for kind, _, _ in items):
        raise HarnessError("calibration_run takes cal ids only")
    return list(hp.run_items(items, data_root, linker, Path(out_dir) / "support.jsonl", None,
                             store=True, g2c_registered=True,
                             procedure_record_path=procedure_record_path))


def _check_beta(beta) -> float:
    beta = _num(beta)
    if beta not in BETAS:
        raise ValueError(f"beta {beta} is not a registered value {BETAS}")
    return beta


def threshold_record(cal_results: Sequence[dict], procedure_record: dict, *,
                     cal_mode: str = "labeled") -> dict:
    beta = _check_beta(procedure_record["beta"])
    _check_cal_mode(cal_mode, procedure_record)
    scores = sorted(float(r["s"]) for r in cal_results if r.get("s") is not None)
    if not scores:
        raise ValueError("m = 0: descriptive record, no threshold")
    m = len(scores)
    scaled = (m + 1) * (1 - Fraction(str(beta)))
    k = -(-scaled.numerator // scaled.denominator)
    t = threshold(scores, beta)
    return hp._jsonable({
        "schema": "citelink.h2-threshold/1",
        "beta": beta,
        "cal_mode": cal_mode,
        "m": m,
        "n_unparsed": len(cal_results) - m,
        "k": k,
        "t": t,
        "scores_sha256": _sha256(json.dumps(scores, separators=(",", ":")).encode("utf-8")),
        "procedure_sha256": record_sha256(procedure_record),
        "corpus_digest": procedure_record.get("corpus_digest"),
    })


def check_threshold(threshold_rec: dict, procedure_record: dict) -> float:
    """β registered, equal to the procedure's, procedure hash matches; returns t."""
    beta = _check_beta(threshold_rec["beta"])
    if beta != _check_beta(procedure_record["beta"]):
        raise ValueError("threshold β differs from the registered procedure β")
    if threshold_rec["procedure_sha256"] != record_sha256(procedure_record):
        raise ValueError("threshold record names another procedure")
    _check_cal_mode(threshold_rec.get("cal_mode"), procedure_record)
    return _num(threshold_rec["t"])


def register_threshold(record: dict, out_path: Path, registry_path: Path) -> str:
    return _write_registered(record, out_path, registry_path, THRESHOLD_ID)


def abort_checks_template(out_path: Path) -> None:
    data = json.dumps({k: False for k in custody.REQUIRED_CHECKS}, indent=2, sort_keys=True) + "\n"
    with Path(out_path).open("x", encoding="utf-8") as output:
        output.write(data)


# --------------------------------------------------------------------------
# One-to-one assertion, decision, PPV


def check_one_to_one(registered_ids: Iterable[str], verdict_rows: Sequence[tuple[str, str]]) -> None:
    """Missing, duplicate or extra rows raise HarnessError before any statistic."""
    registered = set(registered_ids)
    seen: set[str] = set()
    for iid, _ in verdict_rows:
        if iid in seen:
            raise HarnessError(f"duplicate: {iid}")
        seen.add(iid)
    extra = sorted(seen - registered)
    if extra:
        raise HarnessError(f"extra: {', '.join(extra)}")
    missing = sorted(registered - seen)
    if missing:
        raise HarnessError(f"missing: {', '.join(missing)}")


def decide(registered_ids: Sequence[str], verdict_rows: Sequence[tuple[str, str]],
           recall_final: float, alpha: float | None) -> dict:
    check_one_to_one(registered_ids, verdict_rows)
    return stats.h2_decision([v for _, v in verdict_rows], recall_final, alpha)


def ppv_table(x: int, n: int, U: float, tpr: float) -> list[dict]:
    rows = []
    for pi in PI_SCENARIOS:
        for source, fpr in (("x/n", x / n if n else None), ("U", U)):
            if fpr is None:
                ppv = None
            else:
                denominator = pi * tpr + (1 - pi) * fpr
                ppv = pi * tpr / denominator if denominator > 0 else None
            rows.append({"pi": pi, "fpr_source": source, "fpr": fpr, "tpr": tpr, "ppv": ppv})
    return rows


def composite_results_sha256(results: Sequence[dict]) -> str:
    """sha256 of the dev-composite results as ``dev-check`` writes them (JSON lines)."""
    text = "".join(json.dumps(hp._jsonable(r), ensure_ascii=False, sort_keys=True) + "\n" for r in results)
    return _sha256(text.encode("utf-8"))


def check_dev_composites(results: Sequence[dict], procedure_record: dict) -> None:
    """Bind the recall-guard input to the frozen dev list and procedure, before opening."""
    frozen_ids = procedure_record.get("dev_composite_ids")
    frozen_hash = procedure_record.get("dev_composite_results_sha256")
    if frozen_ids is None or frozen_hash is None or procedure_record.get("dev_composites_sha256") is None:
        raise HarnessError("procedure record does not bind the dev-composite list and results")
    if len(results) != hp.N_COMPOSITES:
        raise HarnessError(f"dev-composite results must have {hp.N_COMPOSITES} rows")
    ids = [r.get("composite_id") for r in results if not r.get("missing")]
    seen: set = set()
    for cid in ids:
        if cid in seen:
            raise HarnessError(f"duplicate dev composite: {cid}")
        seen.add(cid)
    unexpected = sorted(str(c) for c in seen - set(frozen_ids))
    if unexpected:
        raise HarnessError(f"unexpected dev composite: {', '.join(unexpected[:5])}")
    absent = sorted(set(frozen_ids) - seen)
    if absent:
        raise HarnessError(f"missing dev composite: {', '.join(absent[:5])}")
    if any(r.get("missing") and r.get("composite_id") is not None for r in results):
        raise HarnessError("a missing-composite row carries an id")
    if composite_results_sha256(results) != frozen_hash:
        raise HarnessError("dev-composite results differ from the frozen results")


def recall_at(dev_composite_results: Sequence[dict], t: float) -> float:
    if len(dev_composite_results) > hp.N_COMPOSITES:
        raise ValueError(f"at most {hp.N_COMPOSITES} dev composites")
    return sum(hp.accused(r, t) for r in dev_composite_results) / hp.N_COMPOSITES


# --------------------------------------------------------------------------
# Open once and certify


def sealed_labels(dest: Path) -> dict[str, str]:
    """Final labels from the confirmations listed in the opened package's PACKAGE.json."""
    dest = Path(dest)
    if not hp._opened_h2_package(dest / PACKAGE_ID):
        raise HarnessError("the H2 package is not opened")
    listing = json.loads((dest / "PACKAGE.json").read_text(encoding="utf-8"))
    if CONFIRMATIONS_NAME not in listing["files"]:
        raise HarnessError("package lists no confirmations")
    return final_labels(dest / CONFIRMATIONS_NAME)


def _read_package(dest: Path) -> dict:
    listing = json.loads((dest / "PACKAGE.json").read_text(encoding="utf-8"))
    if MANIFEST_NAME not in listing["files"]:
        raise HarnessError("package lists no test manifest")
    return json.loads((dest / MANIFEST_NAME).read_text(encoding="utf-8"))


def certify(tar_path: Path, registry_path: Path, dest: Path, abort_checks: Path,
            threshold_record: dict, procedure_record: dict, splits: dict, data_root: Path,
            dev_composite_results: Sequence[dict], *, procedure_record_path: Path, linker) -> dict:
    """Open the registered H2 package once and compute the certificate."""
    t = check_threshold(threshold_record, procedure_record)
    beta = _num(threshold_record["beta"])
    if Path(procedure_record_path).read_bytes() != hp.canonical_bytes(hp._jsonable(procedure_record)):
        raise HarnessError("procedure record differs from the file on disk")
    _require_registered(registry_path, hp.PACKAGE_ID, record_sha256(procedure_record))
    _require_registered(registry_path, THRESHOLD_ID, record_sha256(threshold_record))
    _check_code(procedure_record)
    check_dev_composites(dev_composite_results, procedure_record)

    dest = custody.unseal(Path(tar_path), Path(registry_path), PACKAGE_ID, Path(dest), Path(abort_checks))
    manifest = _read_package(dest)
    genuine = list(manifest["genuine_ids"])
    excluded = dict(manifest["excluded_ids"])
    if set(genuine) & set(excluded) or set(genuine) | set(excluded) != set(test_ids(splits)):
        raise HarnessError("package ids do not match the registered test draws")
    if manifest.get("cal_mode", "labeled") != threshold_record.get("cal_mode", "labeled"):
        raise HarnessError("cal_mode differs between package and threshold record")

    items = [parse_item_id(i) for i in sorted(set(genuine) | set(excluded))]
    results = list(hp.run_items(items, data_root, linker, dest / "support.jsonl", None, store=True,
                                procedure_record_path=procedure_record_path, t=t))
    rows = [(r["id"], verdict_class(r["verdict"])) for r in results if r["id"] not in excluded]
    recall_final = recall_at(dev_composite_results, t)
    decision = decide(genuine, rows, recall_final, manifest["alpha"])
    by_id = {r["id"]: r for r in results}
    recall_freeze = procedure_record.get("recall", {})
    return hp._jsonable({
        "decision": decision,
        "threshold_record": threshold_record,
        "ppv": ppv_table(decision["x"], decision["n"], decision["U"], recall_final),
        "recall_final": recall_final,
        "recall_dev_freeze": recall_freeze.get(str(beta), recall_freeze.get(beta)),
        "n": decision["n"],
        "x": decision["x"],
        "verdict_counts": dict(sorted(Counter(by_id[i]["verdict"] for i in genuine).items())),
        "by_band": {f"{b}|{v}": c for (b, v), c in sorted(
            Counter((by_id[i]["band"], by_id[i]["verdict"]) for i in genuine).items())},
    })


# --------------------------------------------------------------------------
# Descriptive tables


def en_witness(sm: dict | None) -> bool:
    """EN-DOI control witnessed: the frozen linker's full-tuple witness predicate
    (``linker.py`` witness thresholds: title ≥ 0.80, author ≥ 0.5, year ≥ 0.5 and DOI
    equality score 1.0, on every element the citation carries), read from the support
    map's ``full_tuple``.  Separate from H2 verdicts, which never read ``full_tuple``.
    No map (no DOI to replay) → not witnessed."""
    if not sm:
        return False
    return (sm.get("full_tuple") or {}).get("status") == "witness"


def descriptive_tables(all_test_draw_results: Sequence[dict], labels: dict,
                       endoi_results: Sequence[dict], cal_results: Sequence[dict]) -> dict:
    """``labels`` keyed by the tool's case id (``final_labels`` output)."""
    def key(*parts) -> str:
        return "|".join(str(p) for p in parts)

    funnel: Counter = Counter()
    excluded_verdicts: Counter = Counter()
    genuine_by_band: Counter = Counter()
    zh_decisive: dict[str, bool] = {}
    for r in all_test_draw_results:
        label = labels.get(case_key(r["id"]))
        reason = "genuine" if is_genuine(label) else (label or "unlabeled")
        funnel[key(reason, r["band"])] += 1
        if reason == "genuine":
            genuine_by_band[key(r["band"], r["verdict"])] += 1
        else:
            excluded_verdicts[key(reason, r["verdict"])] += 1
        zh_decisive[r["doc_id"]] = verdict_class(r["verdict"]) in ("passed", "accuse")

    controls: dict[str, list[bool]] = {}
    for r in endoi_results:
        controls.setdefault(r["doc_id"], []).append(en_witness(r.get("support_map")))
    coverage = []
    for doc_id in sorted(zh_decisive):
        witnessed = controls.get(doc_id)
        coverage.append({
            "doc_id": doc_id,
            "zh_decisive": zh_decisive[doc_id],
            "en_controls": len(witnessed or []),
            "en_witness_rate": sum(witnessed) / len(witnessed) if witnessed else None,
            "missing_controls": not witnessed,
        })
    return {
        "exclusion_funnel": dict(sorted(funnel.items())),
        "excluded_verdicts": dict(sorted(excluded_verdicts.items())),
        "verdicts_by_band": dict(sorted(genuine_by_band.items())),
        "endoi_coverage": coverage,
        "endoi_missing_controls": sum(row["missing_controls"] for row in coverage),
        "cal": {
            "m": sum(1 for r in cal_results if r.get("s") is not None),
            "by_band": dict(sorted(Counter(r["band"] for r in cal_results).items())),
            "s_pos": sum(1 for r in cal_results if (r.get("s") or 0) > 0),
        },
    }
