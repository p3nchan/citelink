"""Deterministic document splits and per-document citation draws."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path

from .parse import parse


SCHEMA = "citelink.splits/1"
DEFINITIONS_VERSION = "2026-09-23"


def _jsonl(path: Path) -> Iterable[dict]:
    """Yield JSON objects from *path*, reporting malformed input with its line."""

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        yield value


def _sample_doc_ids(path: Path) -> set[str]:
    doc_ids: set[str] = set()
    for row in _jsonl(path):
        if "doc_id" not in row:
            raise ValueError(f"{path}: sample row is missing doc_id")
        doc_ids.add(str(row["doc_id"]))
    return doc_ids


def _fixture_texts(directory: Path) -> set[str]:
    texts: set[str] = set()
    for path in sorted(directory.glob("*.jsonl")):
        for row in _jsonl(path):
            for key in ("raw", "citation", "text"):
                value = row.get(key)
                if isinstance(value, str):
                    texts.add(value)
    return texts


def _doc_id(path: Path) -> str:
    return path.name[: -len(".refs.jsonl")]


def _canonical_doc_id(value: object) -> str:
    doc_id = str(value).strip()
    if doc_id.startswith("tdr-"):
        doc_id = doc_id[len("tdr-") :]
    return doc_id


def canonical_bytes(value: object) -> bytes:
    """Return the preregistered canonical JSON representation."""

    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def make_splits(
    data_root: Path,
    sample: Path,
    fixtures: Path,
    burn: Iterable[str],
    ledger_ids: Iterable[str],
    n_cal: int,
    seed: int,
    freeze_manifest_sha256: str,
) -> dict:
    """Build the deterministic split record without writing it to disk."""

    data_root = Path(data_root)
    sample = Path(sample)
    fixtures = Path(fixtures)
    if n_cal < 0:
        raise ValueError("n_cal must not be negative")

    sample_ids = _sample_doc_ids(sample)
    fixture_texts = _fixture_texts(fixtures)
    manual_ids = {
        canonical
        for doc_id in burn
        if (canonical := _canonical_doc_id(doc_id))
    }
    ledger_doc_ids = {
        canonical
        for doc_id in ledger_ids
        if (canonical := _canonical_doc_id(doc_id))
    }

    references: dict[str, list[dict]] = {}
    eligible: dict[str, list[tuple[int, str]]] = {}
    dropped_no_parse_ok: set[str] = set()
    reasons: dict[str, set[str]] = {}
    for doc_id in sample_ids:
        reasons.setdefault(doc_id, set()).add("sample")
    for doc_id in manual_ids:
        reasons.setdefault(doc_id, set()).add("manual")
    for doc_id in ledger_doc_ids:
        reasons.setdefault(doc_id, set()).add("ledger")

    paths = sorted(
        path
        for path in (data_root / "extracted").glob("*.refs.jsonl")
        if not path.name.startswith("_")
    )
    for path in paths:
        doc_id = _doc_id(path)
        rows = list(_jsonl(path))
        references[doc_id] = rows

        if any(
            isinstance(row.get("raw"), str)
            and row["raw"].strip() in fixture_texts
            for row in rows
        ):
            reasons.setdefault(doc_id, set()).add("fixture")

        candidates = [
            row
            for row in rows
            if row.get("class") == "zh_thesis" and row.get("doi") in (None, "")
        ]
        eligible_citations: list[tuple[int, str]] = []
        for row in candidates:
            parsed = parse(row)
            if parsed.parse_ok:
                idx = row.get("idx")
                if not isinstance(idx, int) or isinstance(idx, bool):
                    raise ValueError(f"{path}: eligible citation has a non-integer idx")
                band = "pre_index" if parsed.year <= 2013 else "index"
                eligible_citations.append((idx, band))
        eligible_citations.sort(key=lambda item: item[0])
        if eligible_citations:
            eligible[doc_id] = eligible_citations
        elif candidates:
            dropped_no_parse_ok.add(doc_id)

    burned_docs = set(reasons)
    eligible_docs = set(eligible)
    dev_docs = eligible_docs & burned_docs
    pool = sorted(eligible_docs - burned_docs)
    random.Random(seed).shuffle(pool)
    if n_cal >= len(pool):
        raise ValueError(
            f"n_cal ({n_cal}) must be smaller than the eligible unburned pool ({len(pool)})"
        )
    cal_docs = set(pool[:n_cal])
    test_docs = set(pool[n_cal:])

    dev = [
        {"doc_id": doc_id, "reasons": sorted(reasons[doc_id])}
        for doc_id in sorted(dev_docs)
    ]
    cal = [
        {
            "doc_id": doc_id,
            "citations": [idx for idx, _band in eligible[doc_id]],
        }
        for doc_id in sorted(cal_docs)
    ]
    test: list[dict] = []
    test_band = {"pre_index": 0, "index": 0}
    for doc_id in sorted(test_docs):
        choices = eligible[doc_id]
        idx = random.Random(f"{seed}:{doc_id}").choice(
            sorted(item[0] for item in choices)
        )
        band = next(item_band for item_idx, item_band in choices if item_idx == idx)
        test.append({"doc_id": doc_id, "idx": idx, "band": band})
        test_band[band] += 1

    assigned_holdout = cal_docs | test_docs
    burned_holdout = burned_docs & assigned_holdout
    if burned_holdout:
        raise ValueError(
            "burned documents assigned to cal/test: " + ", ".join(sorted(burned_holdout))
        )

    burn_record = []
    for doc_id in sorted(burned_docs):
        doc_reasons = set(reasons[doc_id])
        if doc_id not in references:
            doc_reasons.add("no_extracted_file")
        burn_record.append(
            {
                "doc_id": doc_id,
                "reasons": sorted(doc_reasons),
                "eligible": doc_id in eligible_docs,
            }
        )
    recorded_burn_ids = {item["doc_id"] for item in burn_record}
    missing_ledger_ids = ledger_doc_ids - recorded_burn_ids
    if missing_ledger_ids:
        raise ValueError(
            "ledger documents missing from burn_record: "
            + ", ".join(sorted(missing_ledger_ids))
        )

    counts = {
        "docs_with_refs": len(references),
        "eligible_docs": len(eligible_docs),
        "docs_dropped_no_parse_ok": len(dropped_no_parse_ok),
        "burned_eligible": len(burned_docs & eligible_docs),
        "burned_not_eligible": len(burned_docs - eligible_docs),
        "burned_total": len(burned_docs),
        "dev": len(dev),
        "cal": len(cal),
        "test": len(test),
        "cal_citations": sum(len(item["citations"]) for item in cal),
        "test_band": test_band,
    }
    return {
        "schema": SCHEMA,
        "seed": seed,
        "freeze_manifest_sha256": freeze_manifest_sha256,
        "n_cal_requested": n_cal,
        "definitions_version": DEFINITIONS_VERSION,
        "counts": counts,
        "burn_record": burn_record,
        "dev": dev,
        "cal": cal,
        "test": test,
    }


__all__ = ["canonical_bytes", "make_splits"]
