"""P8 closed-pool comparator using the pinned CiteTracer core, without config.json.

Only method-facing items (opaque item_id, rendered, pool, records) are inputs.
The caller enforces the G3 opening boundary for test items. Retrieval is offline;
the injected FieldClassifier is the only component permitted to call an LLM.
Pass a classifier exposing CiteTracer's ``classify`` signature, or an explicitly
constructed OpenAI converse shim; this module never constructs an API client.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from functools import lru_cache
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unicodedata

from . import h1a
from .parse import parse

ELEMENTS = ("title", "author", "year", "venue")
STATUS_ORDER = ("match", "candidate_missing", "mismatch")
STATUS_SCORES = dict(zip(STATUS_ORDER, (1.0, 0.5, 0.0)))
CLONE_PATH = Path("./vendor/citetracer")
CLONE_COMMIT = "0483831f017433b8361f2abf0567f075dd86ce70"
MODEL = "gpt-6-luna"
MAX_CANDIDATES = 5
FORBIDDEN = {"composite_id", "host_doc_id", "donors", "gold", "template", "values", "works"}
# "ascii" is the frozen P8 behavior. "unicode" is Deviation C, a post-hoc sensitivity
# variant (not preregistered): the clone's normalize_text folds CJK to '' via ASCII.
NORMALIZERS = ("ascii", "unicode")
_NAMESPACES = {"ascii": "_citelink_p8_citetracer", "unicode": "_citelink_p8_citetracer_unicode"}


def normalize_text_unicode(value: str) -> str:
    """Deviation C: NFKC, lowercase, non-word characters to spaces, collapsed whitespace."""
    if not value:
        return ""
    value = unicodedata.normalize("NFKC", value).lower()
    value = re.sub(r"[^\w\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _check_normalizer(normalizer):
    if normalizer not in NORMALIZERS:
        raise ValueError(f"unknown P8 normalizer {normalizer!r}")


@lru_cache(maxsize=None)
def _core(normalizer: str = "ascii"):
    _check_normalizer(normalizer)
    head = subprocess.run(
        ["git", "-C", str(CLONE_PATH), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if head != CLONE_COMMIT:
        raise RuntimeError(f"CiteTracer commit differs from {CLONE_COMMIT}")
    # A private namespace avoids global sys.path changes and the upstream core
    # __init__ (which imports the full verifier). All relative imports still use
    # the actual, unmodified clone files. These four modules need only stdlib.
    # Deviation C loads the same files into a second namespace and replaces only
    # that namespace's normalize_text, so the frozen namespace is never touched.
    name = _NAMESPACES[normalizer]
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(CLONE_PATH / "packages/core")]
        sys.modules[name] = package
    if normalizer == "unicode":
        importlib.import_module(f"{name}.normalize").normalize_text = normalize_text_unicode
    modules = {m: importlib.import_module(f"{name}.{m}") for m in
               ("models", "matching", "adjudicate", "bedrock_agents")}
    if modules["adjudicate"]._RELAXED_FIELDS:
        raise RuntimeError("CiteTracer relaxed fields must be disabled")
    return SimpleNamespace(**modules)


def _ids(records):
    ids = [r["record_id"] for r in records]
    if not all(isinstance(rid, str) and rid for rid in ids) or len(set(ids)) != len(ids):
        raise ValueError("pool IDs must be unique nonempty strings")
    return ids


class DonorPoolConnector:
    name = "donor_pool"

    def __init__(self, pool_records):
        self.records = deepcopy(list(pool_records))
        _ids(self.records)

    def search(self, citation, policy) -> list[dict]:
        """Map public fields only; never filter, reorder or query a source."""
        result = []
        for row in self.records:
            year = row.get("學年", row.get("year"))
            result.append({
                "record_id": row["record_id"],
                "title": row.get("title_zh") or row.get("title_en") or "",
                "authors": [row["author"]] if row.get("author") else [],
                "year": int(year) + 1912 if year is not None else None,
                "venue": (row.get("school") or "") + (row.get("dept") or ""),
            })
        return result


def assert_offline(orchestrator) -> None:
    """Validate retrieval connectors, independently of the classifier transport."""
    connectors = getattr(orchestrator, "connectors", None)
    if not isinstance(connectors, (list, tuple)) or not connectors:
        raise ValueError("a donor-pool-only orchestrator is required")
    if any(type(c) is not DonorPoolConnector for c in connectors):
        raise ValueError("non-pool connector configured")


def _field(comparison, element):
    if element not in ELEMENTS:
        raise ValueError(f"unknown element {element}")
    return comparison["field_status"]["authors" if element == "author" else element]


def _status(comparison, element):
    status = _field(comparison, element)["status"]
    # The clone emits both_missing when neither side makes a claim; there is
    # no match evidence. Keep that raw status in diagnostics, rank as mismatch.
    if status == "both_missing":
        return "mismatch"
    if status not in STATUS_ORDER:
        raise ValueError(f"unsupported CiteTracer status {status!r}")
    return status


def numeric_score(comparison, element, normalizer="ascii") -> float:
    """Clone title/venue similarity; author/year use the frozen status mapping.

    At the pinned commit neither CandidateMatch nor _build_comparison retains
    scores. Reconstruct the title/venue values with matching.py's exact helpers
    (not normalized adjudication equality and not year_consistency's ±1 credit).
    A supplied score is accepted for fixture comparisons and future serializers.
    """
    field = _field(comparison, element)
    if element in ("title", "venue"):
        if "score" in field:
            score = float(field["score"])
        else:
            normalize = _core(normalizer).matching
            function = normalize.similarity if element == "title" else normalize.venue_match_score
            score = function(field.get("reference") or "", field.get("candidate") or "")
        if not math.isfinite(score):
            raise ValueError("nonfinite field score")
        return score
    return STATUS_SCORES[_status(comparison, element)]


def aggregate_score(comparison, normalizer="ascii") -> float:
    return sum(numeric_score(comparison, e, normalizer) for e in ELEMENTS)


def rank_element(item, element, pool_records, adjudications, normalizer="ascii") -> tuple[list[str], bool]:
    ids = _ids(pool_records)
    if not any(_status(adjudications[rid], element) == "match"
               for rid in ids if rid in adjudications):
        return ids, True
    # Missing adjudications provide no evidence; retain them after scored ones.
    def key(rid):
        if rid not in adjudications:
            return (len(STATUS_ORDER), 0, 0, rid)
        comparison = adjudications[rid]
        return (STATUS_ORDER.index(_status(comparison, element)),
                -numeric_score(comparison, element, normalizer), -aggregate_score(comparison, normalizer), rid)
    return sorted(ids, key=key), False


def _check_item(item):
    if FORBIDDEN.intersection(item):
        raise ValueError("item carries evaluator-only fields")
    if not isinstance(item.get("item_id"), str) or not item["item_id"].startswith("item:"):
        raise ValueError("opaque item_id required")
    if not isinstance(item.get("rendered"), str):
        raise ValueError("rendered string required")


def _pool_records(item):
    records = item["records"]
    by_id = records if isinstance(records, Mapping) else {r["record_id"]: r for r in records}
    if not isinstance(records, Mapping):
        _ids(records)
    ordered = [by_id[rid] for rid in item["pool"]]
    if _ids(ordered) != item["pool"]:
        raise ValueError("pool IDs and records disagree")
    return ordered


def _classification_payload(result):
    result = asdict(result) if is_dataclass(result) else deepcopy(result)
    if not isinstance(result, Mapping):
        raise ValueError("classifier returned no verdicts")
    for field, allowed in (("authors", {"exact", "r2_initial", "p1_variant", "h2_error"}),
                           ("venue", {"exact", "alias", "different"})):
        verdict = result.get(field, {})
        reason = str(verdict.get("reason", "")).lower()
        if verdict.get("overall") not in allowed or any(
            s in reason for s in ("unresolved:", "classifier llm failed", "conservative fallback")
        ):
            raise ValueError(f"unresolved classifier {field}")
    return dict(result)


def _apply_classification(comparison, response):
    # Match upstream cascading_agents' upgrades: p1_variant stays mismatch;
    # candidate_missing is never upgraded. Title and year are never LLM-touched.
    for field, accepted in (("authors", {"exact", "r2_initial"}), ("venue", {"exact", "alias"})):
        entry = comparison["field_status"][field]
        entry["classification"] = response[field]
        if entry["status"] == "mismatch" and response[field]["overall"] in accepted:
            entry["_rule_status"] = entry["status"]
            entry["status"] = "match"


def run_item(item, pool_records, client, cache, *, orchestrator=None, normalizer="ascii") -> dict[str, dict]:
    # Imported here because the client also uses the adapter's payload validator.
    from .p8_openai_client import P8APIError

    _check_item(item)
    _check_normalizer(normalizer)
    pool_records = list(pool_records)
    ids = _ids(pool_records)
    if "pool" in item and ids != item["pool"]:
        raise ValueError("pool records must follow the item's pool order")
    connector = DonorPoolConnector(pool_records)
    assert_offline(orchestrator if orchestrator is not None else SimpleNamespace(connectors=[connector]))
    core = _core(normalizer)
    parsed = parse({"raw": item["rendered"], "class": "zh_thesis", "doi": None})
    if not parsed.parse_ok:
        raise ValueError("frozen parser rejects rendered citation")
    citation = core.models.CitationRecord(
        citation_id=item["item_id"], raw_text=item["rendered"], title=parsed.title,
        authors=list(parsed.authors), year=parsed.year, venue=parsed.venue,
    )
    mapped = connector.search(citation, None)
    comparisons, candidates = {}, {}
    for record in mapped:
        rid = record["record_id"]
        candidate = core.matching.build_candidate_match(citation, connector.name, record)
        candidates[rid] = candidate
        comparisons[rid] = core.adjudicate._build_comparison(citation, candidate, candidate.conflicts)
    # The clone exposes no aggregate/deterministic rank score at this commit.
    # Use the frozen adapter sum before classification, then record_id.
    selected = sorted(ids, key=lambda rid: (-aggregate_score(comparisons[rid], normalizer), rid))[:MAX_CANDIDATES]
    classifier = client if hasattr(client, "classify") else core.bedrock_agents.BedrockFieldClassifier(client, MODEL)
    if getattr(classifier, "model_id", MODEL) != MODEL:
        raise ValueError(f"classifier model must be {MODEL}")
    if hasattr(classifier, "check_usable"):
        classifier.check_usable()
    errors = {}
    for rid in selected:
        key = json.dumps([item["item_id"], rid], ensure_ascii=False)
        fingerprint = hashlib.sha256(json.dumps(
            [CLONE_COMMIT, MODEL, item["rendered"], candidates[rid].raw_record],
            sort_keys=True, ensure_ascii=False,
        ).encode()).hexdigest()
        cached = cache.get(key)
        response = None
        if isinstance(cached, Mapping) and cached.get("fingerprint") == fingerprint:
            try:
                response = _classification_payload(cached["response"])
            except (ValueError, KeyError, TypeError, AttributeError):
                pass  # Incomplete/failed entries are regenerated, never reused.
        if response is None:
            candidate = candidates[rid]
            for attempt in range(3):
                try:
                    raw_response = classifier.classify(
                        citation_authors=citation.authors, candidate_authors=candidate.authors,
                        citation_venue=citation.venue, candidate_venue=candidate.venue,
                        citation_publisher="", candidate_publisher="",
                    )
                except P8APIError as exc:
                    # The client owns HTTP retries, including their total budget.
                    errors[rid] = type(exc).__name__
                    break
                except Exception as exc:
                    if attempt == 2:
                        errors[rid] = type(exc).__name__
                    else:
                        time.sleep(0.5 * (2 ** attempt))
                    continue
                try:
                    response = _classification_payload(raw_response)
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    # A completed response (including upstream fallback verdicts)
                    # must not trigger another potentially paid request.
                    errors[rid] = type(exc).__name__
                else:
                    cache[key] = {"fingerprint": fingerprint, "response": response}
                break
        if response is not None:
            _apply_classification(comparisons[rid], response)
    result = {}
    for element in ELEMENTS:
        ranking, fallback = rank_element(item, element, pool_records, comparisons, normalizer)
        failed = bool(errors) and element in ("author", "venue")
        result[element] = {
            "ranking": None if failed else ranking,
            "status": "error" if failed else "ok", "fallback": False if failed else fallback,
            "candidate_missing": sum(_status(c, element) == "candidate_missing" for c in comparisons.values()),
            "n_candidates": len(ids), "classified": selected,
            "errors": errors if failed else {},
        }
    return result


def run_split(items, client, cache_path, out_path, *, normalizer="ascii") -> dict:
    """Write rankings plus diagnostics; failed elements use null, never abstain.

    No completion marker is written: the lifecycle CLI may mark a real dev run
    complete only after validating this output. Fixture runs cannot certify dev.
    """
    _check_normalizer(normalizer)
    out, cache_file = Path(out_path), Path(cache_path)
    if out.resolve() == cache_file.resolve():
        raise ValueError("cache and output paths must differ")
    if out.exists():
        raise FileExistsError(out)
    if hasattr(client, "check_usable"):
        client.check_usable()
    if isinstance(items, (str, Path)):
        path = Path(items)
        if path.name not in {"items-dev.jsonl", "items-qa.jsonl", "items-test.jsonl"}:
            raise ValueError("only method-facing items-<split>.jsonl may be read")
        with path.open(encoding="utf-8") as stream:
            items = [json.loads(line) for line in stream if line.strip()]
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    if not isinstance(cache, dict):
        raise ValueError("classifier cache must be a mapping")
    rankings, diagnostics, fallback, pools = {}, {}, {}, {}
    for item in items:
        _check_item(item)
        iid = item["item_id"]
        if iid in rankings:
            raise ValueError("duplicate item_id")
        records = _pool_records(item)
        result = run_item(item, records, client, cache, normalizer=normalizer)
        rankings[iid] = {e: result[e]["ranking"] for e in ELEMENTS}
        fallback[iid] = {e: result[e]["fallback"] for e in ELEMENTS}
        diagnostics[iid] = result
        pools[iid] = _ids(records)
        # A killed writer may leave a partial temp file, never a partial cache.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=cache_file.parent,
                prefix=f".{cache_file.name}.", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(cache, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, cache_file)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    counts = {"n_items": len(rankings), "per_type": {}}
    for e in ELEMENTS:
        rows = [d[e] for d in diagnostics.values()]
        n, candidates = len(rows), sum(r["n_candidates"] for r in rows)
        falls = sum(r["fallback"] for r in rows)
        missing = sum(r["candidate_missing"] for r in rows)
        counts["per_type"][e] = {
            "fallbacks": falls, "fallback_frequency": falls / n if n else 0.0,
            "candidate_missing": missing,
            "candidate_missing_frequency": missing / candidates if candidates else 0.0,
            "n_candidates": candidates, "errors": sum(r["status"] == "error" for r in rows),
        }
    complete = bool(rankings)
    try:
        h1a.validate_rankings(rankings, pools, h1a.all_keys(pools))
    except ValueError:
        complete = False
    payload = {"schema": "citelink.h1a.citetracer/1", "clone_commit": CLONE_COMMIT,
               "model": MODEL, "rankings": rankings, "fallback": fallback,
               "diagnostics": diagnostics, "counts": counts, "complete": complete}
    if normalizer != "ascii":  # the frozen payload stays byte-identical
        payload["normalizer"] = normalizer
        payload["deviation"] = "C (post-hoc sensitivity, not preregistered)"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=out.parent,
            prefix=f".{out.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if out.exists():
            raise FileExistsError(out)
        os.replace(temporary, out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return payload
