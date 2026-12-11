"""P8 acceptance: only toy fixtures, the pinned core, and fake classifiers."""

from copy import deepcopy
import json
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest

from citelink import citetracer_adapter as adapter, h1a

pytestmark = pytest.mark.skipif(
    not adapter.CLONE_PATH.is_dir(), reason="optional pinned CiteTracer checkout is absent"
)


FIXTURES = Path(__file__).parent / "fixtures"
CASES = json.loads((FIXTURES / "citetracer_cases.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    def forbidden(*args, **kwargs):
        raise AssertionError("network forbidden in P8 fixtures")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


class FakeClassifier:
    model_id = adapter.MODEL

    def __init__(self, failures=0, response=None):
        self.calls = []
        self.failures = failures
        self.response = response or CASES["classifier_response"]

    def classify(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) <= self.failures:
            raise RuntimeError("canned classifier failure")
        return deepcopy(self.response)


def toy_item(records=None):
    records = deepcopy(records if records is not None else [CASES["pool_record"]])
    return {
        "item_id": "item:012345abcdef",
        "rendered": "王小明（2016）。圖書服務〔未出版之碩士論文〕。國立臺灣大學圖書資訊學系。",
        "pool": [r["record_id"] for r in records], "records": records,
    }


def comparison(fields):
    return {"field_status": {
        ("authors" if e == "author" else e):
        {"status": value[0], "score": value[1]} if isinstance(value, list)
        else {"status": value}
        for e, value in fields.items()
    }}


def test_pool_field_mapping_and_graduation_year():
    connector = adapter.DonorPoolConnector([CASES["pool_record"]])
    assert connector.name == "donor_pool"
    assert connector.search(None, None) == [CASES["mapped"]]
    rows = connector.search(None, None)
    rows[0]["authors"].clear()
    assert connector.search(None, None) == [CASES["mapped"]]
    english = dict(CASES["pool_record"], title_zh="", year=104)
    del english["學年"]
    assert adapter.DonorPoolConnector([english]).search(None, None)[0]["title"] == "Library services"
    assert "version_years" not in rows[0]


@pytest.mark.parametrize("case", CASES["ranking_cases"], ids=lambda c: c["name"])
def test_ranking_keys(case):
    adjudications = {rid: comparison(fields) for rid, fields in case["comparisons"].items()}
    result, fallback = adapter.rank_element({}, case["element"],
                                          [{"record_id": rid} for rid in case["pool"]], adjudications)
    assert result == case["expected"]
    assert fallback is False


@pytest.mark.parametrize("element", ["author", "year"])
@pytest.mark.parametrize("status,score", [("match", 1.0), ("candidate_missing", 0.5), ("mismatch", 0.0)])
def test_author_year_status_scores(element, status, score):
    key = "authors" if element == "author" else element
    assert adapter.numeric_score({"field_status": {key: {"status": status, "score": 99}}}, element) == score


def test_clone_scores_and_exact_year_tolerance():
    core = adapter._core()
    item = toy_item()
    mapped = adapter.DonorPoolConnector(item["records"]).search(None, None)[0]
    citation = core.models.CitationRecord("toy", title="圖書服務", authors=["王小明"],
                                          venue="國立臺灣大學圖書資訊學系", year=2016)
    candidate = core.matching.build_candidate_match(citation, "donor_pool", mapped)
    compared = core.adjudicate._build_comparison(citation, candidate, [])
    assert not hasattr(candidate, "score")
    assert all("score" not in compared["field_status"][f] for f in ("title", "authors", "year", "venue"))
    assert adapter.numeric_score(compared, "title") == core.matching.similarity(citation.title, candidate.title)
    assert adapter.numeric_score(compared, "venue") == core.matching.venue_match_score(citation.venue, candidate.venue)
    # Upstream drops non-ASCII text: title similarity compares two empty
    # normalized strings (1), venue_match_score rejects empty strings (0).
    assert adapter.numeric_score(compared, "venue") == 0.0
    assert adapter.aggregate_score(compared) == 3.0
    candidate.title = "完全不同的標題"
    assert core.adjudicate._build_comparison(citation, candidate, [])["field_status"]["title"]["status"] == "match"
    for delta in (-1, 1):
        assert core.adjudicate._compare_year(2016, 2016 + delta)["status"] == "mismatch"
    assert core.adjudicate._compare_year(2016, 2016)["status"] == "match"
    assert core.adjudicate._compare_year(2016, 2017, [2016])["status"] == "match"
    candidate.year = 2015
    assert adapter.numeric_score(core.adjudicate._build_comparison(citation, candidate, []), "year") == 0.0


@pytest.mark.parametrize("element", adapter.ELEMENTS)
def test_empty_adjudication_pool_order_fallback(element):
    records = [{"record_id": "z"}, {"record_id": "a"}]
    assert adapter.rank_element({}, element, records, {}) == (["z", "a"], True)
    assert adapter.rank_element({}, element, [], {}) == ([], True)


def test_all_mismatch_or_missing_falls_back():
    case = CASES["ranking_cases"][0]
    rows = [{"record_id": "z"}, {"record_id": "a"}]
    adjudications = {rid: comparison(case["comparisons"][rid]) for rid in ("z", "a")}
    assert adapter.rank_element({}, "title", rows, adjudications) == (["z", "a"], True)


@pytest.mark.parametrize("connectors", [None, [], [SimpleNamespace(name="crossref")],
                                        [SimpleNamespace(name="donor_pool")]])
def test_offline_assertion_rejects_non_pool(connectors):
    with pytest.raises(ValueError):
        adapter.assert_offline(SimpleNamespace(connectors=connectors))
    adapter.assert_offline(SimpleNamespace(connectors=[adapter.DonorPoolConnector([])]))


def test_offline_checked_before_classification():
    client = FakeClassifier()
    item = toy_item()
    with pytest.raises(ValueError, match="non-pool"):
        adapter.run_item(item, item["records"], client, {},
                         orchestrator=SimpleNamespace(connectors=[SimpleNamespace(name="crossref")]))
    assert not client.calls


def test_top_five_and_cache_hit():
    records = [dict(CASES["pool_record"], record_id=f"ndltd:{i:02d}") for i in reversed(range(9))]
    item, client, cache = toy_item(records), FakeClassifier(), {}
    result = adapter.run_item(item, records, client, cache)
    assert len(client.calls) == 5
    assert result["title"]["classified"] == [f"ndltd:{i:02d}" for i in range(5)]
    assert all(len(row["ranking"]) == 9 for row in result.values())
    assert len(cache) == 5
    assert adapter.run_item(item, records, client, cache) == result
    assert len(client.calls) == 5
    # Fingerprints avoid reusing a cached response after input changes.
    changed = dict(item, rendered=item["rendered"].replace("2016", "2017"))
    adapter.run_item(changed, records, client, cache)
    assert len(client.calls) == 10


def test_top_five_uses_deterministic_score():
    records = [dict(CASES["pool_record"], record_id=f"ndltd:{i:02d}", author="李大華") for i in range(6)]
    records[-1]["author"] = "王小明"  # High-scoring record wins despite pool/ID order.
    item = toy_item(records)
    result = adapter.run_item(item, records, FakeClassifier(), {})
    assert result["title"]["classified"] == ["ndltd:05", "ndltd:00", "ndltd:01", "ndltd:02", "ndltd:03"]


def test_classifier_upgrades_only_clone_supported_fields():
    fields = {"title": ["mismatch", .4], "author": "mismatch", "year": "mismatch", "venue": ["mismatch", .4]}
    compared = comparison(fields)
    adapter._apply_classification(compared, CASES["classifier_response"])
    assert [adapter._status(compared, e) for e in adapter.ELEMENTS] == ["mismatch", "match", "mismatch", "match"]
    # The clone's p1_variant is a discrepancy, not a match upgrade.
    response = deepcopy(CASES["classifier_response"])
    response["authors"]["overall"] = "p1_variant"
    compared = comparison(fields)
    adapter._apply_classification(compared, response)
    assert adapter._status(compared, "author") == "mismatch"
    fields["author"], fields["venue"] = "candidate_missing", ["candidate_missing", 0]
    compared = comparison(fields)
    adapter._apply_classification(compared, CASES["classifier_response"])
    assert adapter._status(compared, "author") == adapter._status(compared, "venue") == "candidate_missing"


def test_classifier_retry_then_success(monkeypatch):
    sleeps = []
    monkeypatch.setattr(adapter.time, "sleep", sleeps.append)
    item, client = toy_item(), FakeClassifier(failures=1)
    result = adapter.run_item(item, item["records"], client, {})
    assert len(client.calls) == 2 and sleeps == [.5]
    assert all(r["status"] == "ok" for r in result.values())


def test_classifier_error_fails_validation_and_regenerates(monkeypatch, tmp_path):
    sleeps = []
    monkeypatch.setattr(adapter.time, "sleep", sleeps.append)
    item, client = toy_item(), FakeClassifier(failures=99)
    cache, out = tmp_path / "cache.json", tmp_path / "error.json"
    result = adapter.run_split([item], client, cache, out)
    assert len(client.calls) == 3 and sleeps == [.5, 1.0]
    assert result["complete"] is False
    assert result["diagnostics"][item["item_id"]]["author"]["status"] == "error"
    assert result["diagnostics"][item["item_id"]]["venue"]["status"] == "error"
    pools = {item["item_id"]: item["pool"]}
    with pytest.raises(ValueError, match="not a list"):
        h1a.validate_rankings(result["rankings"], pools, h1a.all_keys(pools))
    assert json.loads(cache.read_text()) == {}
    repaired = adapter.run_split([item], FakeClassifier(), cache, tmp_path / "regenerated.json")
    h1a.validate_rankings(repaired["rankings"], pools, h1a.all_keys(pools))
    assert repaired["complete"] is True
    assert not (tmp_path / "outputs_complete_dev").exists()


@pytest.mark.parametrize("reason", ["UNRESOLVED: classifier returned no parseable verdict", "classifier LLM failed; fallback to p1_variant"])
def test_swallowed_clone_errors_are_not_success(reason, monkeypatch):
    monkeypatch.setattr(adapter.time, "sleep", lambda _: None)
    response = deepcopy(CASES["classifier_response"])
    response["authors"]["reason"] = reason
    client, item = FakeClassifier(response=response), toy_item()
    result = adapter.run_item(item, item["records"], client, {})
    assert len(client.calls) == 1
    assert result["author"]["status"] == "error"


def test_real_clone_field_classifier_with_fake_transport():
    calls = []
    class FakeTransport:
        def converse(self, **kwargs):
            calls.append(kwargs)
            return {"output": {"message": {"content": [{"text": json.dumps(CASES["classifier_response"])}]}}}
    row = dict(CASES["pool_record"], author="李大華", school="國立政治大學", dept="社會學系")
    item = toy_item([row])
    result = adapter.run_item(item, [row], FakeTransport(), {})
    assert len(calls) == 1
    assert calls[0]["modelId"] == adapter.MODEL
    assert calls[0]["inferenceConfig"]["temperature"] == 0
    assert result["author"]["fallback"] is False
    assert result["venue"]["fallback"] is False


@pytest.mark.parametrize("response_text", ["not JSON", "{}"])
def test_real_clone_malformed_responses_fail(response_text, monkeypatch):
    monkeypatch.setattr(adapter.time, "sleep", lambda _: None)
    calls = []
    class FakeTransport:
        def converse(self, **kwargs):
            calls.append(kwargs)
            return {"output": {"message": {"content": [{"text": response_text}]}}}
    row = dict(CASES["pool_record"], author="李大華", school="國立政治大學", dept="社會學系")
    item = toy_item([row])
    result = adapter.run_item(item, [row], FakeTransport(), {})
    assert len(calls) == 1
    assert result["author"]["status"] == result["venue"]["status"] == "error"


def test_broken_cache_entry_is_regenerated():
    item, client = toy_item(), FakeClassifier()
    cache = {json.dumps([item["item_id"], item["pool"][0]]): "corrupt entry"}
    result = adapter.run_item(item, item["records"], client, cache)
    assert len(client.calls) == 1
    assert result["author"]["status"] == "ok"


def fixture_items():
    fixture = json.loads((FIXTURES / "fixture-h1a.json").read_text(encoding="utf-8"))
    records = {r["record_id"]: r for r in fixture["records_ndltd"]}
    imap = h1a.item_map(fixture["composites"], "a" * 64)
    inverse = {cid: iid for iid, cid in imap.items()}
    items = [{"item_id": inverse[c["composite_id"]], "rendered": c["rendered"],
              "pool": fixture["expected"]["pools"][c["composite_id"]],
              "records": records} for c in fixture["composites"]]
    return items, fixture["expected"]["pools"], imap


def test_fixture_h1a_and_items_dev_validate(tmp_path):
    items, pools, imap = fixture_items()
    path = tmp_path / "items-dev.jsonl"
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    cache = tmp_path / "cache.json"
    client = FakeClassifier(response=CASES["different_response"])
    result = adapter.run_split(path, client, cache, tmp_path / "rankings.json")
    h1a.validate_rankings(result["rankings"], pools, h1a.all_keys(pools), imap)
    assert result["complete"] is True
    assert result["counts"]["n_items"] == len(items)
    for item in items:
        assert all(set(r) == set(item["pool"]) for r in result["rankings"][item["item_id"]].values())
    calls_before = len(client.calls)
    repeated = adapter.run_split(path, client, cache, tmp_path / "cached.json")
    assert len(client.calls) == calls_before
    assert repeated == result
    assert not (tmp_path / "outputs_complete_dev").exists()


def test_split_frequency_counts_and_empty_pool(tmp_path):
    row = dict(CASES["pool_record"], title_zh="", title_en="", author="", school="", dept="")
    item = toy_item([row])
    empty = dict(toy_item([]), item_id="item:fedcba543210")
    result = adapter.run_split([item, empty], FakeClassifier(), tmp_path / "cache.json", tmp_path / "out.json")
    assert result["complete"] is True
    for element in ("title", "author", "venue"):
        counts = result["counts"]["per_type"][element]
        assert counts["fallbacks"] == 2 and counts["fallback_frequency"] == 1.0
        assert counts["candidate_missing"] == 1 and counts["candidate_missing_frequency"] == 1.0
    for element in adapter.ELEMENTS:
        assert result["rankings"][empty["item_id"]][element] == []


def test_input_firewall_and_no_overwrites(tmp_path):
    item = toy_item()
    for key in adapter.FORBIDDEN:
        with pytest.raises(ValueError, match="evaluator-only"):
            adapter.run_item(dict(item, **{key: {}}), item["records"], FakeClassifier(), {})
    with pytest.raises(ValueError, match="method-facing"):
        adapter.run_split(tmp_path / "composites-dev.jsonl", FakeClassifier(), tmp_path / "cache", tmp_path / "out")
    with pytest.raises(ValueError, match="duplicate item_id"):
        adapter.run_split([item, item], FakeClassifier(), tmp_path / "cache", tmp_path / "out")
    out = tmp_path / "out"
    out.write_text("preserved")
    with pytest.raises(FileExistsError):
        adapter.run_split([item], FakeClassifier(), tmp_path / "cache", out)
    assert out.read_text() == "preserved"
    with pytest.raises(ValueError, match="unique"):
        adapter.DonorPoolConnector([CASES["pool_record"], CASES["pool_record"]])


def test_empty_split_does_not_certify_completion(tmp_path):
    result = adapter.run_split([], FakeClassifier(), tmp_path / "cache", tmp_path / "out")
    assert result["complete"] is False


def test_interrupted_cache_write_preserves_previous_cache(monkeypatch, tmp_path):
    item = toy_item()
    cache, out = tmp_path / "cache.json", tmp_path / "out.json"
    adapter.run_split([item], FakeClassifier(), cache, tmp_path / "first.json")
    previous = cache.read_bytes()
    original_dump = adapter.json.dump

    def interrupted_dump(value, stream, **kwargs):
        stream.write('{"partial":')
        stream.flush()
        raise KeyboardInterrupt("simulated crash mid-write")

    monkeypatch.setattr(adapter.json, "dump", interrupted_dump)
    with pytest.raises(KeyboardInterrupt, match="simulated crash"):
        adapter.run_split([item], FakeClassifier(), cache, out)
    assert cache.read_bytes() == previous
    assert isinstance(json.loads(cache.read_text()), dict)
    assert not out.exists()
    assert not list(tmp_path.glob(".cache.json.*.tmp"))
    monkeypatch.setattr(adapter.json, "dump", original_dump)
    client = FakeClassifier()
    assert adapter.run_split([item], client, cache, out)["complete"] is True
    assert not client.calls  # The old cache remains usable by the next run.


def test_cache_replace_is_same_directory_and_complete(monkeypatch, tmp_path):
    item, cache = toy_item(), tmp_path / "cache.json"
    original_replace, replacements = adapter.os.replace, []

    def replace(source, destination):
        assert source.parent == destination.parent == tmp_path
        assert source != destination
        assert isinstance(json.loads(source.read_text()), dict)
        replacements.append((source, destination))
        return original_replace(source, destination)

    monkeypatch.setattr(adapter.os, "replace", replace)
    adapter.run_split([item], FakeClassifier(), cache, tmp_path / "out.json")
    assert [destination for _, destination in replacements] == [cache, tmp_path / "out.json"]
    assert json.loads(cache.read_text())


def test_failed_cache_replace_preserves_old_file(monkeypatch, tmp_path):
    item, cache = toy_item(), tmp_path / "cache.json"
    cache.write_text("{}\n")

    def fail_replace(*args):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(adapter.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failure"):
        adapter.run_split([item], FakeClassifier(), cache, tmp_path / "out.json")
    assert cache.read_text() == "{}\n"
    assert not list(tmp_path.glob(".cache.json.*.tmp"))


@pytest.mark.parametrize("failure", ["dump", "fsync", "replace"])
def test_aborted_output_write_leaves_no_file_and_can_rerun(failure, monkeypatch, tmp_path):
    item = toy_item()
    cache, out = tmp_path / "cache.json", tmp_path / "out.json"
    original_dump = adapter.json.dump
    original_replace = adapter.os.replace

    def interrupted_dump(value, stream, **kwargs):
        if value.get("schema") == "citelink.h1a.citetracer/1":
            if failure == "dump":
                stream.write('{"partial":')
                raise KeyboardInterrupt("simulated output crash")
            if failure == "fsync":
                patch.setattr(adapter.os, "fsync", interrupted_fsync)
        return original_dump(value, stream, **kwargs)

    def interrupted_fsync(fd):
        raise OSError("simulated output fsync failure")

    def interrupted_replace(source, destination):
        if destination == out and failure == "replace":
            raise OSError("simulated output replace failure")
        return original_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(adapter.json, "dump", interrupted_dump)
        patch.setattr(adapter.os, "replace", interrupted_replace)
        with pytest.raises((KeyboardInterrupt, OSError), match="simulated output"):
            adapter.run_split([item], FakeClassifier(), cache, out)
    assert not out.exists()
    assert not list(tmp_path.glob(".out.json.*.tmp"))
    client = FakeClassifier()
    assert adapter.run_split([item], client, cache, out)["complete"] is True
    assert not client.calls
    assert json.loads(out.read_text())["complete"] is True


# --- Deviation C (post-hoc sensitivity, not preregistered) ------------------------------

def test_unicode_normalizer_keeps_cjk_and_frozen_namespace_unchanged():
    frozen, unicode = adapter._core(), adapter._core("unicode")
    assert frozen.matching.normalize_title("圖書服務") == ""
    assert unicode.matching.normalize_title("圖書服務：研究") == "圖書服務研究"
    assert unicode.matching.similarity("圖書服務", "完全不同") < 0.5
    assert unicode.matching.venue_match_score("國立臺灣大學圖書資訊學系", "國立臺灣大學圖書資訊學系") == 1.0
    # Loading the variant leaves the frozen namespace's clone function in place.
    assert frozen.matching.normalize_title("圖書服務") == ""
    assert frozen.matching.similarity("圖書服務", "完全不同") == 1.0  # both fold to the empty string
    assert adapter._core("ascii").matching is frozen.matching
    with pytest.raises(ValueError, match="normalizer"):
        adapter._core("nfkd")


def test_unicode_variant_separates_cjk_titles():
    citation_title = "圖書服務"
    records = [dict(CASES["pool_record"], record_id="ndltd:00", title_zh="完全不同的標題"),
               dict(CASES["pool_record"], record_id="ndltd:01", title_zh=citation_title)]
    item = toy_item(records)
    frozen = adapter.run_item(item, records, FakeClassifier(), {})
    unicode = adapter.run_item(item, records, FakeClassifier(), {}, normalizer="unicode")
    assert unicode["title"]["ranking"][0] == "ndltd:01"
    # Frozen behavior: both CJK titles normalize to '' and tie, record_id decides.
    assert frozen["title"]["ranking"][0] == "ndltd:00"


def test_default_path_identical_after_unicode_run(tmp_path):
    items, _, _ = fixture_items()
    client = FakeClassifier(response=CASES["different_response"])
    before = adapter.run_split(items, client, tmp_path / "c1.json", tmp_path / "frozen1.json")
    calls = len(client.calls)
    adapter.run_split(items, client, tmp_path / "c2.json", tmp_path / "unicode.json", normalizer="unicode")
    empty_cache_calls = len(client.calls) - calls
    after = adapter.run_split(items, client, tmp_path / "c3.json", tmp_path / "frozen2.json")
    assert (tmp_path / "frozen1.json").read_bytes() == (tmp_path / "frozen2.json").read_bytes()
    assert before == after and "normalizer" not in before
    payload = json.loads((tmp_path / "unicode.json").read_text(encoding="utf-8"))
    assert payload["normalizer"] == "unicode" and "not preregistered" in payload["deviation"]
    # Classifier inputs are normalizer-independent: a frozen cache seeds the variant.
    calls = len(client.calls)
    adapter.run_split(items, client, tmp_path / "c1.json", tmp_path / "unicode2.json", normalizer="unicode")
    assert len(client.calls) - calls < empty_cache_calls
