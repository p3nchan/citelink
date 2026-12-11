from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from citelink.adapters import AdapterResult, NclAdapter, Record, SnapshotStore
from citelink.linker import (
    Linker,
    LinkerConfig,
    ParsedCitation,
    PoolRecord,
    ROUTING,
    is_known_non_taiwan,
    score_author,
    score_doi,
    score_title,
    score_venue,
    score_year,
)
from citelink.ndltd import Candidate, NdltdRecord


FIXTURES = Path(__file__).parent / "fixtures"
NO_WITNESS_FIXTURE = FIXTURES / "linker_no_witness_16.jsonl"


def pool_record(**changes: object) -> PoolRecord:
    values: dict[str, object] = {
        "record_id": "openalex:W9000000122",
        "source": "openalex",
        "titles": ("Synthetic Paper on Imaginary Archive Gardens",),
        "authors": ("Jane Doe", "John Roe"),
        "years": (2013,),
        "venue": "SYNTHETIC EXAMPLE JOURNAL",
        "doi": "10.9999/synthetic.paper003",
    }
    values.update(changes)
    return PoolRecord(**values)  # type: ignore[arg-type]


def adapter_record(**changes: object) -> Record:
    values: dict[str, object] = {
        "source": "openalex",
        "record_id": "openalex:W9000000122",
        "title": "Synthetic Paper on Imaginary Archive Gardens",
        "authors": ("Jane Doe", "John Roe"),
        "year": 2013,
        "venue": "SYNTHETIC EXAMPLE JOURNAL",
        "doi": "10.9999/synthetic.paper003",
        "type": "article",
        "url": None,
        "metadata_available": True,
        "raw": {},
    }
    values.update(changes)
    return Record(**values)  # type: ignore[arg-type]


def result(
    source: str,
    op: str,
    query: dict,
    records: tuple[Record, ...] = (),
    status: str | None = None,
) -> AdapterResult:
    return AdapterResult(
        status=status or ("hit" if records else "no_match"),  # type: ignore[arg-type]
        source=source,
        op=op,
        query=query,
        records=records,
        http_status=200,
        error=None,
        retry_after_s=None,
        from_snapshot=True,
        elapsed_ms=0,
        meta={},
    )


def ndltd_record(
    record_id: str,
    title: str,
    author: str,
    year: int = 111,
) -> NdltdRecord:
    return NdltdRecord(
        record_id=record_id,
        title_zh=title,
        title_en=None,
        school="國立臺灣大學",
        dept="圖書資訊學系",
        year=year,
        degree="碩士",
        author=author,
        advisor=None,
        url=None,
    )


def candidate(record: NdltdRecord) -> Candidate:
    return Candidate(record, 1.0, None, None, None, None, None, "below")


class FakeIndex:
    def __init__(self, records: list[NdltdRecord]) -> None:
        self.records = records
        self.calls: list[dict] = []

    def search(self, **query: object) -> list[Candidate]:
        self.calls.append(dict(query))
        if query.get("title"):
            return [candidate(record) for record in self.records if record.title_zh == query["title"]]
        if query.get("author"):
            return [candidate(record) for record in self.records if record.author == query["author"]]
        return []


class ParsedCitationTests(unittest.TestCase):
    def test_missing_fields_and_scalar_authors_are_tolerated(self) -> None:
        citation = ParsedCitation.from_dict(
            {"authors": "甲、乙;丙 & 丁 and 戊", "title": "中文題名", "year": "2023"}
        )
        self.assertEqual(citation.authors, ("甲", "乙", "丙", "丁", "戊"))
        self.assertEqual(citation.year, 2023)
        self.assertEqual(citation.source_type, "unknown")
        self.assertEqual(citation.lang, "zh")
        self.assertIsNone(citation.doi)

    def test_unknown_source_type_uses_unknown_route(self) -> None:
        citation = ParsedCitation.from_dict({"source_type": "future_type", "title": "A title"})
        linked = Linker(None, None, None).link(citation)
        self.assertEqual(linked.source_type, "unknown")
        self.assertEqual(linked.channels, {"openalex": "not_configured"})

    def test_routing_table_is_complete(self) -> None:
        self.assertEqual(
            set(ROUTING),
            {"zh_thesis", "zh_journal", "zh_other", "en_doi", "en_other", "unknown"},
        )

    def test_ditto_author_markers_are_treated_as_missing(self) -> None:
        for marker in ("──", "───", "—"):
            with self.subTest(marker=marker):
                citation = ParsedCitation.from_dict(
                    {"authors": [marker], "title": "題名", "source_type": "zh_thesis"}
                )
                self.assertEqual(citation.authors, ())


class ScoringTests(unittest.TestCase):
    def test_witness_title_threshold_is_distinct_from_support_threshold(self) -> None:
        config = LinkerConfig()
        self.assertEqual(config.witness_title, 0.80)
        self.assertEqual(config.title_support, 0.85)

    def test_required_author_vectors(self) -> None:
        record = pool_record(authors=("Jane Doe",))
        self.assertEqual(score_author(("Doe, J.",), record), 1.0)
        self.assertEqual(score_author(("Doe",), record), 0.8)
        self.assertEqual(
            score_author(("王竹星",), pool_record(authors=("王竹星",))),
            1.0,
        )
        self.assertEqual(
            score_author(("王竹星",), pool_record(authors=("Avery Exampleperson011",))),
            0.0,
        )

    def test_multiple_author_score_is_mean_of_per_author_bests(self) -> None:
        self.assertEqual(score_author(("Doe, J.", "Missing, A."), pool_record()), 0.5)

    def test_year_vectors(self) -> None:
        record = pool_record(years=(2022, 2023))
        self.assertEqual(score_year(2023, record), 1.0)
        self.assertEqual(score_year(2021, record), 0.5)
        self.assertEqual(score_year(2019, record), 0.0)

    def test_doi_vector(self) -> None:
        self.assertEqual(
            score_doi("https://doi.org/10.9999/synthetic.paper003", pool_record()),
            1.0,
        )
        self.assertEqual(score_doi("invalid", pool_record()), 0.0)

    def test_title_and_venue_use_normalized_similarity(self) -> None:
        record = pool_record(
            titles=("台灣合成紙船:觀測研究",),
            venue="國立台灣大學圖書資訊學系",
        )
        self.assertEqual(
            score_title("臺灣合成紙船：觀測研究", record),
            1.0,
        )
        self.assertEqual(score_venue("國立臺灣大學圖書資訊學系", record), 1.0)

    def test_ncl_joined_title_keeps_main_title_fallback(self) -> None:
        record = adapter_record(
            source="ncl",
            title="臺灣研究 資料與方法",
            raw={"titles": ["臺灣研究", "資料與方法"]},
        )
        citation = ParsedCitation.from_dict(
            {"title": "臺灣研究", "source_type": "unknown", "lang": "zh"}
        )

        linked = Linker(None, None, None).link(citation, pool=[record])

        self.assertEqual(linked.elements["title"].records[0].score, 1.0)
        self.assertEqual(linked.full_tuple.status, "witness")

    def test_thesis_venue_scoring_uses_school_and_department_aliases(self) -> None:
        record = pool_record(venue="國立臺灣大學圖書資訊學研究所")
        self.assertEqual(score_venue("臺大圖資所", record), 1.0)
        self.assertEqual(score_venue("師大圖資所", record), 0.3)


class LinkingTests(unittest.TestCase):
    def test_synthetic_no_witness_fixture(self) -> None:
        cases = [
            json.loads(line)
            for line in NO_WITNESS_FIXTURE.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(cases), 16)

        statuses: list[str] = []
        for case in cases:
            records = [
                adapter_record(
                    source="ncl",
                    record_id=item["record_id"],
                    title=item["title"],
                    authors=tuple(item["authors"]),
                    year=item["year"],
                    venue=item["venue"],
                    doi=None,
                    type="thesis",
                    raw={"titles": item.get("raw_titles", [item["title"]])},
                )
                for item in case["records"]
            ]
            linked = Linker(None, None, None).link(
                ParsedCitation.from_dict(case["citation"]), pool=records
            )
            statuses.append(linked.full_tuple.status)
            with self.subTest(cid=case["citation"]["cid"], cause=case["cause"]):
                self.assertEqual(linked.full_tuple.status, case["expected"])

        self.assertEqual(statuses.count("witness"), 11)
        self.assertEqual(statuses.count("out_of_frame"), 2)
        self.assertEqual(statuses.count("no_witness"), 3)

    def test_ncl_title_nonwitness_falls_through_to_author_query(self) -> None:
        title = (
            "《合成紙船速度及航行穩定度間之研究"
            "－以模型風向為調節變項》"
        )
        citation = ParsedCitation.from_dict(
            {
                "authors": ["王竹樂"],
                "title": title,
                "year": 2021,
                "venue": "宜蘭：淡江大學紙橋模型研究所",
                "source_type": "zh_thesis",
                "lang": "zh",
            }
        )
        wrong = adapter_record(
            source="ncl",
            record_id="ncl:wrong",
            title="合成紙船速度及航行穩定度間之研究",
            authors=("李小華",),
            year=2017,
            venue="淡江大學紙橋模型研究所",
            doi=None,
            type="thesis",
            raw={
                "titles": [
                    "合成紙船速度及航行穩定度間之研究",
                    "以模型風向為調節變項",
                ]
            },
        )
        correct = adapter_record(
            source="ncl",
            record_id="ncl:correct",
            title="合成紙船速度及航行穩定度間之研究",
            authors=("王竹樂",),
            year=2021,
            venue="淡江大學紙橋模型研究所",
            doi=None,
            type="thesis",
            raw={
                "titles": [
                    "合成紙船速度及航行穩定度間之研究",
                    "以模型風向為調節變項",
                ]
            },
        )
        ncl = mock.Mock()
        ncl.search.side_effect = [
            result("ncl", "search", {"title": title, "year": 2021}, (wrong,)),
            result("ncl", "search", {"author": "王竹樂", "year": 2021}, (correct,)),
        ]

        linked = Linker(FakeIndex([]), None, None, ncl=ncl).link(citation)

        self.assertEqual(linked.full_tuple.status, "witness")
        self.assertEqual(linked.full_tuple.record_ids, ("ncl:correct",))
        self.assertEqual(
            ncl.search.call_args_list,
            [
                mock.call(title=title, author="王竹樂", year=2021),
                mock.call(author="王竹樂", year=2021),
            ],
        )

    def test_thesis_eligibility_uses_non_taiwan_markers(self) -> None:
        self.assertFalse(is_known_non_taiwan("臺北：國立臺灣大學商學研究所"))
        self.assertTrue(is_known_non_taiwan("澳門大學教育學院"))
        self.assertTrue(is_known_non_taiwan("南京：南京模型大學紙船研究所"))
        self.assertFalse(is_known_non_taiwan("清雲科技大學資訊管理學系"))
        self.assertFalse(is_known_non_taiwan("花蓮教育大學社會發展學系"))

    def test_thesis_routes_to_ndltd_and_ncl_and_either_can_witness(self) -> None:
        self.assertEqual(
            ROUTING["zh_thesis"],
            {"required": ["ndltd", "ncl"], "declared_unbuilt": []},
        )
        session = mock.Mock()
        ncl = NclAdapter(
            SnapshotStore(FIXTURES / "snapshots", "replay"),
            session=session,
        )
        citation = ParsedCitation.from_dict(
            {
                "authors": ["王遠禾"],
                "title": "合成紙船觀測案例104研究",
                "year": 2005,
                "venue": "臺大圖資所",
                "source_type": "zh_thesis",
                "lang": "zh",
            }
        )
        linked = Linker(FakeIndex([]), None, None, ncl=ncl).link(citation)
        self.assertEqual(linked.channels, {"ndltd": "no_match", "ncl": "hit"})
        self.assertEqual(linked.full_tuple.status, "witness")
        self.assertTrue(all(step.from_snapshot for step in linked.trail if step.channel == "ncl"))
        session.request.assert_not_called()

        ndltd_only = ndltd_record("ndltd:only", "NDLTD獨有題名", "陳測試")
        ndltd_citation = ParsedCitation.from_dict(
            {
                "authors": ["陳測試"],
                "title": "NDLTD獨有題名",
                "year": 2023,
                "source_type": "zh_thesis",
                "lang": "zh",
            }
        )
        ndltd_witness = Linker(FakeIndex([ndltd_only]), None, None, ncl=ncl).link(
            ndltd_citation
        )
        self.assertEqual(ndltd_witness.channels, {"ndltd": "hit", "ncl": "error"})
        self.assertEqual(ndltd_witness.full_tuple.status, "witness")

        failing_ncl = mock.Mock()
        failing_ncl.search.return_value = result(
            "ncl", "search", {"title": citation.title}, status="error"
        )
        incomplete = Linker(FakeIndex([]), None, None, ncl=failing_ncl).link(citation)
        self.assertEqual(incomplete.channels, {"ndltd": "no_match", "ncl": "error"})
        self.assertEqual(incomplete.full_tuple.status, "incomplete")

    def test_external_pool_composite_has_element_support_but_no_witness(self) -> None:
        title = "合成紙船觀測案例112研究"
        citation = ParsedCitation.from_dict(
            {
                "cid": "L9",
                "authors": ["王晴樂"],
                "title": title,
                "year": 2023,
                "source_type": "zh_thesis",
                "lang": "zh",
            }
        )
        pool = [
            pool_record(
                record_id="ndltd:9000000109",
                source="ndltd",
                titles=(title,),
                authors=("另一作者",),
                years=(2022, 2023),
                doi=None,
            ),
            pool_record(
                record_id="ndltd:9000000104",
                source="ndltd",
                titles=("合成紙船觀測案例147研究",),
                authors=("王晴樂",),
                years=(2022, 2023),
                doi=None,
            ),
        ]
        ndltd_mock = mock.Mock()
        openalex_mock = mock.Mock()
        doiorg_mock = mock.Mock()
        linked = Linker(ndltd_mock, openalex_mock, doiorg_mock).link(citation, pool=pool)
        ndltd_mock.search.assert_not_called()
        self.assertEqual(linked.channels, {"pool": "hit"})
        self.assertEqual(len(linked.trail), 1)
        self.assertEqual(linked.elements["title"].records[0].record_id, "ndltd:9000000109")
        self.assertEqual(linked.elements["author"].records[0].record_id, "ndltd:9000000104")
        self.assertEqual(linked.full_tuple.status, "no_witness")

    def test_queries_are_issued_in_fixed_order_and_union_by_record_id(self) -> None:
        thesis = ndltd_record("ndltd:one", "中文題名", "中文作者")
        index = FakeIndex([thesis])
        openalex = mock.Mock()
        doiorg = mock.Mock()
        adapter = adapter_record()
        doiorg.resolve.return_value = result(
            "doiorg", "resolve", {"doi": adapter.doi},
            (adapter_record(source="doiorg", record_id=f"doiorg:{adapter.doi}"),),
        )
        openalex.by_doi.return_value = result("openalex", "by_doi", {"doi": adapter.doi}, (adapter,))
        openalex.search.side_effect = [
            result("openalex", "search", {"title": adapter.title, "per_page": 10}, (adapter,)),
            result("openalex", "search", {"author": "Doe", "year": 2013, "per_page": 10}, (adapter,)),
        ]
        citation = ParsedCitation.from_dict(
            {
                "authors": ["Doe, J."],
                "title": adapter.title,
                "year": 2013,
                "doi": adapter.doi,
                "source_type": "en_doi",
                "lang": "en",
            }
        )
        linked = Linker(index, openalex, doiorg).link(citation)
        self.assertEqual(
            [(step.channel, step.op) for step in linked.trail],
            [
                ("doiorg", "resolve"),
                ("openalex", "by_doi"),
                ("openalex", "search"),
                ("openalex", "search"),
            ],
        )
        self.assertEqual(linked.pool_size, 2)
        self.assertEqual(linked.channels, {"doiorg": "hit", "openalex": "hit"})

    def test_openalex_author_without_year_is_recorded_as_skipped(self) -> None:
        openalex = mock.Mock()
        openalex.search.return_value = result(
            "openalex", "search", {"title": "A title", "per_page": 10}
        )
        citation = ParsedCitation.from_dict(
            {
                "authors": ["Doe, J."],
                "title": "A title",
                "source_type": "en_other",
                "lang": "en",
            }
        )
        linked = Linker(None, openalex, None).link(citation)
        self.assertEqual(linked.trail[-1].status, "skipped:unselective")
        self.assertEqual(openalex.search.call_count, 1)

    def test_threshold_boundaries_and_title_only_core(self) -> None:
        citation = ParsedCitation.from_dict(
            {"title": "abcdefghijklmnopqrXYZ", "source_type": "unknown", "lang": "en"}
        )
        record = pool_record(titles=("abcdefghijklmnopqrstu",), authors=(), years=())
        self.assertEqual(score_title(citation.title or "", record), 0.85)
        linked = Linker(None, None, None).link(citation, pool=[record])
        self.assertEqual(linked.elements["title"].status, "supported")
        self.assertEqual(linked.full_tuple.status, "witness")
        for element in ("author", "year", "venue", "doi"):
            self.assertEqual(linked.elements[element].status, "not_searched")

    def test_exact_half_author_and_year_scores_support_and_witness(self) -> None:
        citation = ParsedCitation.from_dict(
            {
                "authors": ["Doe, J.", "Missing, A."],
                "year": 2022,
                "source_type": "en_other",
                "lang": "en",
            }
        )
        record = pool_record(years=(2023,))
        linked = Linker(None, None, None).link(citation, pool=[record])
        self.assertEqual(linked.elements["author"].records[0].score, 0.5)
        self.assertEqual(linked.elements["year"].records[0].score, 0.5)
        self.assertEqual(linked.full_tuple.status, "witness")
        self.assertEqual(linked.full_tuple.min_element_score, 0.5)

    def test_declared_nbinet_does_not_block_thesis_but_periopath_blocks_journal(self) -> None:
        citation = ParsedCitation.from_dict(
            {"title": "真題名", "source_type": "zh_thesis", "lang": "zh"}
        )
        pool = [pool_record(titles=("真題名",))]
        thesis = Linker(None, None, None).link(citation, pool=pool)
        self.assertEqual(thesis.full_tuple.status, "witness")

        openalex = mock.Mock()
        openalex.search.return_value = result(
            "openalex",
            "search",
            {"title": "真題名", "per_page": 10},
            (adapter_record(title="真題名"),),
        )
        journal_citation = ParsedCitation.from_dict(
            {"title": "真題名", "source_type": "zh_journal", "lang": "zh"}
        )
        journal = Linker(None, openalex, None).link(journal_citation)
        self.assertEqual(journal.elements["title"].status, "supported")
        self.assertEqual(journal.full_tuple.status, "incomplete")
        # Missing PerioPath prevents unsupported elements/no-witness cases from
        # being called unattested and keeps the full-tuple verdict incomplete.
        fake = ParsedCitation.from_dict(
            {"title": "假題名", "source_type": "zh_journal", "lang": "zh"}
        )
        openalex.search.return_value = result(
            "openalex", "search", {"title": "假題名", "per_page": 10}
        )
        incomplete = Linker(None, openalex, None).link(fake)
        self.assertEqual(incomplete.elements["title"].status, "channel_error")
        self.assertEqual(incomplete.full_tuple.status, "incomplete")

    def test_missing_required_channel_propagates_channel_error(self) -> None:
        citation = ParsedCitation.from_dict(
            {
                "authors": ["王竹星"],
                "title": "合成紙船觀測案例056研究",
                "year": 2023,
                "venue": "國立臺灣大學圖書資訊學系",
                "source_type": "zh_thesis",
                "lang": "zh",
            }
        )
        linked = Linker(None, None, None).link(citation)
        self.assertEqual(linked.channels["ndltd"], "not_configured")
        for element in ("title", "author", "year", "venue"):
            self.assertEqual(linked.elements[element].status, "channel_error")
        self.assertEqual(linked.full_tuple.status, "incomplete")

    def test_doi_title_conflict_never_creates_cross_record_witness(self) -> None:
        citation = ParsedCitation.from_dict(
            {
                "title": "Synthetic paper on imaginary archive gardens",
                "doi": "10.9999/synthetic.paper002",
                "source_type": "en_doi",
                "lang": "en",
            }
        )
        records = [
            pool_record(doi=None),
            pool_record(
                record_id="doiorg:10.9999/synthetic.paper002",
                source="doiorg",
                titles=("A different work",),
                authors=("Alex Example",),
                years=(2005,),
                doi="10.9999/synthetic.paper002",
            ),
        ]
        linked = Linker(None, None, None).link(citation, pool=records)
        self.assertTrue(linked.full_tuple.doi_title_conflict)
        self.assertEqual(linked.full_tuple.status, "no_witness")

    def test_support_serialization_is_deterministic_without_meta(self) -> None:
        citation = ParsedCitation.from_dict(
            {"cid": "det", "title": "same title", "source_type": "unknown"}
        )
        records = [
            pool_record(record_id="z", titles=("same title",)),
            pool_record(record_id="a", titles=("same title",)),
        ]
        first = Linker(None, None, None).link(citation, pool=records).to_dict()
        second = Linker(None, None, None).link(citation, pool=list(reversed(records))).to_dict()
        first.pop("meta")
        second.pop("meta")
        self.assertEqual(first, second)
        self.assertEqual(
            [item["record_id"] for item in first["elements"]["title"]["records"]],
            ["a", "z"],
        )

    def test_link_file_writes_jsonl_and_run_manifest_inside_data_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "citations.jsonl"
            input_path.write_text(
                json.dumps({"cid": "one", "title": "same title", "source_type": "unknown"})
                + "\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"CITELINK_DATA": str(root)}):
                destination = root / "runs" / "test-run"
                counts = Linker(None, None, None).link_file(input_path, destination)
                with self.assertRaises(ValueError):
                    Linker(None, None, None).link_file(input_path, root / "elsewhere")
                self.assertEqual(counts["input"], 1)
                self.assertEqual(counts["linked"], 1)
                support = [
                    json.loads(line)
                    for line in (destination / "support.jsonl").read_text().splitlines()
                ]
                manifest = json.loads((destination / "run.json").read_text())
                self.assertEqual(support[0]["cid"], "one")
                self.assertEqual(manifest["run_id"], "test-run")

    def test_link_file_parses_eligible_refs_and_writes_document_summary(self) -> None:
        session = mock.Mock()
        ncl = NclAdapter(
            SnapshotStore(FIXTURES / "snapshots", "replay"),
            session=session,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "runs" / "v1-file"
            with mock.patch.dict(os.environ, {"CITELINK_DATA": str(root)}):
                counts = Linker(FakeIndex([]), None, None, ncl=ncl).link_file(
                    FIXTURES / "linker_v1_refs.jsonl",
                    destination,
                    parse=True,
                )

            self.assertEqual(counts["input"], 3)
            self.assertEqual(counts["eligible"], 2)
            self.assertEqual(counts["parsed"], 1)
            self.assertEqual(counts["linked"], 1)
            self.assertEqual(counts["witness"], 1)
            support = [
                json.loads(line)
                for line in (destination / "support.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([item["cid"] for item in support], ["fixture-doc#001"])
            summary = json.loads(
                (destination / "fixture-doc.summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["eligible"], 2)
            self.assertEqual(summary["parsed"], 1)
            self.assertEqual(summary["witness"], 1)
            self.assertEqual(summary["by_band"]["pre_2013"]["eligible"], 2)
            session.request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
