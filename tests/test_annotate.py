"""Offline tests for citelink.annotate (queue builder and keyboard-first server)."""

from __future__ import annotations

import contextlib
import csv
import http.client
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from citelink import annotate
from citelink.ndltd import CSV_HEADER, build_index

# Invented support maps cover five candidate-selection paths without external data.
SUPPORT_LINES = [
    '{"channels":{"ncl":"no_match","ndltd":"hit"},"cid":"annotation-toy-1#8101","config":{},"elements":{"author":{"records":[],"status":"unattested","value":"王明青"},"doi":{"records":[],"status":"not_searched","value":null},"title":{"records":[],"status":"unattested","value":"合成紙船與模型花園之關係研究"},"venue":{"records":[],"status":"unattested","value":"南京模型大學紙船松竹學系"},"year":{"records":[{"record_id":"ndltd:zz0001","record_title":"Invented candidate 1","score":0.93,"source":"ndltd"},{"record_id":"ndltd:zz0003","record_title":"Invented candidate 1","score":0.61,"source":"ndltd"}],"status":"supported","value":2024}},"full_tuple":{"doi_title_conflict":false,"min_element_score":null,"record_ids":[],"status":"no_witness"},"meta":{},"pool_size":4,"source_type":"zh_thesis","trail":[]}',
    '{"channels":{"ncl":"hit","ndltd":"hit"},"cid":"annotation-toy-2#8102","config":{},"elements":{"author":{"records":[{"record_id":"ndltd:zz0002","record_title":"Invented candidate 2","score":0.93,"source":"ndltd"}],"status":"supported","value":"王青樂"},"doi":{"records":[],"status":"not_searched","value":null},"title":{"records":[],"status":"unattested","value":"合成紙船觀測案例130研究"},"venue":{"records":[{"record_id":"ndltd:zz0002","record_title":"Invented candidate 2","score":0.93,"source":"ndltd"}],"status":"supported","value":"模型師範大學紙船遠遠研究所"},"year":{"records":[{"record_id":"ndltd:zz0002","record_title":"Invented candidate 2","score":0.93,"source":"ndltd"}],"status":"supported","value":1980}},"full_tuple":{"doi_title_conflict":false,"min_element_score":null,"record_ids":[],"status":"no_witness"},"meta":{},"pool_size":3,"source_type":"zh_thesis","trail":[]}',
    '{"channels":{"ncl":"hit","ndltd":"no_match"},"cid":"annotation-toy-3#8103","config":{},"elements":{"author":{"records":[{"record_id":"ncl:9000000201","record_title":"Invented candidate 3","score":0.93,"source":"ncl"}],"status":"supported","value":"王小明"},"doi":{"records":[],"status":"not_searched","value":null},"title":{"records":[{"record_id":"ncl:9000000201","record_title":"Invented candidate 3","score":0.93,"source":"ncl"}],"status":"supported","value":"合成紙船在模型池中的觀察與分析"},"venue":{"records":[{"record_id":"ncl:9000000201","record_title":"Invented candidate 3","score":0.93,"source":"ncl"}],"status":"supported","value":"東海大學紙船禾林研究所"},"year":{"records":[{"record_id":"ncl:9000000201","record_title":"Invented candidate 3","score":0.93,"source":"ncl"}],"status":"supported","value":2016}},"full_tuple":{"doi_title_conflict":false,"min_element_score":0.93,"record_ids":["ncl:9000000201"],"status":"witness"},"meta":{},"pool_size":2,"source_type":"zh_thesis","trail":[]}',
    '{"channels":{"ncl":"no_match","ndltd":"no_match"},"cid":"annotation-toy-4#8104","config":{},"elements":{"author":{"records":[],"status":"unattested","value":"王晴平"},"doi":{"records":[],"status":"not_searched","value":null},"title":{"records":[],"status":"unattested","value":"合成紙船觀測案例074研究"},"venue":{"records":[],"status":"unattested","value":"南京模型大學紙船竹晴學系"},"year":{"records":[],"status":"unattested","value":2020}},"full_tuple":{"doi_title_conflict":false,"min_element_score":null,"record_ids":[],"status":"no_witness"},"meta":{},"pool_size":0,"source_type":"zh_thesis","trail":[]}',
    '{"channels":{"ncl":"hit","ndltd":"hit"},"cid":"annotation-toy-5#8105","config":{},"elements":{"author":{"records":[{"record_id":"ncl:9000000089","record_title":"Invented candidate 5","score":0.93,"source":"ncl"},{"record_id":"ndltd:zz0004","record_title":"Invented candidate 5","score":0.93,"source":"ndltd"}],"status":"supported","value":"李小華"},"doi":{"records":[],"status":"not_searched","value":null},"title":{"records":[{"record_id":"ncl:9000000089","record_title":"Invented candidate 5","score":0.93,"source":"ncl"}],"status":"supported","value":"合成紙船觀測案例020研究"},"venue":{"records":[],"status":"unattested","value":"淡江大學紙船青安學系在職進修專班"},"year":{"records":[],"status":"unattested","value":2019}},"full_tuple":{"doi_title_conflict":false,"min_element_score":null,"record_ids":[],"status":"no_witness"},"meta":{},"pool_size":5,"source_type":"zh_thesis","trail":[]}',
]

REFS_LINES = [
    '{"doc_id":"annotation-toy-1","idx":8101,"raw":"王明青（2024）。 合成紙船觀測案例120研究。南京模型大學紙船松雲學系碩士論文。","class":"zh_thesis","script":"cjk","lang_block":null,"doi":null,"year_hint":2024}',
    '{"doc_id":"annotation-toy-2","idx":8102,"raw":"王青樂，1980，《合成紙船觀測案例130研究》。宜蘭市：模型師範大學紙船遠遠研究所碩士論文。","class":"zh_thesis","script":"cjk","lang_block":"zh","doi":null,"year_hint":null}',
    '{"doc_id":"annotation-toy-3","idx":8103,"raw":"王小明（2016） 。合成紙船在模型池中的觀察與分析。東海大學紙船禾林研究所碩士論文。","class":"zh_thesis","script":"cjk","lang_block":null,"doi":null,"year_hint":2016}',
    '{"doc_id":"annotation-toy-4","idx":8104,"raw":"王晴平（2020）。合成紙船觀測案例074研究。未出版之碩士論文，南京模型大學紙船竹晴學系，南京市。","class":"zh_thesis","script":"cjk","lang_block":null,"doi":null,"year_hint":2020}',
    '{"doc_id":"annotation-toy-5","idx":8105,"raw":"李小華（2019）。合成紙船觀測案例020研究（未出版之碩士論文）。東海大學紙船青明學系在職進修專班，宜蘭市。","class":"zh_thesis","script":"cjk","lang_block":null,"doi":null,"year_hint":2019}',
]

# Synthetic NDLTD rows for the two
# candidate identifiers used above.
NDLTD_ROWS = [
    [
        "合成模型觀察資料的建立方法",
        "Synthetic model observations",
        "國立中山大學",
        "會計學系碩士班",
        "102",
        "碩士",
        "王小明",
        "李小華",
        "https://example.test/11296/zz0001",
    ],
    [
        "合成模型歷年觀測--以紙船航線為基礎的觀察",
        "Synthetic paper boat observations",
        "逢甲大學",
        "臺灣史研究所",
        "102",
        "碩士",
        "王青樂",
        "王小華",
        "https://example.test/11296/zz0002",
    ],
]


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _seed_ncl_snapshot(
    snapshot_root: Path,
    *,
    record_id: str,
    title: str,
    authors: list[str],
    year: int,
    venue: str,
) -> None:
    """Write one cached NCL search-result snapshot directly (no live/mock search)."""

    ncl_dir = snapshot_root / "ncl"
    ncl_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "hit",
        "records": [
            {
                "source": "ncl",
                "record_id": record_id,
                "title": title,
                "authors": authors,
                "year": year,
                "venue": venue,
                "doi": None,
                "type": "thesis",
                "url": "https://ncltw.primo.exlibrisgroup.com/discovery/fulldisplay"
                f"?docid=alma{record_id.split(':', 1)[1]}&context=L&vid=886NCL_INST:LIB",
                "metadata_available": True,
                "raw": {},
            }
        ],
    }
    key = record_id.split(":", 1)[1]
    (ncl_dir / f"{key}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


_ENV_PATCH: mock._patch | None = None
_TMP: tempfile.TemporaryDirectory | None = None


def setUpModule() -> None:
    global _ENV_PATCH, _TMP
    _TMP = tempfile.TemporaryDirectory()
    root = Path(_TMP.name)

    csv_dir = root / "ndltd-csv"
    csv_dir.mkdir()
    with (csv_dir / "102ndltd.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_HEADER)
        writer.writerows(NDLTD_ROWS)
    build_index(csv_dir, root / "ndltd-index" / "ndltd.sqlite")

    snapshot_root = root / "snapshots"
    _seed_ncl_snapshot(
        snapshot_root,
        record_id="ncl:9000000201",
        title="合成紙船在模型池中的觀察與分析",
        authors=["王小明"],
        year=2016,
        venue='東海大學紙船禾林研究所',
    )
    _seed_ncl_snapshot(
        snapshot_root,
        record_id="ncl:9000000089",
        title="合成紙船觀測案例020研究",
        authors=["李小華"],
        year=2019,
        venue='淡江大學紙船青安學系',
    )

    _ENV_PATCH = mock.patch.dict(os.environ, {"CITELINK_DATA": str(root)}, clear=False)
    _ENV_PATCH.start()


def tearDownModule() -> None:
    if _ENV_PATCH is not None:
        _ENV_PATCH.stop()
    if _TMP is not None:
        _TMP.cleanup()


def _build_fixture_queue(tmp_dir: Path) -> list[dict]:
    support_path = tmp_dir / "support.jsonl"
    refs_path = tmp_dir / "refs.jsonl"
    _write_lines(support_path, SUPPORT_LINES)
    _write_lines(refs_path, REFS_LINES)
    return annotate.build_queue(support_path, refs_path)


_FORBIDDEN_WORDS = ("same", "found", "match", "witness", "score", "verdict")


def _assert_clean(testcase: unittest.TestCase, value: object) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            for word in _FORBIDDEN_WORDS:
                testcase.assertNotIn(word, str(key))
            _assert_clean(testcase, item)
    elif isinstance(value, list):
        for item in value:
            _assert_clean(testcase, item)
    elif isinstance(value, str):
        for word in _FORBIDDEN_WORDS:
            testcase.assertNotIn(word, value)


class BuildQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.rows = _build_fixture_queue(Path(self.tmp.name))
        self.by_case = {row["case_id"]: row for row in self.rows}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_five_rows_in_support_order(self) -> None:
        self.assertEqual(
            [row["case_id"] for row in self.rows],
            ["annotation-toy-1#8101", "annotation-toy-2#8102", "annotation-toy-3#8103", "annotation-toy-4#8104", "annotation-toy-5#8105"],
        )

    def test_ndltd_candidate_resolved_from_year_element_fallback(self) -> None:
        candidate = self.by_case["annotation-toy-1#8101"]["candidate"]
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["record_id"], "ndltd:zz0001")
        self.assertEqual(candidate["source"], "ndltd")
        self.assertEqual(candidate["authors"], ["王小明"])

    def test_ndltd_candidate_from_author_element_fallback(self) -> None:
        candidate = self.by_case["annotation-toy-2#8102"]["candidate"]
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["record_id"], "ndltd:zz0002")

    def test_ncl_candidate_from_full_tuple_witness(self) -> None:
        candidate = self.by_case["annotation-toy-3#8103"]["candidate"]
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["record_id"], "ncl:9000000201")
        self.assertEqual(candidate["source"], "ncl")

    def test_ncl_candidate_wins_multi_element_tie_break(self) -> None:
        # ncl:9000000089 supports both the author and title elements
        # (count 2); every other id supports only one, so it must win even
        # though it is not lexicographically first among the tied ids.
        candidate = self.by_case["annotation-toy-5#8105"]["candidate"]
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["record_id"], "ncl:9000000089")

    def test_null_candidate_when_no_element_has_records(self) -> None:
        self.assertIsNone(self.by_case["annotation-toy-4#8104"]["candidate"])

    def test_parsed_fields_present_and_authors_is_a_list(self) -> None:
        row = self.by_case["annotation-toy-3#8103"]
        self.assertEqual(
            row["title"],
            "合成紙船在模型池中的觀察與分析",
        )
        self.assertEqual(row["authors"], ["王小明"])
        self.assertEqual(row["year"], 2016)
        self.assertIsInstance(row["authors"], list)

    def test_queue_json_has_no_verdict_score_or_status_leak(self) -> None:
        for row in self.rows:
            _assert_clean(self, row)
            _assert_clean(self, json.loads(json.dumps(row, ensure_ascii=False)))

    def test_write_and_load_queue_roundtrip(self) -> None:
        out_path = Path(self.tmp.name) / "queue.jsonl"
        annotate.write_queue(self.rows, out_path)
        loaded = annotate.load_queue(out_path)
        self.assertEqual(loaded, self.rows)

    def test_unresolved_chosen_candidate_raises_instead_of_null(self) -> None:
        # A chosen id (present in full_tuple / an element's records) that is
        # absent from every registry must fail the build loudly, never
        # silently become candidate: null.
        tmp = Path(self.tmp.name)
        support_path = tmp / "bad_support.jsonl"
        refs_path = tmp / "bad_refs.jsonl"
        bad_row = {
            "cid": "9999#001",
            "elements": {
                "title": {"records": [], "status": "unattested", "value": "X"},
                "author": {"records": [], "status": "unattested", "value": "Y"},
                "year": {"records": [], "status": "unattested", "value": 2020},
                "venue": {
                    "records": [
                        {
                            "record_id": "ncl:does-not-exist",
                            "record_title": "x",
                            "score": 1.0,
                            "source": "ncl",
                        }
                    ],
                    "status": "supported",
                    "value": "Z",
                },
                "doi": {"records": [], "status": "not_searched", "value": None},
            },
            "full_tuple": {"record_ids": [], "status": "no_witness"},
        }
        _write_lines(support_path, [json.dumps(bad_row, ensure_ascii=False)])
        _write_lines(
            refs_path, [json.dumps({"doc_id": "9999", "idx": 1, "raw": "test raw"})]
        )
        with self.assertRaises(annotate.CandidateResolutionError):
            annotate.build_queue(support_path, refs_path)


class FinalLabelsTests(unittest.TestCase):
    def test_last_row_per_case_wins(self) -> None:
        rows = [
            {"op_id": "1", "case_id": "X", "label": "genuine"},
            {"op_id": "2", "case_id": "X", "label": "unresolvable"},
        ]
        self.assertEqual(annotate.final_labels(rows)["X"]["label"], "unresolvable")

    def test_null_label_clears_the_case(self) -> None:
        rows = [
            {"op_id": "1", "case_id": "X", "label": "genuine"},
            {"op_id": "2", "case_id": "X", "label": None},
        ]
        self.assertNotIn("X", annotate.final_labels(rows))

    def test_relabel_after_clear_wins(self) -> None:
        rows = [
            {"op_id": "1", "case_id": "X", "label": "genuine"},
            {"op_id": "2", "case_id": "X", "label": None},
            {"op_id": "3", "case_id": "X", "label": "unresolvable"},
        ]
        self.assertEqual(annotate.final_labels(rows)["X"]["label"], "unresolvable")

    def test_duplicate_op_id_raises(self) -> None:
        rows = [
            {"op_id": "1", "case_id": "X", "label": "genuine"},
            {"op_id": "1", "case_id": "Y", "label": "unresolvable"},
        ]
        with self.assertRaises(ValueError):
            annotate.final_labels(rows)

    def test_unknown_case_id_raises_against_a_known_set(self) -> None:
        rows = [{"op_id": "1", "case_id": "ghost", "label": "genuine"}]
        with self.assertRaises(ValueError):
            annotate.final_labels(rows, known_case_ids={"X", "Y"})

    def test_bad_label_raises(self) -> None:
        rows = [{"op_id": "1", "case_id": "X", "label": "maybe"}]
        with self.assertRaises(ValueError):
            annotate.final_labels(rows)

    def test_independent_cases(self) -> None:
        rows = [
            {"op_id": "1", "case_id": "X", "label": "genuine"},
            {"op_id": "2", "case_id": "Y", "label": "unresolvable"},
            {"op_id": "3", "case_id": "X", "label": None},
        ]
        result = annotate.final_labels(rows)
        self.assertNotIn("X", result)
        self.assertEqual(result["Y"]["label"], "unresolvable")


class TornLogTests(unittest.TestCase):
    def test_clean_file_loads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            annotate.append_label(path, {"op_id": "1", "case_id": "X", "label": "genuine"})
            rows = annotate.load_and_validate_labels(path)
            self.assertEqual(len(rows), 1)

    def test_missing_file_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(annotate.load_and_validate_labels(Path(tmp) / "nope.jsonl"), [])

    def test_missing_trailing_newline_is_torn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            path.write_bytes(b'{"op_id": "1", "case_id": "X", "label": "genuine"}')
            with self.assertRaises(annotate.TornLogError):
                annotate.load_and_validate_labels(path)

    def test_utf8_tear_at_a_multibyte_boundary_is_torn_not_a_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            broken_char = "程".encode("utf-8")[:2]  # first two of three bytes
            torn_fragment = (
                b'{"op_id": "2", "case_id": "X", "label": "unresolvable", "notes": "' + broken_char
            )
            path.write_bytes(torn_fragment)  # no trailing newline at all
            with self.assertRaises(annotate.TornLogError):
                annotate.load_and_validate_labels(path)

    def test_utf8_tear_within_a_newline_terminated_last_line_is_torn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            good = json.dumps({"op_id": "1", "case_id": "X", "label": "genuine"}).encode("utf-8") + b"\n"
            broken_char = "程".encode("utf-8")[:2]
            broken_line = (
                b'{"op_id": "2", "case_id": "X", "label": "unresolvable", "notes": "'
                + broken_char
                + b'"}\n'
            )
            path.write_bytes(good + broken_line)
            with self.assertRaises(annotate.TornLogError):
                annotate.load_and_validate_labels(path)

    def test_bad_json_on_a_non_last_line_is_a_hard_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            path.write_bytes(b'{not json}\n{"op_id":"1","case_id":"X","label":"genuine"}\n')
            with self.assertRaises(ValueError):
                annotate.load_and_validate_labels(path)

    def test_repair_archives_torn_tail_and_keeps_good_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            annotate.append_label(path, {"op_id": "1", "case_id": "X", "label": "genuine"})
            with path.open("ab") as stream:
                stream.write(b'{"op_id": "2", "case_id":')
            archived = annotate.repair_labels_file(path)
            self.assertIsNotNone(archived)
            self.assertTrue(Path(archived).is_file())
            self.assertIn(b'"op_id": "2"', Path(archived).read_bytes())
            rows = annotate.load_and_validate_labels(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["op_id"], "1")

    def test_repair_is_a_noop_on_a_clean_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            annotate.append_label(path, {"op_id": "1", "case_id": "X", "label": "genuine"})
            self.assertIsNone(annotate.repair_labels_file(path))

    def test_repair_never_touches_non_tail_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            path.write_bytes(b'{not json}\n{"op_id":"1","case_id":"X","label":"genuine"}\n')
            with self.assertRaises(ValueError):
                annotate.repair_labels_file(path)


class LabelRowTests(unittest.TestCase):
    def test_build_decision_row_has_all_manual_fields(self) -> None:
        row = annotate.build_decision_row(
            {
                "op_id": "op-1",
                "doc_id": "annotation-toy-3",
                "citation_idx": 8103,
                "label": "genuine",
                "linker_had_candidate": True,
                "search_channels": ["linker", "ndltd_web"],
                "search_queries": [{"channel": "ndltd_web", "query": "title text"}],
                "record_id": "ncl:9000000201",
                "minutes": 0.2,
                "notes": "",
                "case_id": "annotation-toy-3#8103",
            }
        )
        for field in annotate.LOG_FIELDS:
            self.assertIn(field, row)
        self.assertEqual(row["search_channels"], "linker,ndltd_web")

    def test_build_decision_row_allows_a_null_label(self) -> None:
        row = annotate.build_decision_row(
            {
                "op_id": "op-2",
                "doc_id": "annotation-toy-3",
                "citation_idx": 8103,
                "label": None,
                "linker_had_candidate": True,
                "case_id": "annotation-toy-3#8103",
            }
        )
        self.assertIsNone(row["label"])

    def test_is_valid_label_accepts_fixed_frame_and_parametrized_labels(self) -> None:
        for label in (
            "genuine",
            "genuine:venue_variant",
            "unresolvable",
            "unresolvable_timeout",
            "foreign_institution",
            "not_a_thesis",
            "genuine_with_error(title)",
            "genuine_with_error(author)",
            "genuine_with_error(year)",
            "genuine_with_error(venue)",
        ):
            self.assertTrue(annotate.is_valid_label(label), label)

    def test_is_valid_label_rejects_garbage(self) -> None:
        for label in ("maybe", "genuine_with_error(school)", "genuine_with_error()", "", None, 5):
            self.assertFalse(annotate.is_valid_label(label), label)

    def test_year_delta_text_never_says_same(self) -> None:
        self.assertEqual(annotate.year_delta_text(2005, 2005), "+0y")
        self.assertEqual(annotate.year_delta_text(2013, 2012), "+1y")
        self.assertEqual(annotate.year_delta_text(2012, 2013), "-1y")
        self.assertNotIn("same", annotate.year_delta_text(2005, 2005))


class AnnotateServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.rows = _build_fixture_queue(Path(self.tmp.name))
        self.queue_path = Path(self.tmp.name) / "queue.jsonl"
        annotate.write_queue(self.rows, self.queue_path)
        self.labels_path = Path(self.tmp.name) / "labels.jsonl"
        self.server = annotate.build_server(
            self.rows, self.queue_path, self.labels_path, host="127.0.0.1", port=0
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.server_close()
        self.tmp.cleanup()

    def _get(self, path: str) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def _get_json(self, path: str):
        status, body = self._get(path)
        return status, json.loads(body.decode("utf-8"))

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            body = json.dumps(payload).encode("utf-8")
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
        finally:
            conn.close()

    def test_index_page_serves_and_hides_all_verdict_and_match_language(self) -> None:
        status, body = self._get("/")
        self.assertEqual(status, 200)
        text = body.decode("utf-8")
        for word in _FORBIDDEN_WORDS:
            self.assertNotIn(word, text)
        self.assertIn("annotation-toy-3", text)

    def test_comparison_table_has_column_headings(self) -> None:
        _, body = self._get("/")
        text = body.decode("utf-8")
        self.assertIn("<th>Citation</th>", text)
        self.assertIn("<th>Candidate record</th>", text)

    def test_headings_are_neutral(self) -> None:
        _, body = self._get("/")
        text = body.decode("utf-8")
        self.assertIn("Candidate record shown", text)
        self.assertIn("No candidate record", text)

    def test_final_json_starts_empty(self) -> None:
        status, data = self._get_json("/final.json")
        self.assertEqual(status, 200)
        self.assertEqual(data, [])

    def test_valid_label_post_appends_one_line_and_final_json_reflects_it(self) -> None:
        row = next(r for r in self.rows if r["candidate"] is not None)
        payload = {
            "op_id": "op-valid-1",
            "case_id": row["case_id"],
            "label": "genuine",
            "search_channels": ["linker"],
            "search_queries": [],
            "record_id": row["candidate"]["record_id"],
            "minutes": 0.05,
            "notes": "",
        }
        status, data = self._post("/label", payload)
        self.assertEqual(status, 200)
        self.assertEqual(data["case_id"], row["case_id"])
        self.assertEqual(data["current"]["label"], "genuine")
        lines = self.labels_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        logged = json.loads(lines[0])
        for field in annotate.LOG_FIELDS:
            self.assertIn(field, logged)
        self.assertEqual(logged["op_id"], "op-valid-1")

        status_json, final = self._get_json("/final.json")
        self.assertEqual(status_json, 200)
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]["case_id"], row["case_id"])
        self.assertEqual(final[0]["label"], "genuine")

    def test_idempotent_retry_same_op_id_does_not_double_append(self) -> None:
        row = next(r for r in self.rows if r["candidate"] is not None)
        payload = {
            "op_id": "fixed-op-id",
            "case_id": row["case_id"],
            "label": "genuine",
            "search_channels": ["linker"],
            "search_queries": [],
            "record_id": row["candidate"]["record_id"],
            "minutes": 0.1,
            "notes": "",
        }
        status1, data1 = self._post("/label", payload)
        status2, data2 = self._post("/label", payload)
        self.assertEqual(status1, 200)
        self.assertEqual(status2, 200)
        self.assertEqual(data1, data2)
        lines = self.labels_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)

    def test_null_label_clears_the_case(self) -> None:
        row = next(r for r in self.rows if r["candidate"] is not None)
        self._post(
            "/label",
            {
                "op_id": "clear-1",
                "case_id": row["case_id"],
                "label": "genuine",
                "search_channels": ["linker"],
                "search_queries": [],
                "record_id": row["candidate"]["record_id"],
                "minutes": 0.1,
                "notes": "",
            },
        )
        status, data = self._post(
            "/label",
            {
                "op_id": "clear-2",
                "case_id": row["case_id"],
                "label": None,
                "search_channels": [],
                "search_queries": [],
                "record_id": "none",
                "minutes": 0.1,
                "notes": "",
            },
        )
        self.assertEqual(status, 200)
        self.assertIsNone(data["current"])
        _, final = self._get_json("/final.json")
        self.assertFalse(any(item["case_id"] == row["case_id"] for item in final))

    def test_server_fills_doc_id_and_linker_had_candidate_from_queue_never_client(self) -> None:
        no_candidate_row = next(r for r in self.rows if r["candidate"] is None)
        payload = {
            "op_id": "spoof-1",
            "case_id": no_candidate_row["case_id"],
            "doc_id": "SPOOFED",
            "citation_idx": 999999,
            "linker_had_candidate": True,  # lie: this case has no candidate
            "label": "unresolvable",
            "search_channels": ["ndltd_web", "ncl_primo"],
            "search_queries": [],
            "record_id": "none",
            "minutes": 0.1,
            "notes": "",
        }
        status, _ = self._post("/label", payload)
        self.assertEqual(status, 200)
        logged = json.loads(self.labels_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(logged["doc_id"], no_candidate_row["doc_id"])
        self.assertEqual(logged["citation_idx"], no_candidate_row["idx"])
        self.assertFalse(logged["linker_had_candidate"])

    def test_invalid_label_returns_400_and_does_not_write(self) -> None:
        row = self.rows[0]
        payload = {
            "op_id": "bad-1",
            "case_id": row["case_id"],
            "label": "maybe",
            "search_channels": [],
            "search_queries": [],
            "record_id": "none",
            "minutes": 0,
            "notes": "",
        }
        status, _ = self._post("/label", payload)
        self.assertEqual(status, 400)
        self.assertFalse(self.labels_path.exists())

    def test_unknown_case_returns_400(self) -> None:
        status, _ = self._post(
            "/label",
            {
                "op_id": "op-x",
                "case_id": "not-a-real-case",
                "label": "genuine",
                "search_channels": [],
                "search_queries": [],
                "record_id": "none",
                "minutes": 0,
                "notes": "",
            },
        )
        self.assertEqual(status, 400)

    def test_frame_reason_labels_are_accepted(self) -> None:
        row = self.rows[0]
        for index, label in enumerate(("foreign_institution", "not_a_thesis")):
            with self.subTest(label=label):
                status, _ = self._post(
                    "/label",
                    {
                        "op_id": f"frame-{index}",
                        "case_id": row["case_id"],
                        "label": label,
                        "search_channels": [],
                        "search_queries": [],
                        "record_id": "none",
                        "minutes": 1.0,
                        "notes": "",
                    },
                )
                self.assertEqual(status, 200)

    def test_unresolvable_timeout_rejected_under_five_minutes(self) -> None:
        row = self.rows[0]
        status, data = self._post(
            "/label",
            {
                "op_id": "timeout-under",
                "case_id": row["case_id"],
                "label": "unresolvable_timeout",
                "search_channels": ["ndltd_web", "ncl_primo"],
                "search_queries": [],
                "record_id": "none",
                "minutes": 4.9,
                "notes": "",
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "unresolvable_timeout_requires_five_minutes")

    def test_unresolvable_timeout_accepted_at_five_minutes(self) -> None:
        row = self.rows[0]
        status, _ = self._post(
            "/label",
            {
                "op_id": "timeout-ok",
                "case_id": row["case_id"],
                "label": "unresolvable_timeout",
                "search_channels": ["ndltd_web", "ncl_primo"],
                "search_queries": [],
                "record_id": "none",
                "minutes": 5.0,
                "notes": "",
            },
        )
        self.assertEqual(status, 200)

    def test_unresolvable_requires_both_manual_search_channels(self) -> None:
        row = self.rows[0]
        status, data = self._post(
            "/label",
            {
                "op_id": "u-one-channel",
                "case_id": row["case_id"],
                "label": "unresolvable",
                "search_channels": ["ndltd_web"],
                "search_queries": [],
                "record_id": "none",
                "minutes": 1,
                "notes": "",
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "unresolvable_requires_both_manual_search_channels")
        status2, _ = self._post(
            "/label",
            {
                "op_id": "u-both-channels",
                "case_id": row["case_id"],
                "label": "unresolvable",
                "search_channels": ["ndltd_web", "ncl_primo"],
                "search_queries": [],
                "record_id": "none",
                "minutes": 1,
                "notes": "",
            },
        )
        self.assertEqual(status2, 200)

    def test_genuine_without_candidate_requires_typed_record_id(self) -> None:
        row = next(r for r in self.rows if r["candidate"] is None)
        status, data = self._post(
            "/label",
            {
                "op_id": "g-no-id",
                "case_id": row["case_id"],
                "label": "genuine",
                "search_channels": ["ndltd_web", "ncl_primo"],
                "search_queries": [],
                "record_id": "none",
                "minutes": 1,
                "notes": "",
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "genuine_without_a_candidate_requires_a_typed_record_id")
        status2, _ = self._post(
            "/label",
            {
                "op_id": "g-with-id",
                "case_id": row["case_id"],
                "label": "genuine",
                "search_channels": ["ndltd_web", "ncl_primo"],
                "search_queries": [],
                "record_id": "ndltd:manually-found",
                "minutes": 1,
                "notes": "",
            },
        )
        self.assertEqual(status2, 200)

    def test_supersede_only_ever_appends(self) -> None:
        row = next(r for r in self.rows if r["candidate"] is not None)
        base = {
            "case_id": row["case_id"],
            "search_channels": ["linker"],
            "search_queries": [],
            "record_id": row["candidate"]["record_id"],
            "minutes": 0.1,
            "notes": "",
        }
        self.assertEqual(
            self._post("/label", {**base, "op_id": "s-1", "label": "genuine"})[0], 200
        )
        self.assertEqual(
            self._post(
                "/label",
                {**base, "op_id": "s-2", "label": "unresolvable",
                 "search_channels": ["ndltd_web", "ncl_primo"]},
            )[0],
            200,
        )
        lines = self.labels_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(
            [json.loads(line)["label"] for line in lines], ["genuine", "unresolvable"]
        )
        _, final = self._get_json("/final.json")
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]["label"], "unresolvable")


class ServeStartupTests(unittest.TestCase):
    def test_serve_refuses_a_torn_log_before_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = _build_fixture_queue(tmp_path)
            queue_path = tmp_path / "queue.jsonl"
            annotate.write_queue(rows, queue_path)
            labels_path = tmp_path / "labels.jsonl"
            labels_path.write_bytes(b'{"op_id": "1", "case_id":')
            with self.assertRaises(annotate.TornLogError):
                annotate.serve(queue_path, labels_path, host="127.0.0.1", port=0)

    def test_serve_with_repair_archives_tail_then_serves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = _build_fixture_queue(tmp_path)
            queue_path = tmp_path / "queue.jsonl"
            annotate.write_queue(rows, queue_path)
            labels_path = tmp_path / "labels.jsonl"
            candidate_row = next(r for r in rows if r["candidate"] is not None)
            annotate.append_label(
                labels_path,
                annotate.build_decision_row(
                    {
                        "op_id": "seed-1",
                        "doc_id": candidate_row["doc_id"],
                        "citation_idx": candidate_row["idx"],
                        "label": "genuine",
                        "linker_had_candidate": True,
                        "case_id": candidate_row["case_id"],
                        "record_id": candidate_row["candidate"]["record_id"],
                    }
                ),
            )
            with labels_path.open("ab") as stream:
                stream.write(b'{"op_id": "torn", "case_id":')

            port = 18421
            thread = threading.Thread(
                target=annotate.serve,
                kwargs={
                    "queue_path": queue_path,
                    "labels_path": labels_path,
                    "host": "127.0.0.1",
                    "port": port,
                    "repair": True,
                },
                daemon=True,
            )
            thread.start()
            deadline = time.monotonic() + 5
            connected = False
            while time.monotonic() < deadline and not connected:
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
                    conn.request("GET", "/")
                    resp = conn.getresponse()
                    connected = resp.status == 200
                    conn.close()
                except OSError:
                    time.sleep(0.1)
            self.assertTrue(
                connected, "serve(repair=True) did not come up after archiving the torn tail"
            )
            archives = list(tmp_path.glob("labels.jsonl.torn-*"))
            self.assertEqual(len(archives), 1)


class RunIdTests(unittest.TestCase):
    def test_run_id_differs_for_different_queue_or_labels_paths(self) -> None:
        base = annotate.compute_run_id(Path("/tmp/q1.jsonl"), Path("/tmp/l1.jsonl"))
        different_queue = annotate.compute_run_id(Path("/tmp/q2.jsonl"), Path("/tmp/l1.jsonl"))
        different_labels = annotate.compute_run_id(Path("/tmp/q1.jsonl"), Path("/tmp/l2.jsonl"))
        self.assertNotEqual(base, different_queue)
        self.assertNotEqual(base, different_labels)
        self.assertEqual(len(base), 16)

    def test_run_id_is_stable_for_the_same_paths(self) -> None:
        first = annotate.compute_run_id(Path("/tmp/q1.jsonl"), Path("/tmp/l1.jsonl"))
        second = annotate.compute_run_id(Path("/tmp/q1.jsonl"), Path("/tmp/l1.jsonl"))
        self.assertEqual(first, second)

    def test_served_page_embeds_the_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = _build_fixture_queue(tmp_path)
            queue_path = tmp_path / "queue.jsonl"
            annotate.write_queue(rows, queue_path)
            labels_path = tmp_path / "labels.jsonl"
            expected = annotate.compute_run_id(queue_path, labels_path)
            server = annotate.build_server(rows, queue_path, labels_path, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/")
                body = conn.getresponse().read().decode("utf-8")
                conn.close()
            finally:
                server.shutdown()
                thread.join(timeout=5)
                server.server_close()
            self.assertIn(f'const RUN_ID = "{expected}"', body)


class FiniteMinutesTests(unittest.TestCase):
    def test_check_label_rules_rejects_nan_minutes_for_timeout(self) -> None:
        error = annotate._check_label_rules(
            "unresolvable_timeout",
            {"minutes": float("nan"), "search_channels": []},
            {"candidate": None},
        )
        self.assertEqual(error, "unresolvable_timeout_requires_five_minutes")

    def test_check_label_rules_rejects_infinite_minutes_for_timeout(self) -> None:
        error = annotate._check_label_rules(
            "unresolvable_timeout",
            {"minutes": float("inf"), "search_channels": []},
            {"candidate": None},
        )
        self.assertEqual(error, "unresolvable_timeout_requires_five_minutes")

    def test_check_label_rules_accepts_a_real_five_minutes(self) -> None:
        error = annotate._check_label_rules(
            "unresolvable_timeout",
            {"minutes": 5.0, "search_channels": []},
            {"candidate": None},
        )
        self.assertIsNone(error)

    def test_load_and_validate_labels_rejects_nan_constant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            path.write_bytes(b'{"op_id": "1", "case_id": "X", "label": "genuine", "minutes": NaN}\n')
            with self.assertRaises((annotate.TornLogError, ValueError)):
                annotate.load_and_validate_labels(path)

    def test_append_label_refuses_to_write_non_finite_minutes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            with self.assertRaises(ValueError):
                annotate.append_label(
                    path, {"op_id": "1", "case_id": "X", "label": "genuine", "minutes": float("nan")}
                )


class FiniteMinutesServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.rows = _build_fixture_queue(Path(self.tmp.name))
        self.queue_path = Path(self.tmp.name) / "queue.jsonl"
        annotate.write_queue(self.rows, self.queue_path)
        self.labels_path = Path(self.tmp.name) / "labels.jsonl"
        self.server = annotate.build_server(
            self.rows, self.queue_path, self.labels_path, host="127.0.0.1", port=0
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.server_close()
        self.tmp.cleanup()

    def test_post_with_literal_nan_json_constant_is_rejected_at_decode(self) -> None:
        row = self.rows[0]
        raw_body = (
            '{"op_id":"nan-1","case_id":"' + row["case_id"] + '",'
            '"label":"unresolvable_timeout","search_channels":["ndltd_web","ncl_primo"],'
            '"search_queries":[],"record_id":"none","minutes":NaN,"notes":""}'
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(
            "POST", "/label", body=raw_body, headers={"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        status = resp.status
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "invalid_json")
        self.assertFalse(self.labels_path.exists())


class BlankLineTests(unittest.TestCase):
    def test_blank_non_last_line_is_a_hard_failure_with_a_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            path.write_bytes(
                b'{"op_id":"1","case_id":"X","label":"genuine"}\n'
                b"\n"
                b'{"op_id":"2","case_id":"X","label":"unresolvable"}\n'
            )
            with self.assertRaises(ValueError) as ctx:
                annotate.load_and_validate_labels(path)
            self.assertIn("line 2", str(ctx.exception))

    def test_blank_last_line_is_torn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            path.write_bytes(b'{"op_id":"1","case_id":"X","label":"genuine"}\n\n')
            with self.assertRaises(annotate.TornLogError):
                annotate.load_and_validate_labels(path)


class RepairArchiveTests(unittest.TestCase):
    def test_create_archive_file_never_collides_within_the_same_second(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            fd1, path1 = annotate._create_archive_file(path)
            os.close(fd1)
            fd2, path2 = annotate._create_archive_file(path)
            os.close(fd2)
            self.assertNotEqual(path1, path2)
            self.assertTrue(path1.is_file())
            self.assertTrue(path2.is_file())

    def test_repair_reports_a_quarantined_complete_row_by_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            annotate.append_label(path, {"op_id": "1", "case_id": "X", "label": "genuine"})
            complete_no_newline = json.dumps(
                {"op_id": "2", "case_id": "Y", "label": "unresolvable"}
            ).encode("utf-8")
            with path.open("ab") as stream:
                stream.write(complete_no_newline)  # syntactically complete, just untermined
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                archived = annotate.repair_labels_file(path)
            self.assertIsNotNone(archived)
            output = buffer.getvalue()
            self.assertIn("op_id='2'", output)
            self.assertIn("case_id='Y'", output)

    def test_repair_leaves_no_stray_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            annotate.append_label(path, {"op_id": "1", "case_id": "X", "label": "genuine"})
            with path.open("ab") as stream:
                stream.write(b'{"op_id": "2", "case_id":')
            annotate.repair_labels_file(path)
            leftovers = list(Path(tmp).glob("*.repair-tmp"))
            self.assertEqual(leftovers, [])


class StartupReducerValidationTests(unittest.TestCase):
    def test_serve_refuses_a_semantically_invalid_log_before_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = _build_fixture_queue(tmp_path)
            queue_path = tmp_path / "queue.jsonl"
            annotate.write_queue(rows, queue_path)
            labels_path = tmp_path / "labels.jsonl"
            base = {
                "doc_id": "x",
                "citation_idx": 1,
                "label": "genuine",
                "linker_had_candidate": True,
                "search_channels": "",
                "search_queries": [],
                "record_id": "none",
                "minutes": 0,
                "notes": "",
                "decided_at": "2026-01-01T00:00:00+08:00",
                "tool_version": "0",
            }
            # Two different cases sharing one op_id: a duplicate-op_id log.
            annotate.append_label(labels_path, {**base, "op_id": "dup", "case_id": rows[0]["case_id"]})
            annotate.append_label(labels_path, {**base, "op_id": "dup", "case_id": rows[1]["case_id"]})
            with self.assertRaises(ValueError):
                annotate.serve(queue_path, labels_path, host="127.0.0.1", port=0)

    def test_serve_refuses_a_log_with_an_unknown_case_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows = _build_fixture_queue(tmp_path)
            queue_path = tmp_path / "queue.jsonl"
            annotate.write_queue(rows, queue_path)
            labels_path = tmp_path / "labels.jsonl"
            annotate.append_label(
                labels_path,
                {
                    "op_id": "1",
                    "doc_id": "ghost",
                    "citation_idx": 1,
                    "label": "genuine",
                    "linker_had_candidate": True,
                    "search_channels": "",
                    "search_queries": [],
                    "record_id": "none",
                    "minutes": 0,
                    "notes": "",
                    "case_id": "not-a-real-case",
                    "decided_at": "2026-01-01T00:00:00+08:00",
                    "tool_version": "0",
                },
            )
            with self.assertRaises(ValueError):
                annotate.serve(queue_path, labels_path, host="127.0.0.1", port=0)


class ServerFailureStatusTests(unittest.TestCase):
    """The client's retry-on-5xx logic (JS) depends on this server contract:
    a durability failure is a 5xx with an ``error`` code, and it never
    writes a row — the same request retried later is safe to accept."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.rows = _build_fixture_queue(Path(self.tmp.name))
        self.queue_path = Path(self.tmp.name) / "queue.jsonl"
        annotate.write_queue(self.rows, self.queue_path)
        self.labels_path = Path(self.tmp.name) / "labels.jsonl"
        self.server = annotate.build_server(
            self.rows, self.queue_path, self.labels_path, host="127.0.0.1", port=0
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.server_close()
        self.tmp.cleanup()

    def test_append_failure_is_a_5xx_with_an_error_code_and_writes_nothing(self) -> None:
        row = self.rows[0]
        payload = {
            "op_id": "will-fail",
            "case_id": row["case_id"],
            "label": "genuine" if row["candidate"] else "unresolvable",
            "search_channels": ["ndltd_web", "ncl_primo"],
            "search_queries": [],
            "record_id": row["candidate"]["record_id"] if row["candidate"] else "typed-id",
            "minutes": 1,
            "notes": "",
        }
        with mock.patch.object(annotate, "append_label", side_effect=OSError("disk full")):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            conn.request(
                "POST", "/label", body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            status = resp.status
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
        self.assertGreaterEqual(status, 500)
        self.assertIn("error", data)
        self.assertFalse(self.labels_path.exists())

        # The same op_id, retried after the transient failure clears, must
        # still succeed exactly once (this is what makes a client-side
        # retry of the frozen request safe).
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(
            "POST", "/label", body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp2 = conn.getresponse()
        status2 = resp2.status
        conn.close()
        self.assertEqual(status2, 200)
        lines = self.labels_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()
