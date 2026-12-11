from __future__ import annotations

import json
import unittest
from pathlib import Path

from citelink import fieldeq
from citelink.linker import score_author, score_title, score_venue, score_year


FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FixtureH1aTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fx = _load("fixture-h1a.json")
        cls.rows = {row["record_id"]: row for row in cls.fx["records_ndltd"]}
        cls.values = {c["composite_id"]: c["values"] for c in cls.fx["composites"]}
        cls.values.update({s["selection_id"]: s["values"] for s in cls.fx["rejected_selections"] if "values" in s})

    def test_expected_diffs(self) -> None:
        expected = self.fx["expected_diffs"]
        composite_ids = {c["composite_id"] for c in self.fx["composites"]}
        self.assertTrue(composite_ids <= set(expected))
        checked = 0
        for sid, per_row in expected.items():
            values = self.values[sid]
            for record_id, n in per_row.items():
                with self.subTest(selection=sid, row=record_id):
                    self.assertEqual(fieldeq.n_diffs(values, self.rows[record_id]), n)
                checked += 1
        self.assertGreater(checked, 50)

    def test_every_rejected_selection_has_values_or_is_pre_filter(self) -> None:
        for sel in self.fx["rejected_selections"]:
            if sel["selection_id"] in self.fx["expected_diffs"]:
                self.assertIn(sel["selection_id"], self.values)

    def test_linker_scores_through_to_pool_record(self) -> None:
        expected = self.fx["expected"]["linker_scores"]
        self.assertEqual(set(expected), set(self.values) & set(expected))
        for cid, per_record in expected.items():
            v = self.values[cid]
            for record_id, scores in per_record.items():
                rec = fieldeq.to_pool_record(self.rows[record_id])
                got = {
                    "title": score_title(v["title"], rec),
                    "author": score_author((v["author"],), rec),
                    "year": score_year(v["year"], rec),
                    "venue": score_venue(v["venue"], rec),
                }
                with self.subTest(composite=cid, record=record_id):
                    self.assertEqual(got, scores)

    def test_bm25_queries(self) -> None:
        for cid, ranking in self.fx["expected"]["bm25_rankings"].items():
            with self.subTest(composite=cid):
                self.assertEqual(fieldeq.title_query(self.values[cid]), ranking["title_query"])
                self.assertEqual(fieldeq.author_query(self.values[cid]), ranking["author_query"])

    def test_record_token_counts(self) -> None:
        lengths = {rid: len(fieldeq.record_tokens(row)) for rid, row in self.rows.items()}
        self.assertEqual(lengths.pop("ndltd:p11"), 10)
        self.assertEqual(lengths.pop("ndltd:p12"), 8)
        self.assertEqual(set(lengths.values()), {9})
        self.assertEqual(sum(len(fieldeq.record_tokens(r)) for r in self.rows.values()), 117)


class EdgesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fx = _load("fixture-h1a-edges.json")

    def test_filter_cases(self) -> None:
        cases = self.fx["filter_cases"]
        self.assertEqual(len(cases), 3)
        for i, case in enumerate(cases):
            row = case.get("row") or case.get("ncl_record")
            with self.subTest(case=i):
                self.assertEqual(fieldeq.n_diffs(case["values"], row), case["expect_n_diffs"])

    def test_edge_bm25_queries(self) -> None:
        values = {c["composite_id"]: c["values"] for c in self.fx["composites"]}
        for cid, ranking in self.fx["expected"]["bm25_rankings"].items():
            with self.subTest(composite=cid):
                self.assertEqual(fieldeq.title_query(values[cid]), ranking["title_query"])
                self.assertEqual(fieldeq.author_query(values[cid]), ranking["author_query"])

    def test_accented_query_tokens(self) -> None:
        case = self.fx["retriever_cases"]["accented_token"]
        self.assertEqual(fieldeq.title_query(case["query_values"]), sorted(case["expect_title_query_tokens"]))


class PredicateTest(unittest.TestCase):
    def test_school_id(self) -> None:
        self.assertEqual(fieldeq.school_id("國立交通大學"), fieldeq.school_id("國立陽明交通大學"))
        self.assertIsNotNone(fieldeq.school_id("國立交通大學"))
        self.assertEqual(fieldeq.school_id("國立高雄應用科技大學"), fieldeq.school_id("國立高雄第一科技大學"))
        self.assertIsNotNone(fieldeq.school_id("國立高雄應用科技大學"))
        self.assertIsNone(fieldeq.school_id("不存在的火星大學"))
        self.assertIsNone(fieldeq.school_id(None))
        self.assertIsNone(fieldeq.school_id(""))
        self.assertNotEqual(fieldeq.school_id("國立臺灣大學"), fieldeq.school_id("國立政治大學"))

    def test_school_id_self_renames(self) -> None:
        #: the three self-renames of institutions.json (from and to canonicalize
        # to one school) are identities, not rename cycles.
        for old, new in (("嘉南藥理科技大學", "嘉南藥理大學"), ("法鼓佛教學院", "法鼓文理學院"), ("國防醫學院", "國防醫學大學")):
            self.assertIsNotNone(fieldeq.school_id(new))
            self.assertEqual(fieldeq.school_id(old), fieldeq.school_id(new))
            self.assertEqual(fieldeq.school_id(f"{new}護理學系"), fieldeq.school_id(new))
        mapping = fieldeq._rename_map()
        self.assertFalse([k for k, v in mapping.items() if k == v])
        synthetic = {"renames": [
            {"from": "國立臺灣大學", "to": "國立臺灣大學"},
            {"from": "國立交通大學", "to": "國立陽明交通大學"},
        ]}
        from unittest import mock
        with mock.patch.object(fieldeq, "_INSTITUTIONS", synthetic):
            fieldeq._rename_map.cache_clear()
            fieldeq.school_id.cache_clear()
            try:
                self.assertEqual(fieldeq.school_id("國立臺灣大學"), fieldeq.school_id("臺灣大學"))
                self.assertIsNotNone(fieldeq.school_id("國立臺灣大學"))
                self.assertEqual(fieldeq.school_id("國立交通大學"), fieldeq.school_id("國立陽明交通大學"))
            finally:
                fieldeq._rename_map.cache_clear()
                fieldeq.school_id.cache_clear()

    def test_tokens(self) -> None:
        self.assertEqual(fieldeq.tokens("café 研究"), ["café", "研究"])
        self.assertEqual(fieldeq.tokens("利用 YouTube 分享"), ["利用", "youtube", "分享"])
        self.assertEqual(fieldeq.tokens("字"), ["字"])
        self.assertEqual(fieldeq.tokens("研究a字"), ["研究", "a", "字"])
        self.assertEqual(fieldeq.tokens("圖書圖書"), ["图书", "书图", "图书"])
        self.assertEqual(fieldeq.tokens(""), [])

    def test_hex_token_round_trip(self) -> None:
        for token in ["café", "研究", "youtube", "a", "2016"]:
            encoded = fieldeq.hex_token(token)
            self.assertTrue(encoded.startswith("t"))
            self.assertRegex(encoded, r"^t[0-9a-f]+$")
            self.assertEqual(fieldeq.unhex_token(encoded), token)
        self.assertNotEqual(fieldeq.hex_token("café"), fieldeq.hex_token("cafe"))

    def test_title_equal(self) -> None:
        self.assertTrue(fieldeq.title_equal("臺灣研究", "台灣研究"))
        self.assertTrue(fieldeq.title_equal("臺灣圖書館研究：以某館為例", "臺灣圖書館研究"))
        self.assertTrue(fieldeq.title_equal("臺灣圖書館研究（以某館為例）", "臺灣圖書館研究"))
        self.assertTrue(fieldeq.title_equal("臺灣圖書館研究 - 以某館為例", "臺灣圖書館研究"))
        # a prefix without a subtitle separator is not equal (and too short for sim)
        self.assertFalse(fieldeq.title_equal("資訊服務品質與滿意度之關係研究", "資訊服務"))
        self.assertFalse(fieldeq.title_equal("", "資訊"))
        self.assertFalse(fieldeq.title_equal(None, "資訊"))

    def test_author_year(self) -> None:
        self.assertTrue(fieldeq.author_equal("王|小明", "王小明"))
        self.assertFalse(fieldeq.author_equal("王小明", "王小華"))
        self.assertTrue(fieldeq.year_equal(2017, (2015, 2016)))
        self.assertFalse(fieldeq.year_equal(2018, (2015, 2016)))
        self.assertTrue(fieldeq.year_equal(2014, (2015, 2016)))
        self.assertFalse(fieldeq.year_equal(2016, ()))

    def test_venue_equal(self) -> None:
        self.assertTrue(fieldeq.venue_equal("國立交通大學", "資訊管理學系", "國立陽明交通大學", "資訊管理學系"))
        self.assertFalse(fieldeq.venue_equal("國立臺灣大學", "歷史學系", "國立政治大學", "歷史學系"))
        self.assertFalse(fieldeq.venue_equal("國立臺灣大學", "歷史學系", "國立臺灣大學", "圖書資訊學系"))
        self.assertTrue(fieldeq.venue_equal(None, "火星大學歷史學系", None, "火星大學歷史學系"))

    def test_ndltd_row_without_dept_differs_on_venue(self) -> None:
        values = {"title": "資訊行為", "author": "李大華", "year": 2019, "school": "國立政治大學", "dept": "社會學系"}
        row = {"record_id": "x", "title_zh": "資訊行為", "author": "李大華", "year": 107, "school": "國立政治大學", "dept": None}
        self.assertEqual(fieldeq.n_diffs(values, row), 1)

    def test_item_id(self) -> None:
        a = fieldeq.item_id("abc", "cmp:4001:1")
        self.assertEqual(len(a), 17)
        self.assertTrue(a.startswith("item:"))
        self.assertEqual(a, fieldeq.item_id("abc", "cmp:4001:1"))
        self.assertNotEqual(a, fieldeq.item_id("abc", "cmp:4001:2"))
        self.assertNotEqual(a, fieldeq.item_id("abd", "cmp:4001:1"))


if __name__ == "__main__":
    unittest.main()
