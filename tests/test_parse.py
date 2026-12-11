from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from citelink.cli import main
from citelink.extract import classify
from citelink.institutions import canon_school
from citelink.parse import parse_citation, parse_en_doi, parse_jsonl, parse_zh_thesis


GRAMMAR45_FIXTURE = Path(__file__).parent / "fixtures" / "parse_grammar45.jsonl"
ZH_THESIS_V2_FIXTURE = Path(__file__).parent / "fixtures" / "parse_zh_thesis_v2.jsonl"
# Synthetic grammar cases rejected by the shared venue rule:
# a foreign city trailer, an unknown school, and two mismatched brackets.
GRAMMAR45_NOW_REJECTED = {
    "synthetic-ref-079#7079": "unrecognized_city",
    "synthetic-ref-220#7220": "venue_unknown_school",
    "synthetic-ref-208#7208": "unbalanced_brackets",
    "synthetic-ref-207#7207": "unbalanced_brackets",
}

class ChineseGrammarTests(unittest.TestCase):
    def test_all_declared_bracket_styles_and_author_splitting(self) -> None:
        for opening, closing in (("［", "］"), ("〔", "〕"), ("（", "）"), ("[", "]")):
            raw = f"王小明、李小華（2019a）。一個保留：標點的題名{opening}未出版之碩士論文{closing}。國立臺灣大學資訊工程學系。"
            with self.subTest(opening=opening):
                parsed = parse_zh_thesis(raw)
                self.assertTrue(parsed.parse_ok, parsed.parse_notes)
                self.assertEqual(parsed.authors, ["王小明", "李小華"])
                self.assertEqual(parsed.title, "一個保留：標點的題名")
                self.assertEqual(parsed.year, 2019)
                self.assertEqual(parsed.venue, "國立臺灣大學資訊工程學系")

    def test_apa5_and_abbreviated_forms(self) -> None:
        apa5 = parse_zh_thesis(
            "王小明（民98）。舊式題名。國立臺灣大學資訊工程學系碩士論文，未出版，臺北市。"
        )
        abbreviated = parse_zh_thesis(
            "王小明（2009）。簡式題名。國立臺灣大學資訊工程學系碩士論文。"
        )
        self.assertEqual(
            (apa5.parse_ok, apa5.title, apa5.year, apa5.venue),
            (True, "舊式題名", 2009, "國立臺灣大學資訊工程學系"),
        )
        self.assertEqual(
            (abbreviated.parse_ok, abbreviated.title, abbreviated.venue),
            (True, "簡式題名", "國立臺灣大學資訊工程學系"),
        )

    def test_unrecognized_or_corrupt_input_is_an_explicit_failure(self) -> None:
        article = parse_zh_thesis(
            "王小午（2004）。合成樣本中的博碩士論文使用虛構問卷研究方法之分析。虛構模型學報，(23)，311-329。"
        )
        corrupt = parse_zh_thesis(
            "王小未（2000）。合成問卷模擬方法評估研究。〔未出版之碩士論文〕。國立臺北大學﹞。"
        )
        self.assertFalse(article.parse_ok)
        self.assertFalse(corrupt.parse_ok)
        self.assertTrue(article.parse_notes)
        self.assertTrue(corrupt.parse_notes)

    def test_grammar45_fixture_recovers_exact_fields_and_fails_closed(self) -> None:
        rows = [
            json.loads(line)
            for line in GRAMMAR45_FIXTURE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), 30)

        recovered = 0
        for row in rows:
            with self.subTest(cid=row["cid"]):
                parsed = parse_citation(row)
                expected = row["expected"]
                if row["cid"] in GRAMMAR45_NOW_REJECTED:
                    self.assertEqual(parsed.parse_notes, [GRAMMAR45_NOW_REJECTED[row["cid"]]])
                    expected = None
                if expected is None:
                    self.assertFalse(parsed.parse_ok)
                    self.assertEqual((parsed.authors, parsed.title, parsed.year, parsed.venue), ([], "", 0, ""))
                    continue
                recovered += 1
                self.assertTrue(parsed.parse_ok, parsed.parse_notes)
                self.assertEqual(parsed.authors, expected["authors"])
                self.assertEqual(parsed.title, expected["title"])
                self.assertEqual(parsed.year, expected["year"])
                self.assertEqual(parsed.venue, expected["venue"])
        self.assertGreaterEqual(recovered, 24)


class ChineseThesisV2Tests(unittest.TestCase):
    @staticmethod
    def rows() -> list[dict]:
        return [
            json.loads(line)
            for line in ZH_THESIS_V2_FIXTURE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_fixture_covers_every_v1_failure_and_40_v1_successes(self) -> None:
        rows = self.rows()
        self.assertEqual(len(rows), 191)
        self.assertEqual(sum(not row["v1_ok"] for row in rows), 151)
        self.assertEqual(sum(row["v1_ok"] for row in rows), 40)

    def test_expected_rows_parse_to_exact_fields(self) -> None:
        for row in self.rows():
            if not row["expect_ok"]:
                continue
            with self.subTest(doc_id=row["doc_id"], idx=row["idx"]):
                parsed = parse_citation({"raw": row["raw"], "class": "zh_thesis"})
                self.assertTrue(parsed.parse_ok, parsed.parse_notes)
                self.assertEqual(parsed.source_type, "zh_thesis")
                self.assertEqual(
                    (parsed.authors, parsed.title, parsed.year, parsed.venue),
                    (row["authors"], row["title"], row["year"], row["venue"]),
                )

    def test_rejected_rows_fail_closed_with_the_expected_note(self) -> None:
        for row in self.rows():
            if row["expect_ok"]:
                continue
            with self.subTest(doc_id=row["doc_id"], idx=row["idx"]):
                parsed = parse_citation({"raw": row["raw"], "class": "zh_thesis"})
                self.assertFalse(parsed.parse_ok)
                self.assertEqual(parsed.parse_notes, [row["expect_note"]])
                self.assertEqual(
                    (parsed.authors, parsed.title, parsed.year, parsed.venue), ([], "", 0, "")
                )

    def test_v1_successes_keep_v1_fields_unless_the_venue_rule_changed_them(self) -> None:
        v1_rows = [row for row in self.rows() if row["v1_ok"]]
        self.assertEqual(len(v1_rows), 40)
        self.assertEqual(sum("v1_venue" in row for row in v1_rows), 10)
        for row in v1_rows:
            with self.subTest(doc_id=row["doc_id"], idx=row["idx"]):
                parsed = parse_zh_thesis(row["raw"])
                if "v1_venue" in row:
                    self.assertNotEqual(parsed.venue, row["v1_venue"])
                    continue
                self.assertTrue(parsed.parse_ok, parsed.parse_notes)
                self.assertEqual(
                    (parsed.authors, parsed.title, parsed.year, parsed.venue),
                    (row["authors"], row["title"], row["year"], row["venue"]),
                )

    def test_same_citation_gets_same_venue_whatever_the_year_separator(self) -> None:
        body = "測試題名研究（未出版之碩士論文）。國立臺灣大學圖書資訊學研究所，臺北市。"
        v1 = parse_zh_thesis("王小明（2010）。" + body)
        v2 = parse_zh_thesis("王小明（2010）：" + body)
        for parsed in (v1, v2):
            self.assertTrue(parsed.parse_ok, parsed.parse_notes)
            self.assertEqual(parsed.venue, "國立臺灣大學圖書資訊學研究所")

    def test_shared_venue_rule_rejects_leftovers_and_unknown_schools(self) -> None:
        cases = {
            # v1 bracketed grammar used to keep this garbage as the venue.
            "王小明（2010）。測試題名研究（未出版之碩士論文）。國立臺灣大學，臺北市。 。另一題名。":
                "venue_trailing_content",
            "王小明（2010）。測試題名研究（未出版之碩士論文）。某師範大學，哈爾濱。":
                "venue_trailing_content",
            # A title fragment glued to the school name no longer passes as a venue.
            "王小明（2010）：測試題名研究。資料分析國立某大學某所碩士論文。": "venue_unknown_school",
            "王小明（2010）。測試題名研究。國立師範大學某研究所碩士論文。": "venue_unknown_school",
            "王小明（2011）：前段題名研究。國立臺灣大學後段題名碩士論文。":
                "venue_trailing_content",
        }
        for raw, note in cases.items():
            with self.subTest(raw=raw):
                parsed = parse_zh_thesis(raw)
                self.assertFalse(parsed.parse_ok)
                self.assertEqual(parsed.parse_notes, [note])

    def test_global_rules_also_reject_period_separated_v1_shapes(self) -> None:
        cases = {
            "王小明（2010）。第一篇文章。資訊研究。李小華（2011）。第二篇題名（未出版之碩士論文）。國立臺灣大學資訊學系。":
                "multiple_year_parens",
            "陳小華（2019）。教師（含代理教師]資訊行為（未出版之碩士論文）。國立臺灣大學教育學系。":
                "unbalanced_brackets",
            "王小明（2011）。題名。國立臺灣大學碩士論文。": "title_too_short",
            "王小明（2011）。學位論文寫作研究。國立臺灣大學碩士論文。":
                "multiple_degree_marks",
        }
        for raw, note in cases.items():
            with self.subTest(raw=raw):
                parsed = parse_zh_thesis(raw)
                self.assertFalse(parsed.parse_ok)
                self.assertEqual(parsed.parse_notes, [note])

    def test_venue_labels_are_not_treated_as_cities(self) -> None:
        cases = {
            "王小卯，1982，《合成花園中的模型道路與測量程序之相關研究》。發布地點：逢甲大學紙船青思學系碩士在職專班碩士論文。":
                "逢甲大學紙船青思學系碩士在職專班",
            "王小辰，2018，《合成紙船觀測設備驗證程序之研究》。發表地點：逢甲大學紙船禾竹學系碩士在職專班碩士論文。":
                "逢甲大學紙船禾竹學系碩士在職專班",
        }
        for raw, venue in cases.items():
            with self.subTest(raw=raw):
                parsed = parse_zh_thesis(raw)
                self.assertTrue(parsed.parse_ok, parsed.parse_notes)
                self.assertEqual(parsed.venue, venue)

    def test_program_acronym_may_follow_a_valid_venue_unit(self) -> None:
        parsed = parse_zh_thesis(
            "王小巳，2023，《合成模型觀測員角色與功能之研究》。"
            "宜蘭市：逢甲大學紙船竹林研究所學位論文。"
        )
        self.assertTrue(parsed.parse_ok, parsed.parse_notes)
        self.assertEqual(parsed.venue, "逢甲大學紙船竹林研究所")

    def test_cjk_author_gaps_are_removed_without_changing_latin_names(self) -> None:
        cjk = parse_zh_thesis(
            "王 小 明（2010）：測試題名研究。國立臺灣大學資訊工程學系碩士論文。"
        )
        latin = parse_zh_thesis(
            "John Smith（2010）：測試題名研究。國立臺灣大學資訊工程學系碩士論文。"
        )
        self.assertEqual(cjk.authors, ["王小明"])
        self.assertEqual(latin.authors, ["John Smith"])

    def test_school_guard_accepts_ownership_prefix_and_renamed_schools(self) -> None:
        cases = {
            "國立花蓮教育大學多元文化研究所": "國立花蓮教育大學",
            "東方設計學院文化創意設計研究所": "東方設計學院",
            "國立高雄第一科技大學應用日語研究所": "國立高雄第一科技大學",
            "台北科技大學建築與都市設計研究所": "國立臺北科技大學",
            "台灣科技大學設計學院建築研究所": "國立臺灣科技大學",
            "私立東吳大學": "東吳大學",
            "國立暨南大學社會政策與社會工作學系": "國立暨南國際大學",
        }
        for venue, school in cases.items():
            with self.subTest(venue=venue):
                self.assertEqual(canon_school(venue), school)

    def test_v2_families_on_constructed_strings(self) -> None:
        cases = {
            "王小明（2010）《測試題名研究》。臺北：國立臺灣大學資訊工程學系碩士論文。": (
                "測試題名研究", 2010, "國立臺灣大學資訊工程學系"),
            "王小明（2011）：測試題名研究。國立臺灣大學資訊工程學系碩士論文，未出版，台北。": (
                "測試題名研究", 2011, "國立臺灣大學資訊工程學系"),
            "王小明（民99）：測試題名研究。國立臺灣大學資訊工程學系碩士論文。": (
                "測試題名研究", 2010, "國立臺灣大學資訊工程學系"),
            "15. 王小明（2012）：測試題名研究。未出版碩士論文，新北市：國立臺灣大學。": (
                "測試題名研究", 2012, "國立臺灣大學"),
            "王小明（2012）。測試題名研究。﹝碩士論文。國 立 臺 灣 大 學﹞臺灣博碩士論文知識加值系統。"
            "https://example.test/11296/synthetic": ("測試題名研究", 2012, "國立臺灣大學"),
        }
        for raw, (title, year, venue) in cases.items():
            with self.subTest(raw=raw):
                parsed = parse_zh_thesis(raw)
                self.assertTrue(parsed.parse_ok, parsed.parse_notes)
                self.assertEqual(
                    (parsed.authors, parsed.title, parsed.year, parsed.venue),
                    (["王小明"], title, year, venue),
                )

    def test_v2_fail_closed_rules_on_constructed_strings(self) -> None:
        cases = {
            "王小明（2011）：測試題名研究。國立測試大學資訊學系碩士論文。李小華（2012）。另一題名。":
                "multiple_year_parens",
            "王小明（2011）：碩士論文寫作研究。國立測試大學資訊學系碩士論文。": "multiple_degree_marks",
            "王小明（2011）：測試題名研究。資訊學刊，12(3)，45-67。國立測試大學碩士論文。": "journal_signal",
            "王小明（2011）：《測試題名研究。國立測試大學資訊學系碩士論文。": "unbalanced_brackets",
            "王小明（2011）測試題名研究。國立測試大學資訊學系碩士論文。": "missing_year_separator",
            "王小明（2011） 測試題名研究（未出版之碩士論文）。國立測試大學，臺北市。": "missing_year_separator",
            "王小明（2011）：題名。國立測試大學資訊學系碩士論文。": "title_too_short",
            "王小明（2011）：測試題名研究。測試研究所碩士論文。": "venue_unknown_school",
            "王小明（2011）：測試題名研究。未出版之碩士論文，北京大學哲學系，北京市。": "unrecognized_city",
        }
        for raw, note in cases.items():
            with self.subTest(raw=raw):
                parsed = parse_zh_thesis(raw)
                self.assertFalse(parsed.parse_ok)
                self.assertEqual(parsed.parse_notes, [note])


class EnglishDoiTests(unittest.TestCase):
    def test_extracts_simple_en_doi_core_and_authors(self) -> None:
        parsed = parse_en_doi(
            "Doe, J., & Roe, J. (2013). Synthetic paper on imaginary gardens. "
            "Synthetic Example Journal. https://doi.org/10.9999/synthetic.paper003"
        )
        self.assertTrue(parsed.parse_ok, parsed.parse_notes)
        self.assertEqual(parsed.authors, ["Doe, J.", "Roe, J."])
        self.assertEqual(parsed.title, "Synthetic paper on imaginary gardens")
        self.assertEqual(parsed.doi, "10.9999/synthetic.paper003")


class ClassificationRegressionTests(unittest.TestCase):
    def test_thesis_words_inside_article_title_do_not_classify_as_thesis(self) -> None:
        raw = "王小午（2004）。合成樣本中的博碩士論文使用虛構問卷研究方法之分析。虛構模型學報，(23)，311-329。"
        self.assertEqual(classify(raw)[0], "zh_journal")

    def test_unbracketed_thesis_clause_still_classifies(self) -> None:
        raw = "王小明（2009）。題名。國立測試大學資訊學系碩士論文，未出版，臺北市。"
        self.assertEqual(classify(raw)[0], "zh_thesis")


class ParseCliTests(unittest.TestCase):
    def test_parse_file_outputs_augmented_jsonl(self) -> None:
        record = {
            "doc_id": "fixture",
            "idx": 1,
            "raw": "王小明（2019）。測試題名［未出版之碩士論文］。國立臺灣大學資訊工程學系。",
            "class": "zh_thesis",
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.refs.jsonl"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                status = main(["parse", "file", str(path)])

        self.assertEqual(status, 0)
        parsed = json.loads(output.getvalue())
        self.assertEqual(parsed["doc_id"], "fixture")
        self.assertEqual(parsed["authors"], ["王小明"])
        self.assertEqual(parsed["title"], "測試題名")
        self.assertEqual(parsed["year"], 2019)
        self.assertEqual(parsed["venue"], "國立臺灣大學資訊工程學系")
        self.assertTrue(parsed["parse_ok"])

    def test_parse_jsonl_resolves_ditto_author_from_previous_entry(self) -> None:
        records = [
            {
                "doc_id": "fixture",
                "idx": 1,
                "raw": "王小申（2017）。《合成案例的建立或模型的調整》。東海大學紙船青文研究所碩士論文。",
                "class": "zh_thesis",
            },
            {
                "doc_id": "fixture",
                "idx": 2,
                "raw": "──（1982）。合成前段組合或拆分？合成花園模型中的紙船路徑合成後段。東海大學紙船青文研究所博士論文。",
                "class": "zh_thesis",
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.refs.jsonl"
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
                encoding="utf-8",
            )
            output = io.StringIO()
            count = parse_jsonl(path, output)

        parsed = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(count, 2)
        self.assertEqual(parsed[1]["authors"], ["王小申"])
        self.assertTrue(parsed[1]["parse_ok"])

    def test_parse_jsonl_fails_closed_when_ditto_author_has_no_predecessor(self) -> None:
        record = {
            "doc_id": "fixture",
            "idx": 1,
            "raw": "──（2016）。合成前段組合或拆分？合成花園模型中的紙船路徑合成後段。國立清華大學社會學研究所博士論文。",
            "class": "zh_thesis",
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.refs.jsonl"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            output = io.StringIO()
            parse_jsonl(path, output)

        parsed = json.loads(output.getvalue())
        self.assertFalse(parsed["parse_ok"])
        self.assertEqual(parsed["parse_notes"], ["unresolved_ditto_author"])


if __name__ == "__main__":
    unittest.main()
