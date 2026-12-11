from __future__ import annotations

from pathlib import Path
import tempfile
import unicodedata
import unittest
from unittest import mock

from citelink.extract import (
    ENTRY_START,
    classify,
    extract,
    extract_doi,
    find_section,
    split_entries,
)


SAMPLE_TEXT = """國立測試大學碩士論文
目錄
參考書目 ........................................ 162
這是正文對參考文獻一詞的討論，並不是章節標題。
為了讓模擬文字層超過最低門檻，這一段正文重複描述圖書館、資訊組織、研究方法、
引用查核與資料品質。圖書館資訊組織研究需要保留原始資料，並記錄引用查核結果。
圖書館資訊組織研究需要保留原始資料，並記錄引用查核結果。圖書館資訊組織研究
需要保留原始資料，並記錄引用查核結果。圖書館資訊組織研究需要保留原始資料，
並記錄引用查核結果。圖書館資訊組織研究需要保留原始資料，並記錄引用查核結果。
圖書館資訊組織研究需要保留原始資料，並記錄引用查核結果。圖書館資訊組織研究
需要保留原始資料，並記錄引用查核結果。圖書館資訊組織研究需要保留原始資料，
並記錄引用查核結果。圖書館資訊組織研究需要保留原始資料，並記錄引用查核結果。
圖書館資訊組織研究需要保留原始資料，並記錄引用查核結果。圖書館資訊組織研究
需要保留原始資料，並記錄引用查核結果。圖書館資訊組織研究需要保留原始資料。
\f                                          參考書目

                                           中文文獻
王小甲、王小乙（1983）。合成紙船觀測案例023研究。虛構紙船季刊，47(3)，211–239。
  https://doi.org/doi.org/10.9997/imaginary.paper-boat-alpha
王晴松（2024）。合成紙船觀測案例035研究［未出版之碩士論文］。東海大學
  紙船晴海研究所。
王小丙（1984）。合成案例中的紙船航行方式與觀測記錄研究。虛構積木學

                                               151

                                  doi:10.9996/SYNTHETIC001
\f  刊，29(5)，321–348。https://doi.org/10.9995/IMAGINARY.MODEL-BETA
王小丁、王小戊（2016）。合成方法。虛構觀測月刊，63，419。
王小己、王小庚（1982）。合成案例學導論（二版）。合成出版社。
王晴雅（1986）。合成紙船觀測案例052研究〔未出版之碩士論文〕。淡江大學紙船晴明研究所。
王禾雅（2013）。博士論文博士論文合成紙船觀測案例085研究合成後段［未出版之碩士論文］。淡江大學紙船晴明研究所。

                                           英文文獻
Doe, J., & Roe, J. (1981). Synthetic paper on imaginary archive gardens. Synthetic Example Journal, 57(6), 381–399. https://doi.org/10.9999/synthetic.paper003
Example, S. (1984). Imaginary gardens: a guide to synthetic orchard catalogues. Example Press.
Association for Synthetic Examples. (1984). Draft synthetic garden blueprint. https://example.test/communities/community-
    home/librarydocuments/viewdocument?DocumentKey=00000000-0000-0000-0000-000000000001%0A
架空の図書館研究会（1989 年 4 月 16 日）。架空図書館ガイドライン（第 1 版）。…

\f           附錄一、研究個案背景詳述
附錄正文不應成為參考書目的一部分。
"""


EXPECTED = {
    "王小甲、王小乙（1983）。合成紙船觀測案例023研究。虛構紙船季刊，47(3)，211–239。https://doi.org/doi.org/10.9997/imaginary.paper-boat-alpha": (
        "zh_journal",
        "10.9997/imaginary.paper-boat-alpha",
    ),
    "王晴松（2024）。合成紙船觀測案例035研究［未出版之碩士論文］。東海大學紙船晴海研究所。": (
        "zh_thesis",
        None,
    ),
    "王小丙（1984）。合成案例中的紙船航行方式與觀測記錄研究。虛構積木學刊，29(5)，321–348。https://doi.org/10.9995/IMAGINARY.MODEL-BETA": (
        "zh_journal",
        "10.9995/IMAGINARY.MODEL-BETA",
    ),
    "王小丁、王小戊（2016）。合成方法。虛構觀測月刊，63，419。": (
        "zh_journal",
        None,
    ),
    "王小己、王小庚（1982）。合成案例學導論（二版）。合成出版社。": (
        "zh_other",
        None,
    ),
    "Doe, J., & Roe, J. (1981). Synthetic paper on imaginary archive gardens. Synthetic Example Journal, 57(6), 381–399. https://doi.org/10.9999/synthetic.paper003": (
        "en_doi",
        "10.9999/synthetic.paper003",
    ),
    "Example, S. (1984). Imaginary gardens: a guide to synthetic orchard catalogues. Example Press.": (
        "en_other",
        None,
    ),
    "Association for Synthetic Examples. (1984). Draft synthetic garden blueprint. https://example.test/communities/community-home/librarydocuments/viewdocument?DocumentKey=00000000-0000-0000-0000-000000000001%0A": (
        "en_other",
        None,
    ),
    "王晴雅（1986）。合成紙船觀測案例052研究〔未出版之碩士論文〕。淡江大學紙船晴明研究所。": (
        "zh_thesis",
        None,
    ),
    "王禾雅（2013）。博士論文博士論文合成紙船觀測案例085研究合成後段［未出版之碩士論文］。淡江大學紙船晴明研究所。": (
        "zh_thesis",
        None,
    ),
}


class SectionAndSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = unicodedata.normalize("NFC", SAMPLE_TEXT)
        self.lines = self.text.split("\n")
        located = find_section(self.lines)
        self.assertIsNotNone(located)
        self.start, self.end, self.heading = located
        self.entries = split_entries(
            self.lines, self.start, self.end, "tdr-fixture"
        )

    def test_finds_real_heading_and_stops_at_appendix(self) -> None:
        self.assertEqual(self.heading, "參考書目")
        self.assertEqual(
            self.lines[self.start - 1].replace("\f", "").strip(), "參考書目"
        )
        self.assertTrue(
            self.lines[self.end].replace("\f", "").strip().startswith("附錄")
        )

    def test_expected_entries_and_classes(self) -> None:
        self.assertEqual(len(self.entries), 11)
        actual = {entry.raw: (entry.cls, entry.doi) for entry in self.entries}
        for raw, expected in EXPECTED.items():
            with self.subTest(raw=raw):
                self.assertIn(raw, actual)
                self.assertEqual(actual[raw], expected)

    def test_page_break_entry_remains_one_entry(self) -> None:
        entry = next(entry for entry in self.entries if entry.raw.startswith("王小丙"))
        self.assertNotEqual(entry.page_start, entry.page_end)
        self.assertEqual(entry.n_lines, 2)

    def test_language_blocks_are_context_only(self) -> None:
        chinese = next(entry for entry in self.entries if entry.raw.startswith("王小甲"))
        english = next(entry for entry in self.entries if entry.raw.startswith("Doe"))
        japanese = next(entry for entry in self.entries if entry.raw.startswith("架空の"))
        self.assertEqual(chinese.lang_block, "zh")
        self.assertEqual(english.lang_block, "en")
        self.assertEqual(japanese.lang_block, "en")
        self.assertEqual((japanese.cls, japanese.script), ("unknown", "kana"))

    def test_thesis_title_word_does_not_override_marker(self) -> None:
        entry = next(entry for entry in self.entries if entry.raw.startswith("王禾雅"))
        self.assertEqual(entry.cls, "zh_thesis")
        self.assertEqual(entry.year_hint, 2013)

    def test_splits_ditto_entry_after_sentence_ending_period(self) -> None:
        vectors = (
            (
                "王明竹（2021），〈合成紙船的航行模式〉。淡江大學紙橋模型研究所碩士論文。 ──（2023），〈論合成紙船作為模型〉。《合成範例學報》，37：241-263。",
                "──（2023）",
            ),
            (
                "王小寅，2006，〈合成模型關係的形成〉。《合成案例研究季刊》。 ──，2023，《合成模型的極限》。宜蘭：合成出版社。",
                "──，2023",
            ),
        )
        for raw, second_start in vectors:
            with self.subTest(second_start=second_start):
                entries = split_entries([raw], 0, 1, "tdr-ditto")
                self.assertEqual(len(entries), 2)
                self.assertTrue(entries[0].raw.endswith("。"))
                self.assertTrue(entries[1].raw.startswith(second_start))

    def test_strips_terminal_retrieved_url_clause(self) -> None:
        lines = [
            "王松晨（1980）。合成花園資料之建置方法研究（博士論文，淡江大學紙船晴竹研究所，宜蘭市）。取自 https://example.test/11296/synthetic"
        ]
        entries = split_entries(lines, 0, len(lines), "tdr-url")
        self.assertEqual(len(entries), 1)
        self.assertEqual(
            entries[0].raw,
            "王松晨（1980）。合成花園資料之建置方法研究（博士論文，淡江大學紙船晴竹研究所，宜蘭市）。",
        )


class ClassificationTests(unittest.TestCase):
    def test_doi_cleanup_and_balanced_parentheses(self) -> None:
        self.assertEqual(
            extract_doi("https://doi.org/doi.org/10.9997/imaginary.paper-boat-alpha。"),
            "10.9997/imaginary.paper-boat-alpha",
        )
        self.assertEqual(
            extract_doi("https://doi.org/10.9998/imaginary.paper-bridge(gamma)"),
            "10.9998/imaginary.paper-bridge(gamma)",
        )
        self.assertEqual(
            extract_doi("See doi:10.1000/example(appendix))."),
            "10.1000/example(appendix)",
        )

    def test_short_string_is_unknown(self) -> None:
        cls, script, _, _ = classify("短短短短短短短短短短")
        self.assertEqual((cls, script), ("unknown", "other"))

    def test_url_letters_do_not_turn_chinese_entry_latin(self) -> None:
        cls, script, _, year = classify(
            "王小明（1988）。這是一筆完整中文網頁資料。https://example.com/OnlyLatinHere"
        )
        self.assertEqual((cls, script, year), ("zh_other", "cjk", 1988))

    def test_minguo_year_is_converted(self) -> None:
        self.assertEqual(classify("王小明（民國 104）。這是一筆完整的中文資料。")[3], 2015)


class EntryStartTests(unittest.TestCase):
    def test_required_positive_vectors(self) -> None:
        vectors = [
            "王小子（編）（1998）。合成字彙與案例。例子出版社。",
            "王小丑（1986，11 月）。合成活動說明！…",
            "合成影片小組（1988，12 月 20 日）。一個合成範例是如何產生的？…",
            "合成資料研究會（無日期）。虛構村落觀測指標。…",
            "Doe, J., & Roe, L. (Eds.). (1985). The organization of synthetic gardens…",
            "Synthetic Example Center (n.d.). So, which example…",
        ]
        for vector in vectors:
            with self.subTest(vector=vector):
                self.assertIsNotNone(ENTRY_START.match(vector))

    def test_continuation_vector_does_not_match(self) -> None:
        self.assertIsNone(
            ENTRY_START.match(
                "Imaginary Model Review, 43(7), 281-309. https://doi.org/10.9994/imaginary.continuation-delta"
            )
        )

    def test_nfc_compatibility_ideograph_is_canonicalized(self) -> None:
        lines = [
            "李小華（2013）。合成模型研究歷程［未出版之碩士論文］。東海大學。",
            "王小明（2014）。第一筆足夠長的中文資料。出版社。",
            "王小華（2015）。第二筆足夠長的中文資料。出版社。",
            "王小美（2016）。第三筆足夠長的中文資料。出版社。",
            "王小強（2017）。第四筆足夠長的中文資料。出版社。",
        ]
        entries = split_entries(lines, 0, len(lines), "tdr-nfc")
        self.assertTrue(entries[0].start_ok)
        self.assertTrue(entries[0].raw.startswith("李"))
        self.assertIn("（2013）", entries[0].raw)


class ExtractErrorTests(unittest.TestCase):
    def test_missing_pdf_returns_not_found_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = extract(root / "missing.pdf", "tdr-missing", root / "out")
            self.assertEqual(result.status, "error")
            self.assertEqual(result.summary["error"], "not_found")
            self.assertTrue((root / "out" / "tdr-missing.refs.jsonl").exists())
            self.assertTrue((root / "out" / "tdr-missing.summary.json").exists())

    def test_short_text_layer_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch("citelink.extract.pdf_to_text", return_value="資料" * 50):
                result = extract(root / "image-only.pdf", "tdr-image", root / "out")
            self.assertEqual(result.status, "error")
            self.assertEqual(result.summary["error"], "no_text_layer")
            self.assertEqual(result.entries, [])


if __name__ == "__main__":
    unittest.main()
