from __future__ import annotations

import unittest

from citelink.normalize import (
    academic_year_to_ad,
    contains,
    norm_text,
    sim,
    to_ad_year,
)


class NormalizeTests(unittest.TestCase):
    def test_traditional_simplified_and_colon_variants_match(self) -> None:
        self.assertEqual(
            sim(
                "臺灣合成紙船：觀測研究",
                "台灣合成紙船:觀測研究",
            ),
            1.0,
        )

    def test_full_width_latin_digits_and_space_normalize(self) -> None:
        self.assertEqual(norm_text("ＡＢＣ１２３　全形"), norm_text("abc123 全形"))

    def test_subtitle_omission_uses_containment_rule(self) -> None:
        full = "合成紙船觀測案例147研究： 以《虛構紙船社團》為例"
        short = "合成紙船觀測案例147研究"
        self.assertTrue(contains(full, short))
        self.assertGreaterEqual(sim(full, short), 0.95)

    def test_identical_chinese_title_matches(self) -> None:
        title = "合成紙船觀測案例056研究"
        self.assertEqual(sim(title, title), 1.0)

    def test_unrelated_chinese_titles_do_not_match(self) -> None:
        self.assertLess(
            sim(
                "合成紙船觀測案例056研究",
                "虛構森林步道規劃模型",
            ),
            0.5,
        )

    def test_latin_casefold_matches(self) -> None:
        self.assertEqual(
            sim(
                "Synthetic paper on imaginary archive gardens",
                "Synthetic Paper on Imaginary Archive Gardens",
            ),
            1.0,
        )

    def test_to_ad_year_from_academic_year(self) -> None:
        self.assertEqual(to_ad_year(111), 2022)

    def test_to_ad_year_from_republic_year_string(self) -> None:
        self.assertEqual(to_ad_year("民國 98"), 2009)

    def test_to_ad_year_keeps_ad_year(self) -> None:
        self.assertEqual(to_ad_year(2023), 2023)

    def test_academic_year_span(self) -> None:
        self.assertEqual(academic_year_to_ad(111), (2022, 2023))


if __name__ == "__main__":
    unittest.main()
