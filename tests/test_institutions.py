from __future__ import annotations

import json
from pathlib import Path
import unittest

from citelink.institutions import canon_dept, canon_school, normalize_dept


DATA_PATH = Path(__file__).parents[1] / "citelink" / "data" / "institutions.json"


class DepartmentReductionTests(unittest.TestCase):
    def test_all_declared_reduction_cases(self) -> None:
        data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        cases = data["dept_reduction_rules"]["test_cases"]
        self.assertEqual(len(cases), 20)
        for case in cases:
            with self.subTest(raw=case["input"]):
                self.assertEqual(normalize_dept(case["input"]), case["expected"])

    def test_department_aliases_are_looked_up_after_reduction(self) -> None:
        self.assertEqual(canon_dept("圖資所"), "圖書資訊學研究所")
        self.assertEqual(canon_dept("圖書資訊學系碩士班"), "圖書資訊學系")
        self.assertIsNone(canon_dept("未收錄單位"))


class SchoolAliasTests(unittest.TestCase):
    def test_ten_school_aliases(self) -> None:
        cases = {
            "NTU": "國立臺灣大學",
            "台大": "國立臺灣大學",
            "臺大": "國立臺灣大學",
            "師大": "國立臺灣師範大學",
            "政大": "國立政治大學",
            "成大": "國立成功大學",
            "清大": "國立清華大學",
            "輔大": "輔仁大學",
            "天主教輔仁大學": "輔仁大學",
            "陽明交大": "國立陽明交通大學",
        }
        self.assertEqual(len(cases), 10)
        for alias, expected in cases.items():
            with self.subTest(alias=alias):
                self.assertEqual(canon_school(alias), expected)

    def test_prefix_matching_distinguishes_schools_from_short_alias_collisions(self) -> None:
        cases = {
            "中央民族大學民族學系": None,
            "中央研究院資訊科學研究所": None,
            "台大法律學研究所": "國立臺灣大學",
            "國立中央大學資訊工程學系": "國立中央大學",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(canon_school(raw), expected)

    def test_every_school_rename_pair_is_factually_locked(self) -> None:
        data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        actual = [
            (row["from"], row["to"], row["year"])
            for row in data["renames"]
            if "from" in row
        ]
        expected = [
            ("國立交通大學", "國立陽明交通大學", 2021),
            ("國立陽明大學", "國立陽明交通大學", 2021),
            ("國立高雄應用科技大學", "國立高雄科技大學", 2018),
            ("國立高雄第一科技大學", "國立高雄科技大學", 2018),
            ("國立高雄海洋科技大學", "國立高雄科技大學", 2018),
            ("國立屏東教育大學", "國立屏東大學", 2014),
            ("國立屏東商業技術學院", "國立屏東大學", 2014),
            ("國立新竹教育大學", "國立清華大學", 2016),
            ("國立花蓮教育大學", "國立東華大學", 2008),
            ("臺北市立教育大學", "臺北市立大學", 2013),
            ("臺北巿立體育學院", "臺北市立大學", 2013),
            ("國立臺北商業技術學院", "國立臺北商業大學", 2014),
            ("國立臺灣體育學院", "國立臺灣體育運動大學", 2011),
            ("嘉南藥理科技大學", "嘉南藥理大學", 2017),
            ("致理技術學院", "致理科技大學", 2015),
            ("亞東技術學院", "亞東科技大學", 2022),
            ("元培科技大學", "元培醫事科技大學", 2014),
            ("南榮技術學院", "南榮科技大學", 2013),
            ("台北海洋技術學院", "台北海洋科技大學", 2017),
            ("華夏技術學院", "華夏科技大學", 2014),
            ("崇右技術學院", "崇右影藝科技大學", 2017),
            ("育達商業科技大學", "育達科技大學", 2013),
            ("東方設計學院", "東方設計大學", 2018),
            ("法鼓佛教學院", "法鼓文理學院", 2014),
            ("國防醫學院", "國防醫學大學", 2000),
            ("國防管理學院", "國防大學", 2000),
            ("清雲科技大學", "健行科技大學", 2012),
            ("國立臺北護理學院", "國立臺北護理健康大學", 2010),
        ]
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
