from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from citelink import attribution, h1a
from citelink.attribution import ELEMENTS


FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST_SHA = "d7c44acba7caae005a52fb57aaad62ebe93feae5ff57e1904b57326e1fecf20a"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FixtureP9Test(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _load("fixture-h1a.json")
        self.exp = self.fx["expected"]
        self.records = {r["record_id"]: r for r in self.fx["records_ndltd"]}

    def _pool(self, cid):
        return [self.records[r] for r in self.exp["pools"][cid]]

    def test_parser_recovers_values(self) -> None:
        for c in self.fx["composites"]:
            v = attribution.parsed_values(c["rendered"])
            with self.subTest(composite=c["composite_id"]):
                self.assertEqual((v["title"], v["author"], v["year"], v["venue"]),
                                 (c["values"]["title"], c["values"]["author"], c["values"]["year"], c["values"]["venue"]))
                self.assertEqual(v["school"], c["values"]["school"])

    def test_field_scores_equal_linker_scores(self) -> None:
        for c in self.fx["composites"]:
            values = attribution.parsed_values(c["rendered"])
            for rid, want in self.exp["linker_scores"][c["composite_id"]].items():
                with self.subTest(composite=c["composite_id"], record=rid):
                    self.assertEqual(attribution.field_scores(values, self.records[rid]), want)

    def test_method_p9(self) -> None:
        m = self.exp["method_p9"]
        for c in self.fx["composites"]:
            cid = c["composite_id"]
            got = attribution.attribute(c["rendered"], self._pool(cid))
            with self.subTest(composite=cid):
                self.assertEqual(got["cover"], m["cover"][cid])
                self.assertEqual(got["explained_count"], m["explained_count"][cid])
                self.assertEqual(got["tie_broken_by_position"], m["tie_broken_by_position"][cid])
                self.assertEqual(got["assignment"], m["assignment"][cid])
                self.assertEqual(got["rankings"], m["rankings"][cid])

    def test_equality_join(self) -> None:
        ej = self.exp["equality_join"]
        for c in self.fx["composites"]:
            cid = c["composite_id"]
            got = attribution.equality_join(c["rendered"], self._pool(cid))
            with self.subTest(composite=cid):
                self.assertEqual(got["first_compatible"], ej["first_compatible"][cid])
                self.assertEqual(got["fallback"], ej["fallback"][cid])
                self.assertEqual(got["rankings"], ej["rankings"][cid])
                self.assertEqual(got["assignment"], self.exp["method_p9"]["assignment"][cid])

    def test_outputs_validate_and_run_split(self) -> None:
        pools = self.exp["pools"]
        keys = h1a.all_keys(pools)
        imap = h1a.item_map(self.fx["composites"], MANIFEST_SHA)
        inverse = {cid: iid for iid, cid in imap.items()}
        items = [
            {"item_id": inverse[c["composite_id"]], "rendered": c["rendered"], "pool": pools[c["composite_id"]],
             "records": [self.records[r] for r in pools[c["composite_id"]]]}
            for c in self.fx["composites"]
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for which in ("method", "baseline"):
                out = Path(tmp) / f"{which}.json"
                counts = attribution.run_split(items, out, which)
                self.assertEqual(counts["n_items"], 5)
                payload = json.loads(out.read_text(encoding="utf-8"))
                h1a.validate_rankings(payload["rankings"], pools, keys, item_map=imap)
                with self.assertRaises(FileExistsError):
                    attribution.run_split(items, out, which)
                if which == "method":
                    self.assertEqual(counts["ties"], 1)
                    self.assertEqual(counts["explained_count_histogram"], {"4": 5})
                else:
                    self.assertEqual(counts["fallbacks"], 0)
            leaky = [dict(items[0], composite_id="cmp:4001:1")]
            with self.assertRaises(ValueError):
                attribution.run_split(leaky, Path(tmp) / "leak.json")


class EdgeP9Test(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = _load("fixture-h1a-edges.json")["p9_cases"]
        self.records = {r["record_id"]: r for r in self.cases["records_ndltd"]}

    def test_cases(self) -> None:
        for case in self.cases["cases"]:
            pool = [self.records[r] for r in case["pool"]]
            values = case["values"]
            with self.subTest(case=case["case_id"]):
                for rid, want in case["explains"].items():
                    self.assertEqual(attribution.explains(values, self.records[rid]), frozenset(want), rid)
                p9 = attribution.attribute_values(values, pool)
                want = case["p9"]
                self.assertEqual(p9["cover"], want["cover"])
                self.assertEqual(p9["explained_count"], want["explained_count"])
                self.assertEqual(p9["tie_broken_by_position"], want["tie_broken_by_position"])
                self.assertEqual({e: p9["rankings"][e][0] for e in ELEMENTS}, want["top1"])
                if "unexplained" in want:
                    self.assertEqual(p9["unexplained"], want["unexplained"])
                if "rankings" in want:
                    self.assertEqual(p9["rankings"], want["rankings"])
                if "composite_indicator" in want:
                    x = h1a.composite_indicators({"c": p9["rankings"]}, {("c", e): case["gold"][e] for e in ELEMENTS}, ["c"])
                    self.assertEqual(x["c"], want["composite_indicator"])
                ej = attribution.equality_join_values(values, pool)
                want = case["equality_join"]
                self.assertEqual(ej["first_compatible"], want["first_compatible"])
                self.assertEqual(ej["fallback"], want["fallback"])
                if "top1" in want:
                    self.assertEqual({e: ej["rankings"][e][0] for e in ELEMENTS}, want["top1"])
                if "rankings" in want:
                    self.assertEqual(ej["rankings"], want["rankings"])

    def test_single_record_cover(self) -> None:
        case = next(c for c in self.cases["cases"] if c["case_id"] == "p9:single_record")
        got = attribution.attribute_values(case["values"], [self.records[r] for r in case["pool"]])
        self.assertEqual(len(got["cover"]), 1)

    def test_empty_pool_and_no_explanation(self) -> None:
        values = self.cases["cases"][0]["values"]
        empty = attribution.attribute_values(values, [])
        self.assertEqual(empty["rankings"], {e: [] for e in ELEMENTS})
        self.assertEqual(attribution.equality_join_values(values, [])["fallback"], True)

    def test_parser_rejection_raises(self) -> None:
        with self.assertRaises(attribution.NotParsed):
            attribution.parsed_values("李大華，2016，圖書服務，國立政治大學社會學系碩士論文。")


    def test_venue_dept_is_raw_remainder(self) -> None:
        #: the dept is the printed (unconverted) remainder after the school, so
        # normalize_dept's traditional degree suffixes apply and the record's own dept matches.
        rendered = "王小明（2020）。都市綠地與居民健康之研究〔未出版之碩士論文〕。國立成功大學電機工程學系碩士班。"
        values = attribution.parsed_values(rendered)
        self.assertEqual(values["dept"], "電機工程學系碩士班")
        self.assertEqual(values["venue"], "國立成功大學電機工程學系碩士班")
        record = {"record_id": "r1", "title_zh": "另一個題目之研究", "author": "陳某某", "year": 108,
                  "school": "國立成功大學", "dept": "電機工程學系"}
        self.assertIn("venue", attribution.explains(values, record))
        self.assertEqual(attribution._raw_remainder("國立成功大學", ""), "")


class BlindnessTest(unittest.TestCase):
    def test_module_never_reads_evaluator_fields(self) -> None:
        import ast

        tree = ast.parse(Path(attribution.__file__).read_text(encoding="utf-8"))
        skip = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node) is not None:
                skip.add(id(node.body[0].value))
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "FORBIDDEN_ITEM_KEYS" for t in node.targets):
                skip.update(id(n) for n in ast.walk(node.value))
        words = []
        for node in ast.walk(tree):
            if id(node) in skip:
                continue
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                words.append(node.value)
            elif isinstance(node, ast.Name):
                words.append(node.id)
            elif isinstance(node, ast.Attribute):
                words.append(node.attr)
            elif isinstance(node, ast.arg):
                words.append(node.arg)
        text = " ".join(words)
        for word in ("gold", "donor", "template_label", "work_of", "composite_id", "oracle"):
            self.assertNotIn(word, text, word)


if __name__ == "__main__":
    unittest.main()
