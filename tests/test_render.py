from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

from citelink import render
from citelink.parse import _V2_TW_CITY


FIXTURES = Path(__file__).parent / "fixtures"
STANDARD_STYLE = {"bracket": ["〔", "〕"], "calendar": "AD"}


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class RenderCasesTest(unittest.TestCase):
    def test_hand_cases(self) -> None:
        for case in _load("render_cases.json")["cases"]:
            with self.subTest(case=case["case_id"]):
                got = render.check_render(case["values"], case["rendered"])
                self.assertEqual(got["ok"], case["expect_ok"])
                self.assertEqual(got["reason"], case["expect_reason"])
                self.assertEqual(got["retry_useless"], case["expect_retry_useless"])

    def test_required_reasons_are_covered(self) -> None:
        reasons = {c["expect_reason"] for c in _load("render_cases.json")["cases"]}
        self.assertTrue({None, "format", "preserve_title", "preserve_author", "preserve_venue", "preserve_year", "residual", "parse_ok"} <= reasons)

    def test_fixture_rendered_strings_pass_and_recombine(self) -> None:
        fx = _load("fixture-h1a.json")
        for c in fx["composites"]:
            with self.subTest(composite=c["composite_id"]):
                self.assertEqual(render.check_render(c["values"], c["rendered"], c["degree"]),
                                 {"ok": True, "reason": None, "retry_useless": False})
                self.assertEqual(render.recombine(c["values"], STANDARD_STYLE, c["degree"]), c["rendered"])
                self.assertEqual(render.standard_form(c["values"], c["degree"]), c["rendered"])

    def test_recombination_styles_pass_checks(self) -> None:
        fx = _load("fixture-h1a.json")
        for style in ({"bracket": ["（", "）"], "calendar": "民"}, {"bracket": ["［", "］"], "calendar": "AD"}, {"bracket": ["[", "]"], "calendar": "民"}):
            for c in fx["composites"]:
                s = render.recombine(c["values"], style, c["degree"])
                with self.subTest(style=style, composite=c["composite_id"]):
                    self.assertTrue(render.check_render(c["values"], s, c["degree"])["ok"], s)
        self.assertIn("（民105）", render.recombine(fx["composites"][0]["values"], {"bracket": ["〔", "〕"], "calendar": "民"}, "碩士"))


class VocabularyTest(unittest.TestCase):
    def test_cities_match_parser_names(self) -> None:
        for city in render.TAIWAN_CITIES:
            self.assertIsNotNone(_V2_TW_CITY.fullmatch(city), city)
        self.assertEqual(len(render.TAIWAN_CITIES), 24 * 4)
        self.assertEqual(len(set(render.TAIWAN_CITIES)), 96)
        pattern = _V2_TW_CITY.pattern
        alternatives = pattern[pattern.index("(?:") + 3 : pattern.index(")[")].split("|")
        plain = {a for a in alternatives if "[" not in a}
        self.assertEqual(len(alternatives), 17)
        self.assertLessEqual(plain, set(render.TAIWAN_CITIES))
        self.assertEqual({a + b for a in "臺台" for b in "北中南東"} - set(render.TAIWAN_CITIES), set())

    def test_allowed_phrases(self) -> None:
        self.assertEqual(len(render.ALLOWED_PHRASES), 12)
        self.assertIn("未出版之碩士論文", render.ALLOWED_PHRASES)


class PromptTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _load("fixture-h1a.json")
        self.selection = dict(self.fx["composites"][0])

    def test_prompt_hash_stable(self) -> None:
        self.assertEqual(render.PROMPT_SHA256, hashlib.sha256(render.PROMPT_TEMPLATE.encode("utf-8")).hexdigest())
        self.assertEqual(render.PROMPT_SHA256, "e1b48937f0b976d4d40c7f1093557a45f014a85a84c3271e5860ea7cba7da2e5")  # pinned: any template edit changes it

    def test_fallback_line_always_present(self) -> None:
        for examples in ([], [{"idx": 3, "raw": "某人（2010）。某書。臺北市：某出版社。"}]):
            prompt = render.build_prompt(self.selection, examples)
            self.assertIn(render.FALLBACK_LINE, prompt)
            self.assertIn("- author: 李大華", prompt)
            self.assertIn("- institution: 國立政治大學社會學系", prompt)
        self.assertIn(render.NO_EXAMPLES, render.build_prompt(self.selection, []))
        self.assertIn("1. 某人（2010）", render.build_prompt(self.selection, [{"idx": 3, "raw": "某人（2010）。某書。臺北市：某出版社。"}]))

    def test_prompt_never_leaks_other_composites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = render.write_batches(self.fx["composites"], {}, tmp, batch_size=2)
            self.assertEqual([p.name for p in paths], ["batch-001.json", "batch-002.json", "batch-003.json"])
            others = {c["composite_id"]: c for c in self.fx["composites"]}
            for path in paths:
                batch = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(batch["prompt_sha256"], render.PROMPT_SHA256)
                for item in batch["items"]:
                    own = others[item["composite_id"]]["values"]
                    prompt = item["prompt"]
                    for cid, other in others.items():
                        if cid == item["composite_id"]:
                            continue
                        for field in ("title", "author"):
                            if other["values"][field] != own[field]:
                                self.assertNotIn(other["values"][field], prompt)
                    self.assertEqual(prompt, render.build_prompt(others[item["composite_id"]], []))
            with self.assertRaises(FileExistsError):
                render.write_batches(self.fx["composites"], {}, tmp, batch_size=2)

    def test_template_placeholders_only(self) -> None:
        fields = set(re.findall(r"\{(\w+)\}", render.PROMPT_TEMPLATE))
        self.assertEqual(fields, {"style_examples", "degree_word", "author", "year", "title", "school", "dept"})


class StyleTest(unittest.TestCase):
    ROWS = [
        {"idx": 0, "class": "en_other", "script": "latin", "raw": "Smith, J. (2010). A book."},
        {"idx": 1, "class": "zh_journal", "script": "cjk", "raw": "王某（2011）。某文。某期刊，1(2)，3-4。"},
        {"idx": 2, "class": "zh_thesis", "script": "cjk", "raw": "陳某（民100）。某題（未出版之碩士論文）。國立臺灣大學某系，臺北市。"},
        {"idx": 3, "class": "zh_other", "script": "cjk", "raw": "林某（2012）。某書。臺北市：某出版社。"},
        {"idx": 4, "class": "zh_thesis", "script": "cjk", "raw": "張某（2013）。某題〔未出版之碩士論文〕。國立政治大學某系。"},
        {"idx": 5, "class": "zh_thesis", "script": "cjk", "raw": "李某（民99）。某題（碩士論文）。國立成功大學某系。"},
    ]

    def test_style_examples_order(self) -> None:
        self.assertEqual([e["idx"] for e in render.style_examples(self.ROWS)], [2, 4, 5, 1, 3])
        self.assertEqual([e["idx"] for e in render.style_examples(self.ROWS, n=2)], [2, 4])

    def test_host_style(self) -> None:
        style = render.host_style(self.ROWS)
        self.assertEqual((style["bracket"], style["calendar"]), (["（", "）"], "民"))
        self.assertEqual(render.host_style(self.ROWS[:2])["bracket"], ["〔", "〕"])
        self.assertEqual(render.host_style(self.ROWS[:2])["calendar"], "AD")
        self.assertEqual(render.host_style(self.ROWS[4:5])["calendar"], "AD")

    def test_read_style_rows_refuses_cal_test(self) -> None:
        with self.assertRaises(PermissionError):
            render.read_style_rows("/nonexistent", "7003", allowed={"7003"}, forbidden={"7003"})
        with self.assertRaises(PermissionError):
            render.read_style_rows("/nonexistent", "4001", allowed=set(), forbidden=set())


class IngestTest(unittest.TestCase):
    def test_ingest_rerender_and_loss_report(self) -> None:
        fx = _load("fixture-h1a.json")
        comps = fx["composites"][:3]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (batch,) = render.write_batches(comps, {}, tmp / "b1")
            responses = [
                {"composite_id": comps[0]["composite_id"], "rendered": comps[0]["rendered"]},
                {"composite_id": comps[1]["composite_id"], "rendered": comps[1]["rendered"] + "https://x"},
                {"composite_id": "cmp:9999:1", "rendered": "x"},
            ]
            (tmp / "r1.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in responses) + "\nnot json\n", encoding="utf-8")
            first = render.ingest_batch(batch, tmp / "r1.jsonl", tmp / "render-log.jsonl", model_id="claude-test")
            self.assertEqual([(r["ok"], r["reason"]) for r in first], [(True, None), (False, "format"), (False, "format")])
            self.assertEqual(render.rerender_ids(first), sorted(c["composite_id"] for c in comps[1:]))
            (log,) = [json.loads(l) for l in (tmp / "render-log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual((log["model_id"], log["n_unexpected_ids"], log["n_malformed_lines"], log["n_ok"]), ("claude-test", 1, 1, 1))
            self.assertTrue(log["prompt_sha256_matches"])
            self.assertEqual(log["composite_ids"], [c["composite_id"] for c in comps])

            (batch2,) = render.write_batches(comps[1:], {}, tmp / "b2", attempt=2)
            self.assertEqual(batch2.name, "rerender-001.json")
            (tmp / "r2.jsonl").write_text(
                json.dumps({"composite_id": comps[1]["composite_id"], "rendered": comps[1]["rendered"]}, ensure_ascii=False) + "\n"
                + json.dumps({"composite_id": comps[2]["composite_id"], "rendered": "李（2016）。x"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            second = render.ingest_batch(batch2, tmp / "r2.jsonl", tmp / "render-log.jsonl")
            status = render.final_status(first + second)
            self.assertEqual({k: v["status"] for k, v in status.items()},
                             {comps[0]["composite_id"]: "accepted", comps[1]["composite_id"]: "accepted", comps[2]["composite_id"]: "discarded"})
            self.assertEqual(render.rerender_ids(first + second), [])
            records = []
            for c in comps:
                s = status[c["composite_id"]]
                records.append({"split": "dev", "collection": fx["hosts"][c["host_doc_id"]]["collection"], "host_year": fx["hosts"][c["host_doc_id"]]["year"],
                                "template": c["template"], **s})
            records.append({"split": "test", "collection": "5", "host_year": 2020, "template": "T1", "status": "discarded", "reason": "parse_ok", "retry_useless": True})
            report = render.loss_report(records)
            self.assertEqual((report["n"], report["accepted"], report["discarded"], report["retry_useless"], report["render_failures"]), (4, 2, 2, 1, 1))
            self.assertEqual(report["by_reason"]["parse_ok"]["retry_useless"], 1)
            self.assertEqual(report["by_split"]["dev"]["lost"], 1)
            self.assertEqual(set(report), {"n", "accepted", "discarded", "pending_rerender", "retry_useless", "render_failures",
                                           "by_split", "by_collection", "by_host_year", "by_template", "by_reason"})


if __name__ == "__main__":
    unittest.main()
