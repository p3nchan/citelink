"""Q3 toy tests: procedure runner, dev feasibility, freeze record (invented strings only)."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from citelink import custody, h2_procedure as hp
from citelink.h2_collect import _carried, _read_rows
from citelink.h2_score import COMPOSITE, NO_EVIDENCE, PASSED, UNPARSED
from citelink.ndltd import build_index

FIXTURES = Path(__file__).parent / "fixtures"
TOY = FIXTURES / "h2_procedure_toy"
CODE = Path(__file__).resolve().parents[1] / "citelink"
QA_TOY = ["d07", "d10", "d12", "d17", "d24", "d26", "d32", "d43", "d45", "d46"]


def _sm(covers: dict[str, dict[str, float]], ncl: str = "no_match") -> dict:
    """A support map with record_id -> {element: score}."""
    elements = {e: {"records": []} for e in ("title", "author", "year", "venue")}
    for rid, cover in covers.items():
        for e, sc in cover.items():
            elements[e]["records"].append({"record_id": rid, "score": sc})
    return {"channels": {"ndltd": "hit", "ncl": ncl}, "elements": elements}


def _composite(s_full: bool = True) -> dict:
    sm = _sm({"a": {"title": 1.0, "year": 1.0}, "b": {"author": 1.0, "venue": 1.0}})
    return {"composite_id": "c", "missing": False, "parse_ok": True, "s": 4.0, "support_map": sm}


def _strip(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        row = json.loads(line)
        if row["support_map"] is not None:
            row["support_map"].pop("meta")
        rows.append(row)
    return rows


class ToyRoot(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name) / "data"
        shutil.copytree(TOY / "extracted", root / "extracted")
        shutil.copytree(TOY / "snapshots", root / "snapshots")
        csv_dir = root / "ndltd-csv"
        csv_dir.mkdir()
        shutil.copy2(FIXTURES / "ndltd_mini.csv", csv_dir / "111ndltd.csv")
        build_index(csv_dir, root / "ndltd-index" / "ndltd.sqlite")
        cls.root = root
        cls.env = mock.patch.dict(os.environ, {"CITELINK_DATA": str(root)})
        cls.env.start()
        cls.splits = json.loads((TOY / "splits.json").read_text(encoding="utf-8"))
        cls.linker = hp.make_linker(root / "snapshots")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.stop()
        cls.tmp.cleanup()

    def _dev_items(self, docs):
        return hp.dev_rows(self.root, docs)[0]


class TestDocSets(ToyRoot):
    def test_qa_docs_deterministic_size_10(self):
        first = hp.qa_docs(self.splits)
        self.assertEqual(first, hp.qa_docs(self.splits))
        self.assertEqual(len(first), 10)
        self.assertEqual(sorted(first), QA_TOY)
        self.assertEqual(
            first, random.Random("7:genqa").sample(sorted(e["doc_id"] for e in self.splits["dev"]), 10)
        )
        non_qa = hp.non_qa_docs(self.splits)
        self.assertEqual(len(non_qa), 37)
        self.assertFalse(set(non_qa) & set(first))

    def test_dev_genuine_scores_37_docs_without_parse_failures(self):
        non_qa = hp.non_qa_docs(self.splits)
        expected = 0
        unparsed = 0
        for doc in non_qa:
            rows = _read_rows(self.root, doc)
            for row, fields in zip(rows, _carried(rows)):
                if row["class"] == "zh_thesis" and not row["doi"]:
                    expected += fields is not None
                    unparsed += fields is None
        self.assertGreater(unparsed, 0)                       # the toy has parse failures in the 37
        scores = hp.dev_genuine_scores(self.splits, self.root, self.linker)
        self.assertEqual(len(scores), expected)
        all_items, _ = hp.dev_rows(self.root, [e["doc_id"] for e in self.splits["dev"]])
        self.assertGreater(len(all_items), len(scores))      # QA docs add citations
        self.assertEqual(max(scores), 3.0)                   # look-alike in d03; the 4.0 string sits in QA doc d07
        self.assertEqual(sum(s > 0 for s in scores), 1)


class TestRunner(ToyRoot):
    def test_toy_verdicts(self):
        items = self._dev_items(["d01", "d03", "d07"])
        results = {r["id"]: r for r in hp.run_items(items, self.root, self.linker, None, None,
                                                    store=False, t=0.0)}
        self.assertEqual(results["dev:d01#001"]["verdict"], PASSED)
        self.assertEqual(results["dev:d01#002"]["verdict"], PASSED)      # NCL-only record
        self.assertEqual(results["dev:d01#002"]["band"], "pre_index")
        self.assertEqual(results["dev:d07#006"]["s"], 4.0)
        self.assertEqual(results["dev:d07#006"]["verdict"], COMPOSITE)
        self.assertEqual(results["dev:d01#002"]["channels"], {"ndltd": "no_match", "ncl": "hit"})
        for r in results.values():                                       # no snapshot miss on dev
            self.assertLessEqual(set(r["channels"].values()), {"hit", "no_match"})

    def test_order_seed_deterministic_permutation(self):
        items = self._dev_items(["d01", "d02", "d03", "d05"])
        ids = lambda seed: [r["id"] for r in hp.run_items(items, self.root, self.linker, None,
                                                          seed, store=False)]
        plain = ids(None)
        self.assertEqual(plain, sorted(plain))
        first, second = ids("7:queue"), ids("7:queue")
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), plain)
        self.assertNotEqual(first, plain)
        expected = sorted(plain)
        random.Random("7:queue").shuffle(expected)
        self.assertEqual(first, expected)

    def test_store_twice_byte_identical(self):
        items = self._dev_items(hp.non_qa_docs(self.splits))
        texts = []
        for name in ("a", "b"):
            out = self.root / "runs" / f"det-{name}" / "support.jsonl"
            list(hp.run_items(items, self.root, self.linker, out, "x", store=True))
            texts.append(_strip(out.read_text(encoding="utf-8")))
        self.assertEqual(len(texts[0]), len(items))
        self.assertEqual(
            [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in texts[0]],
            [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in texts[1]],
        )

    def test_store_false_writes_nothing(self):
        before = sorted(p for p in self.root.rglob("*"))
        out = list(hp.run_items(self._dev_items(["d01"]), self.root, self.linker, None, None,
                                store=False))
        self.assertTrue(out)
        self.assertEqual(before, sorted(p for p in self.root.rglob("*")))
        with self.assertRaises(hp.ProcedureError):
            hp.run_items(self._dev_items(["d01"]), self.root, self.linker,
                         self.root / "runs" / "x.jsonl", None, store=False)

    def test_dev_store_only_under_runs(self):
        with self.assertRaises(hp.ProcedureError):
            hp.run_items(self._dev_items(["d01"]), self.root, self.linker,
                         self.root / "elsewhere" / "support.jsonl", None, store=True)

    def test_holdout_needs_procedure_record(self):
        cal = [("cal", "cx1", 1)]
        test = [("test", "tx1", 1)]
        for items in (cal, test):
            with self.assertRaises(hp.ProcedureError):
                hp.run_items(items, self.root, self.linker, None, None, store=False)
            with self.assertRaises(hp.ProcedureError):
                hp.run_items(items, self.root, self.linker, None, None, store=False,
                             procedure_record_path=self.root / "absent.json")

    def test_cal_store_requires_g2c_and_corpus_runs(self):
        record = self.root / "procedure-record.json"
        record.write_text("{}\n", encoding="utf-8")
        cal = [("cal", "cx1", 1)]
        target = self.root / "h2-corpus" / "runs" / "cal-x" / "support.jsonl"
        with self.assertRaises(hp.ProcedureError):
            hp.run_items(cal, self.root, self.linker, target, None, store=True,
                         procedure_record_path=record)
        with self.assertRaises(hp.ProcedureError):
            hp.run_items(cal, self.root, self.linker, self.root / "runs" / "cal.jsonl", None,
                         store=True, g2c_registered=True, procedure_record_path=record)
        rows = list(hp.run_items(cal, self.root, self.linker, target, None, store=True,
                                 g2c_registered=True, procedure_record_path=record))
        self.assertEqual(rows[0]["verdict"], PASSED)
        self.assertTrue(target.is_file())
        # in-memory (queue path) needs no G2c
        self.assertEqual(len(list(hp.run_items(cal, self.root, self.linker, None, None,
                                               store=False, procedure_record_path=record))), 1)

    def test_test_store_only_inside_opened_package(self):
        record = self.root / "procedure-record.json"
        record.write_text("{}\n", encoding="utf-8")
        test = [("test", "tx1", 1)]
        with self.assertRaises(hp.ProcedureError):
            hp.run_items(test, self.root, self.linker, self.root / "pkg-closed" / "s.jsonl", None,
                         store=True, procedure_record_path=record)
        work = Path(self.tmp.name) / "seal"
        work.mkdir(exist_ok=True)
        (work / "manifest.json").write_text("{}\n", encoding="utf-8")
        tar = work / "h2.tar"
        digest = custody.seal([work / "manifest.json"], work, tar, "h2")
        registry = work / "registry.json"
        custody.register(registry, "h2", digest)
        checks = work / "abort.json"
        checks.write_text(json.dumps({k: True for k in custody.REQUIRED_CHECKS}), encoding="utf-8")
        dest = custody.unseal(tar, registry, "h2", work / "opened", checks)
        out = dest / "support.jsonl"
        rows = list(hp.run_items(test, self.root, self.linker, out, None, store=True,
                                 procedure_record_path=record))
        self.assertEqual(len(rows), 1)
        self.assertTrue(out.is_file())


class TestComposites(ToyRoot):
    def test_dev_composites_missing_snapshot_and_padding(self):
        results = hp.dev_composites(TOY / "dev-composites.json", self.linker)
        self.assertEqual(len(results), 100)
        by_id = {r["composite_id"]: r for r in results if not r["missing"]}
        self.assertEqual(by_id["cmp:d01:1"]["s"], 4.0)
        self.assertEqual(hp.verdict_at(by_id["cmp:d01:1"], 0.0), COMPOSITE)
        miss = by_id["cmp:d02:2"]
        self.assertEqual(miss["channels"]["ncl"], "error")
        self.assertEqual(hp.verdict_at(miss, 0.0), NO_EVIDENCE)
        self.assertFalse(hp.accused(miss, 0.0))
        self.assertEqual(hp.verdict_at(by_id["cmp:d03:1"], 0.0), UNPARSED)
        self.assertEqual(sum(r["missing"] for r in results), 97)
        feas = hp.feasibility([0.0] * 100, results)
        self.assertEqual(feas["recall"], {0.025: 0.01, 0.01: 0.01})
        self.assertEqual(feas["n_missing"], 97)
        self.assertEqual(feas["beta"], 0.025)

    def test_risk_coverage_curve(self):
        dev = list(hp.run_items(self._dev_items(["d01", "d03"]), self.root, self.linker, None,
                                None, store=False))
        comps = hp.dev_composites(TOY / "dev-composites.json", self.linker)
        curve = hp.risk_coverage_curve(dev, comps)
        self.assertEqual([p["t"] for p in curve], [0.0, 3.0, 4.0, math.inf])
        first = curve[0]
        self.assertAlmostEqual(first["dev_accusation_rate"], 1 / len(dev))
        self.assertEqual(first["composite_recall"], 0.01)
        self.assertEqual(curve[-1]["dev_accusation_rate"], 0.0)
        self.assertEqual(curve[-1]["composite_recall"], 0.0)


class TestFeasibility(unittest.TestCase):
    def test_spec_case_beta_one_percent(self):
        feas = hp.feasibility([0.0] * 99 + [3.9], [_composite() for _ in range(100)])
        self.assertEqual(feas["t_dev"], {0.025: 0.0, 0.01: 3.9})
        self.assertEqual(feas["recall"], {0.025: 1.0, 0.01: 1.0})
        self.assertEqual(feas["beta"], 0.01)
        self.assertEqual((feas["m_dev"], feas["n_composites"], feas["n_missing"]), (100, 100, 0))

    def test_dev_score_at_four_forces_two_and_half_percent(self):
        feas = hp.feasibility([0.0] * 99 + [4.0], [_composite() for _ in range(100)])
        self.assertEqual(feas["t_dev"][0.01], 4.0)
        self.assertEqual(feas["recall"][0.01], 0.0)
        self.assertEqual(feas["recall"][0.025], 1.0)
        self.assertEqual(feas["beta"], 0.025)

    def test_97_plus_3_missing_denominator_100(self):
        missing = {"composite_id": None, "missing": True, "parse_ok": False, "s": None,
                   "verdict": hp.MISSING, "support_map": None}
        feas = hp.feasibility([0.0] * 100, [_composite() for _ in range(97)] + [missing] * 3)
        self.assertEqual(feas["recall"], {0.025: 0.97, 0.01: 0.97})
        self.assertEqual(feas["n_missing"], 3)
        feas = hp.feasibility([0.0] * 100, [_composite() for _ in range(97)])
        self.assertEqual(feas["recall"][0.01], 0.97)
        self.assertEqual(feas["n_missing"], 3)
        with self.assertRaises(ValueError):
            hp.feasibility([0.0], [_composite() for _ in range(101)])


class TestRecord(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.code = Path(self.tmp.name) / "citelink"
        shutil.copytree(CODE, self.code, ignore=shutil.ignore_patterns("__pycache__"))
        self.feas = hp.feasibility([0.0] * 99 + [3.9], [_composite() for _ in range(100)])
        self.tool = custody.sha256_file(self.code / "annotate.py")

    def tearDown(self):
        self.tmp.cleanup()

    def _record(self):
        return hp.procedure_record(self.code, 0.01, self.feas, "c" * 64, self.tool,
                                   dev_composites_sha256="d" * 64, cal_mode="labeled")

    def test_record_changes_with_any_code_byte(self):
        base = self._record()
        self.assertIn("data/institutions.json", base["code_hashes"])
        self.assertEqual(base["linker_config"]["top_k"], 1_000_000)
        self.assertEqual(base["t_dev"], {"0.025": 0.0, "0.01": 3.9})
        for name in sorted(p.name for p in self.code.glob("*.py")):
            path = self.code / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            try:
                tool = custody.sha256_file(self.code / "annotate.py")
                changed = hp.procedure_record(self.code, 0.01, self.feas, "c" * 64, tool, cal_mode="labeled")
                self.assertNotEqual(changed["code_digest"], base["code_digest"], name)
            finally:
                path.write_bytes(original)
        self.assertEqual(self._record()["code_digest"], base["code_digest"])

    def test_record_guards(self):
        with self.assertRaises(ValueError):
            hp.procedure_record(self.code, 0.025, self.feas, "c" * 64, self.tool, cal_mode="labeled")   # not the rule's β
        with self.assertRaises(ValueError):
            hp.procedure_record(self.code, 0.01, self.feas, "c" * 64, "0" * 64, cal_mode="labeled")    # tool hash mismatch

    def test_record_cal_mode_rule(self):
        args = (self.code, 0.01, self.feas, "c" * 64, self.tool)
        with self.assertRaises(TypeError):
            hp.procedure_record(*args)                                       # no default mode
        for bad in (None, "other"):
            with self.assertRaises(ValueError):
                hp.procedure_record(*args, cal_mode=bad)
        self.assertEqual(hp.procedure_record(*args, cal_mode="all_genuine")["cal_mode"], "all_genuine")
        feas = dict(self.feas, beta=0.025)
        with self.assertRaisesRegex(ValueError, "beta = 0.01"):
            hp.procedure_record(self.code, 0.025, feas, "c" * 64, self.tool, cal_mode="all_genuine")
        with self.assertRaisesRegex(ValueError, "registers no cal_mode"):
            hp.registered_cal_mode({"beta": 0.01})

    def test_write_record_registers_once(self):
        record = self._record()
        out = Path(self.tmp.name) / "procedure-record.json"
        registry = Path(self.tmp.name) / "registry.json"
        digest = hp.write_record(record, out, registry)
        self.assertEqual(digest, custody.sha256_file(out))
        self.assertEqual(json.loads(registry.read_text())["h2-procedure"], digest)
        with self.assertRaises(FileExistsError):
            hp.write_record(record, out, registry)

    def test_infinite_threshold_serializes(self):
        feas = hp.feasibility([0.0] * 10, [_composite() for _ in range(100)])
        self.assertEqual(feas["t_dev"][0.01], math.inf)
        record = hp.procedure_record(self.code, feas["beta"], feas, "c" * 64, self.tool, cal_mode="labeled")
        self.assertEqual(record["t_dev"]["0.01"], "inf")
        hp.canonical_bytes(record)


if __name__ == "__main__":
    unittest.main()


class TestUnparsedEndoiReplay(unittest.TestCase):
    """an EN-DOI control whose parse fails is still replayed on its DOI."""

    def test_doi_only_replay_for_endoi_only(self):
        linker = mock.Mock()
        linker.link.return_value.to_dict.return_value = {
            "channels": {"doiorg": "hit", "openalex": "hit"}, "elements": {},
            "full_tuple": {"status": "witness"}}
        row = {"class": "en_doi", "doi": "10.9999/toy.1", "raw": "@@"}
        out = hp._evaluate("endoi:x#001", None, row, linker, math.inf, "endoi")
        self.assertEqual((out["parse_ok"], out["verdict"], out["s"]), (False, UNPARSED, None))
        self.assertEqual(out["support_map"]["full_tuple"]["status"], "witness")
        cit = linker.link.call_args.args[0]
        self.assertEqual((cit.doi, cit.source_type, cit.title), ("10.9999/toy.1", "en_doi", None))
        linker.link.reset_mock()
        for kind in ("test", "cal", "dev"):
            self.assertIsNone(hp._evaluate("x", None, row, linker, math.inf, kind)["support_map"])
        self.assertIsNone(hp._evaluate("x", None, dict(row, doi=None), linker, math.inf, "endoi")["support_map"])
        linker.link.assert_not_called()


class TestCheckCode(unittest.TestCase):
    """the frozen code inventory is enforced."""

    def test_check_code(self):
        record = hp.procedure_record(CODE, 0.01, {"beta": 0.01, "t_dev": {}, "recall": {}, "m_dev": 0,
                                                  "n_composites": 100, "n_missing": 0},
                                     "c" * 64, custody.sha256_file(CODE / "annotate.py"), cal_mode="labeled")
        hp.check_code(record)
        scope = record["check_scope"]
        for name in ("h2_cli.py", "linker.py", "parse.py", "adapters/ncl.py", "data/institutions.json"):
            self.assertIn(name, scope)
        for name in ("h1a_cli.py", "citetracer_adapter.py", "h1a.py"):
            self.assertNotIn(name, scope)
        unscoped = {k: v for k, v in record.items() if k != "check_scope"}
        for bad in (unscoped | {"code_digest": "0" * 64},
                    {k: v for k, v in record.items() if k != "code_hashes"}):
            with self.assertRaises(hp.ProcedureError):
                hp.check_code(bad)

    def _running(self, edited: str) -> dict:
        return dict(hp.code_hashes(CODE), **{edited: "0" * 64})

    def test_h1a_only_edit_does_not_block(self):
        record = self._record()
        for edited in ("h1a_cli.py", "citetracer_adapter.py", "brand_new_h1a_helper.py"):
            with self.subTest(edited), mock.patch.object(hp, "code_hashes", return_value=self._running(edited)):
                hp.check_code(record)
        # without a recorded scope every file counts
        unscoped = {k: v for k, v in record.items() if k != "check_scope"}
        with mock.patch.object(hp, "code_hashes", return_value=self._running("h1a_cli.py")):
            with self.assertRaises(hp.ProcedureError):
                hp.check_code(unscoped)

    def test_closure_edit_blocks(self):
        record = self._record()
        for edited in record["check_scope"]:
            with self.subTest(edited), mock.patch.object(hp, "code_hashes", return_value=self._running(edited)):
                with self.assertRaises(hp.ProcedureError):
                    hp.check_code(record)

    def _record(self) -> dict:
        return hp.procedure_record(CODE, 0.01, {"beta": 0.01, "t_dev": {}, "recall": {}, "m_dev": 0,
                                                "n_composites": 100, "n_missing": 0},
                                   "c" * 64, custody.sha256_file(CODE / "annotate.py"), cal_mode="labeled")
