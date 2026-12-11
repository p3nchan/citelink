"""Q5 toy tests: production caller and certificate harness (invented strings only)."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from citelink import custody, stats
from citelink import h2_certificate as hc
from citelink import h2_procedure as hp
from citelink.h2_collect import _carried, _read_rows
from citelink.h2_score import COMPOSITE, UNPARSED
from citelink.ndltd import build_index

FIXTURES = Path(__file__).parent / "fixtures"
TOY = FIXTURES / "h2_procedure_toy"
CODE = Path(__file__).resolve().parents[1] / "citelink"
HARNESS = {c["id"][:3]: c for c in json.loads(
    (FIXTURES / "fixture-h2.json").read_text(encoding="utf-8"))["harness_cases"]}
TOL = 1e-6


def _rows_from_counts(counts: dict) -> tuple[list[str], list[tuple[str, str]]]:
    rows = []
    for verdict in ("accuse", "passed", "warning"):
        for _ in range(counts[verdict]):
            rows.append((f"u{len(rows):04d}", verdict))
    return [i for i, _ in rows], rows


def _composite_result(cid: str = "c") -> dict:
    elements = {e: {"records": []} for e in ("title", "author", "year", "venue")}
    for rid, cover in {"a": {"title": 1.0, "year": 1.0}, "b": {"author": 1.0, "venue": 1.0}}.items():
        for e, sc in cover.items():
            elements[e]["records"].append({"record_id": rid, "score": sc})
    sm = {"channels": {"ndltd": "hit", "ncl": "no_match"}, "elements": elements}
    return {"composite_id": cid, "missing": False, "parse_ok": True, "s": 4.0, "support_map": sm}


def _toy_composites(present: int = 97) -> list[dict]:
    rows = [_composite_result(f"c{i:02d}") for i in range(present)]
    rows += [{"composite_id": None, "missing": True, "parse_ok": False, "s": None,
              "verdict": hp.MISSING, "support_map": None} for _ in range(100 - present)]
    return rows


def _feas(beta: float) -> dict:
    return {"m_dev": 10, "t_dev": {0.025: 3.0, 0.01: 3.0}, "recall": {0.025: 1.0, 0.01: 1.0},
            "beta": beta, "n_composites": 100, "n_missing": 0}


def _procedure(beta: float, composites: list[dict] | None = None, cal_mode: str = "labeled") -> dict:
    tool = custody.sha256_file(CODE / "annotate.py")
    if composites is None:
        return hp.procedure_record(CODE, beta, _feas(beta), "c" * 64, tool, cal_mode=cal_mode)
    feas = dict(_feas(beta), n_missing=sum(bool(r["missing"]) for r in composites))
    return hp.procedure_record(
        CODE, beta, feas, "c" * 64, tool, dev_composites_sha256="d" * 64,
        dev_composite_results_sha256=hc.composite_results_sha256(composites),
        dev_composite_ids=[r["composite_id"] for r in composites if not r["missing"]], cal_mode=cal_mode)


# --------------------------------------------------------------------------
# Fixture harness_cases H01–H13


class TestHarnessCases(unittest.TestCase):
    def test_h01_exact_cohort(self):
        c = HARNESS["H01"]
        d = hc.decide(c["registered_ids"], [tuple(r) for r in c["verdict_rows"]], 0.9, None)
        self.assertEqual((d["n"], d["x"], d["decisive"]), (5, 1, 4))

    def test_h02_h04_one_to_one_rejected(self):
        for key in ("H02", "H03", "H04"):
            c = HARNESS[key]
            with self.subTest(key), mock.patch.object(stats, "h2_decision") as spy:
                with self.assertRaises(hc.HarnessError) as ctx:
                    hc.decide(c["registered_ids"], [tuple(r) for r in c["verdict_rows"]], 0.9, None)
                self.assertEqual(str(ctx.exception), c["expected"]["reason"])
                spy.assert_not_called()                     # raised before any statistic

    def test_count_cases(self):
        for key in ("H05", "H09", "H10", "H11", "H12"):
            c = HARNESS[key]
            with self.subTest(key):
                ids, rows = _rows_from_counts(c["verdicts"])
                self.assertEqual(len(rows), c["n"])
                alpha = stats.alpha_rule(c["n"])
                d = hc.decide(ids, rows, c["dev_recall"], alpha)
                exp = c["expected"]
                self.assertEqual(d["alpha"], exp["alpha"])
                self.assertEqual(d["label"], exp["label"])
                for name in ("U", "L_cov"):
                    if name in exp:
                        self.assertAlmostEqual(d[name], exp[name], delta=TOL)

    def test_h06_genuine_with_error_accused_counts(self):
        c = HARNESS["H06"]
        ids = hc.genuine_ids(c["labels"], c["labels"])
        self.assertEqual(ids, c["expected"]["confirmed_genuine_ids"])
        d = hc.decide(ids, [(i, c["verdicts"][i]) for i in ids], 0.9, None)
        self.assertEqual((d["n"], d["x"]), (c["expected"]["n"], c["expected"]["x"]))

    def _splits(self, n_cal: int, n_test: int) -> dict:
        return {"seed": 7, "dev": [],
                "cal": [{"doc_id": f"c{i:03d}", "citations": [1]} for i in range(n_cal)],
                "test": [{"doc_id": f"t{i:03d}", "idx": 1} for i in range(n_test)]}

    def _all_genuine_labels(self, splits: dict) -> dict:
        return {hc.case_key(i): "genuine" for i in hc.cal_ids(splits) + hc.test_ids(splits)}

    def test_h07_n_below_93_descriptive(self):
        c = HARNESS["H07"]
        splits = self._splits(5, c["n"])
        cohort = hc.cohorts(self._all_genuine_labels(splits), splits, procedure_record=_procedure(0.01))
        self.assertEqual(cohort["n"], 92)
        rec = hc.descriptive_record(cohort)
        exp = c["expected"]
        self.assertEqual(rec["alpha"], exp["alpha"])
        self.assertEqual(rec["label"], exp["label"])
        self.assertEqual(rec["beta_applied"], exp["beta_applied"])
        self.assertEqual(rec["threshold_computed"], exp["threshold_computed"])
        self.assertEqual(stats.h2_decision(["passed"] * 92, 0.9)["label"], exp["label"])
        with self.assertRaises(ValueError):
            hc.g2c_record(cohort, "0" * 64)

    def test_h08_m_zero_descriptive(self):
        c = HARNESS["H08"]
        splits = self._splits(4, 100)
        labels = {hc.case_key(i): "genuine" for i in hc.test_ids(splits)}
        labels.update({hc.case_key(i): "unresolvable" for i in hc.cal_ids(splits)})
        cohort = hc.cohorts(labels, splits, procedure_record=_procedure(0.01))
        self.assertEqual(cohort["m"], c["m"])
        rec = hc.descriptive_record(cohort)
        self.assertEqual(rec["calibrated_run"], c["expected"]["calibrated_run"])
        self.assertEqual(rec["record"], c["expected"]["record"])
        self.assertEqual(cohort["excluded"]["cal"], {"unresolvable": 4})
        with self.assertRaises(ValueError):
            hc.threshold_record([], _procedure(0.01))

    def test_item_id_keyed_labels_refused(self):
        splits = self._splits(2, 2)
        with self.assertRaises(ValueError):
            hc.cohorts({hc.test_ids(splits)[0]: "genuine"}, splits, procedure_record=_procedure(0.01))

    def test_h13_registered_alpha_mismatch(self):
        c = HARNESS["H13"]
        ids, rows = _rows_from_counts({"accuse": 0, "passed": c["n"], "warning": 0})
        with self.assertRaises(ValueError) as ctx:
            hc.decide(ids, rows, 0.9, c["registered_alpha"])
        self.assertEqual(str(ctx.exception), c["expected"]["reason"])

    def test_labeled_mode_is_default_on_fixture_cases(self):
        for n_cal, n_test in ((5, 92), (4, 100), (3, 236)):
            splits = self._splits(n_cal, n_test)
            labels = self._all_genuine_labels(splits)
            labels[hc.case_key(hc.test_ids(splits)[0])] = "genuine_with_error(author)"
            labels[hc.case_key(hc.test_ids(splits)[1])] = "foreign_institution"
            labels[hc.case_key(hc.cal_ids(splits)[0])] = "not_a_thesis"
            cohort = hc.cohorts(labels, splits, procedure_record=_procedure(0.01))
            self.assertEqual((cohort["m"], cohort["n"]), (n_cal - 1, n_test - 1))
            self.assertEqual(cohort["alpha"], stats.alpha_rule(n_test - 1))
            self.assertEqual(cohort["cal_mode"], "labeled")


class TestPpvAndThreshold(unittest.TestCase):
    def test_ppv_none_when_denominator_zero(self):
        rows = hc.ppv_table(0, 100, stats.cp_upper(0, 100), 0.0)
        self.assertEqual(len(rows), 6)
        for row in rows:
            if row["fpr_source"] == "x/n":
                self.assertIsNone(row["ppv"])
            else:
                self.assertEqual(row["ppv"], 0.0)
        self.assertIsNone(hc.ppv_table(0, 0, 0.0, 0.5)[0]["ppv"])

    def test_ppv_values(self):
        rows = hc.ppv_table(5, 230, 0.045163, 0.9)
        row = rows[0]
        self.assertEqual((row["pi"], row["fpr_source"]), (0.01, "x/n"))
        expected = 0.01 * 0.9 / (0.01 * 0.9 + 0.99 * 5 / 230)
        self.assertAlmostEqual(row["ppv"], expected, delta=1e-12)

    def test_beta_005_rejected(self):
        proc = _procedure(0.01)
        rec = hc.threshold_record([{"s": 0.0}] * 99 + [{"s": 2.0}], proc)
        self.assertEqual(hc.check_threshold(rec, proc), 2.0)
        bad = dict(rec, beta=0.05)
        with self.assertRaises(ValueError):
            hc.check_threshold(bad, proc)
        with self.assertRaises(ValueError):
            hc.threshold_record([{"s": 0.0}], dict(proc, beta=0.05))
        other = dict(rec, beta=0.025)                          # registered value, wrong procedure β
        with self.assertRaises(ValueError):
            hc.check_threshold(other, proc)

    def test_threshold_record_fields(self):
        proc = _procedure(0.01)
        rec = hc.threshold_record([{"s": 0.0}] * 98 + [{"s": None}], proc)
        self.assertEqual((rec["m"], rec["n_unparsed"], rec["k"], rec["t"]), (98, 1, 99, "inf"))
        self.assertEqual(hc.check_threshold(rec, proc), math.inf)
        self.assertEqual(rec["cal_mode"], "labeled")
        self.assertEqual(rec["procedure_sha256"], hc.record_sha256(proc))

    def test_threshold_binds_registered_cal_mode(self):
        labeled, genuine = _procedure(0.01), _procedure(0.01, cal_mode="all_genuine")
        no_mode = {k: v for k, v in labeled.items() if k != "cal_mode"}
        cal = [{"s": 0.0}] * 99
        with self.assertRaisesRegex(ValueError, "differs from the registered procedure"):
            hc.threshold_record(cal, genuine)                            # library default "labeled"
        with self.assertRaisesRegex(ValueError, "registers no cal_mode"):
            hc.threshold_record(cal, no_mode)
        rec = hc.threshold_record(cal, labeled)
        mismatched = dict(rec, cal_mode="all_genuine", procedure_sha256=hc.record_sha256(genuine))
        self.assertEqual(hc.check_threshold(hc.threshold_record(cal, genuine, cal_mode="all_genuine"), genuine),
                         0.0)
        with self.assertRaisesRegex(ValueError, "differs from the registered procedure"):
            hc.check_threshold(dict(rec, procedure_sha256=hc.record_sha256(genuine)), genuine)
        with self.assertRaisesRegex(ValueError, "differs from the registered procedure"):
            hc.check_threshold({k: v for k, v in mismatched.items() if k != "cal_mode"}, genuine)
        with self.assertRaisesRegex(ValueError, "registers no cal_mode"):
            hc.check_threshold(dict(rec, procedure_sha256=hc.record_sha256(no_mode)), no_mode)

    def test_all_genuine_needs_beta_001(self):
        proc = _procedure(0.025)
        splits = {"seed": 7, "dev": [], "cal": [], "test": []}
        with self.assertRaises(ValueError):
            hc.threshold_record([{"s": 0.0}], proc, cal_mode="all_genuine")

    def test_cohorts_take_mode_from_procedure_only(self):
        splits = {"seed": 7, "dev": [], "cal": [], "test": []}
        with self.assertRaises(TypeError):
            hc.cohorts({}, splits)                                             # no procedure record
        with self.assertRaises(TypeError):
            hc.cohorts({}, splits, procedure_record=_procedure(0.01), cal_mode="labeled")  # no mode flag
        proc = _procedure(0.025)
        with self.assertRaisesRegex(ValueError, "registers no cal_mode"):
            hc.cohorts({}, splits, procedure_record={k: v for k, v in proc.items() if k != "cal_mode"})
        with self.assertRaisesRegex(ValueError, "beta = 0.01"):              # mode not allowed at its β
            hc.cohorts({}, splits, procedure_record=dict(proc, cal_mode="all_genuine"), data_root=Path("."))
        with self.assertRaisesRegex(ValueError, "must be one of"):
            hc.cohorts({}, splits, procedure_record=dict(proc, cal_mode="other"))
        self.assertEqual(hc.cohorts({}, splits, procedure_record=proc)["cal_mode"], "labeled")

    def test_en_witness_predicate(self):
        self.assertTrue(hc.en_witness({"full_tuple": {"status": "witness"}, "elements": {}}))
        for status in ("no_witness", "incomplete"):
            self.assertFalse(hc.en_witness({"full_tuple": {"status": status}}))
        self.assertFalse(hc.en_witness(None))

    def test_g2c_requires_complete_labels(self):
        # a pending test (or labeled-mode cal) label refuses G2c
        splits = {"seed": 7, "dev": [],
                  "cal": [{"doc_id": f"c{i:03d}", "citations": [1]} for i in range(3)],
                  "test": [{"doc_id": f"t{i:03d}", "idx": 1} for i in range(236)]}
        full = {hc.case_key(i): "genuine" for i in hc.cal_ids(splits) + hc.test_ids(splits)}
        hc.require_complete(hc.cohorts(full, splits, procedure_record=_procedure(0.01)))
        for missing in ("t235#001", "c002#001"):
            labels = dict(full)
            del labels[missing]
            cohort = hc.cohorts(labels, splits, procedure_record=_procedure(0.01))
            with self.subTest(missing), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(hc.HarnessError):
                    hc.g2c_record(cohort, "0" * 64)
                with self.assertRaises(hc.HarnessError):
                    hc.package_files(cohort, Path(tmp) / "labels.jsonl", Path(tmp) / "work")
        labels = dict(full)
        del labels["t235#001"]
        cohort = hc.cohorts(labels, splits, procedure_record=_procedure(0.01))
        self.assertEqual((cohort["n"], cohort["alpha"]), (235, 0.05))   # would freeze α = 5%, not 2%

    def test_dev_composite_binding(self):
        # recall-guard input bound to the frozen list and results hash
        good = _toy_composites()
        proc = _procedure(0.01, good)
        hc.check_dev_composites(good, proc)
        stale = [dict(r) for r in good]
        stale[0]["s"] = 3.5
        dup = [_composite_result("c00") for _ in range(97)] + good[97:]
        extra = good[:96] + [_composite_result("zz")] + good[97:]
        short = good[:96] + [good[97]] * 4
        cases = {"stale": stale, "duplicate": dup, "unexpected": extra, "missing": short,
                 "length": good[:99]}
        for name, rows in cases.items():
            with self.subTest(name), self.assertRaises(hc.HarnessError):
                hc.check_dev_composites(rows, proc)
        with self.assertRaises(hc.HarnessError):
            hc.check_dev_composites(good, _procedure(0.01))           # no binding in the record

    def test_abort_checks_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "abort.json"
            hc.abort_checks_template(path)
            self.assertEqual(json.loads(path.read_text()), {k: False for k in custody.REQUIRED_CHECKS})
            with self.assertRaises(FileExistsError):
                hc.abort_checks_template(path)

    def test_descriptive_tables(self):
        comp = _composite_result()
        draws = [
            {"id": "test:a#001", "doc_id": "a", "band": "index", "verdict": "Passed"},
            {"id": "test:b#001", "doc_id": "b", "band": "pre_index", "verdict": UNPARSED},
            {"id": "test:c#001", "doc_id": "c", "band": "index", "verdict": COMPOSITE},
        ]
        labels = {"a#001": "genuine", "b#001": "genuine_with_error(year)", "c#001": "unresolvable"}
        # the linker's witness (title 0.80, DOI equality) counts, H2 support does not
        witnessed = {"doc_id": "a", "support_map": {"channels": {}, "elements": {},
                                                    "full_tuple": {"status": "witness"}}}
        supported_no_witness = {"doc_id": "a", "support_map": {
            "channels": {}, "full_tuple": {"status": "no_witness"},
            "elements": {e: {"records": [{"record_id": "w", "score": 1.0}]}
                         for e in ("title", "author", "year")}}}
        endoi = [witnessed, supported_no_witness]
        tables = hc.descriptive_tables(draws, labels, endoi, [{"s": 0.0, "band": "index"}])
        self.assertEqual(tables["exclusion_funnel"],
                         {"genuine|index": 1, "genuine|pre_index": 1, "unresolvable|index": 1})
        self.assertEqual(tables["excluded_verdicts"], {f"unresolvable|{COMPOSITE}": 1})
        self.assertEqual(tables["verdicts_by_band"], {"index|Passed": 1, f"pre_index|{UNPARSED}": 1})
        cov = {r["doc_id"]: r for r in tables["endoi_coverage"]}
        self.assertEqual(cov["a"]["en_witness_rate"], 0.5)
        self.assertTrue(cov["a"]["zh_decisive"])
        self.assertTrue(cov["b"]["missing_controls"])
        self.assertFalse(cov["b"]["zh_decisive"])
        self.assertEqual(tables["endoi_missing_controls"], 2)


# --------------------------------------------------------------------------
# Toy end-to-end: cohorts → G2c → calibration → threshold → open once → certificate


class ToyCertificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        root = base / "data"
        shutil.copytree(TOY / "extracted", root / "extracted")
        shutil.copytree(TOY / "snapshots", root / "snapshots")
        csv_dir = root / "ndltd-csv"
        csv_dir.mkdir()
        shutil.copy2(FIXTURES / "ndltd_mini.csv", csv_dir / "111ndltd.csv")
        build_index(csv_dir, root / "ndltd-index" / "ndltd.sqlite")
        cls.env = mock.patch.dict(os.environ, {"CITELINK_DATA": str(root)})
        cls.env.start()
        cls.root, cls.base = root, base
        toy_splits = json.loads((TOY / "splits.json").read_text(encoding="utf-8"))
        cls.linker = hp.make_linker(root / "snapshots")

        # Source rows: parser-eligible rows of the 37 non-QA dev docs (max s = 3.0),
        # the 4.0 composite string of QA doc d07, and a ditto row that cannot carry alone.
        eligible = []
        for doc in hp.non_qa_docs(toy_splits):
            rows = _read_rows(root, doc)
            eligible += [r for r, f in zip(rows, _carried(rows))
                         if r["class"] == "zh_thesis" and not r["doi"] and f is not None
                         and _carried([r])[0] is not None]       # parses alone (no ditto carry)
        composite = next(r for r in _read_rows(root, "d07") if r["idx"] == 6)
        ditto = next(r for r in _read_rows(root, "d01") if r["idx"] == 3)

        def put(doc_id: str, row: dict) -> None:
            new = dict(row, doc_id=doc_id, idx=1)
            (root / "extracted" / f"{doc_id}.refs.jsonl").write_text(
                json.dumps(new, ensure_ascii=False) + "\n", encoding="utf-8")

        for i in range(100):
            put(f"k{i:03d}", eligible[i % len(eligible)])
        put("k100", ditto)
        cls.endoi_row = {"class": "en_doi", "doi": "10.9999/toy.1", "raw": "@@ unparseable @@"}                                    # parse-ineligible cal citation
        put("u000", composite)
        put("u001", ditto)
        for i in range(2, 100):
            put(f"u{i:03d}", eligible[(i * 7) % len(eligible)])
        with (root / "extracted" / "u006.refs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(cls.endoi_row, doc_id="u006", idx=2)) + "\n")
        cls.splits = {
            "seed": 7, "dev": toy_splits["dev"],
            "cal": [{"doc_id": f"k{i:03d}", "citations": [1]} for i in range(101)],
            "test": [{"doc_id": f"u{i:03d}", "idx": 1} for i in range(100)],
        }
        labels = {hp.item_id(("cal", f"k{i:03d}", 1)): "genuine" for i in range(100)}
        labels[hp.item_id(("cal", "k100", 1))] = "unresolvable"
        for i in range(100):
            labels[hp.item_id(("test", f"u{i:03d}", 1))] = "genuine"
        labels["test:u000#001"] = "genuine_with_error(author)"
        labels["test:u002#001"] = "unresolvable"
        labels["test:u003#001"] = "not_a_thesis"
        labels["test:u004#001"] = "foreign_institution"
        cls.labels_path = base / "labels.jsonl"
        rows = [{"op_id": f"op{n}", "case_id": hc.case_key(cid), "label": lab}
                for n, (cid, lab) in enumerate(sorted(labels.items()))]
        rows.append({"op_id": "op-x1", "case_id": "u005#001", "label": "not_a_thesis"})
        rows.append({"op_id": "op-x2", "case_id": "u005#001", "label": None})   # clear
        rows.append({"op_id": "op-x3", "case_id": "u005#001", "label": "genuine:venue_variant"})
        cls.labels_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

        cls.registry = base / "registry.json"
        cls.dev_composites = _toy_composites()
        cls.proc = _procedure(0.01, cls.dev_composites)
        cls.proc_path = root / "procedure-record.json"
        hp.write_record(cls.proc, cls.proc_path, cls.registry)
        cls.proc_hash = custody.sha256_file(cls.proc_path)
        cls.dev_composites = _toy_composites()                         # 97 + 3 missing → /100

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.stop()
        cls.tmp.cleanup()

    def test_full_path(self):
        labels = hc.final_labels(self.labels_path)
        self.assertEqual(labels["u005#001"], "genuine:venue_variant")
        cohort = hc.cohorts(labels, self.splits, procedure_record=self.proc)
        self.assertEqual((cohort["m"], cohort["n"], cohort["alpha"]), (100, 97, 0.05))
        self.assertIsNone(hc.descriptive_record(cohort))
        self.assertEqual(cohort["excluded"]["test"],
                         {"foreign_institution": 1, "not_a_thesis": 1, "unresolvable": 1})

        # G2c: seal the package, register it and the G2c record
        work = self.base / "pkg-work"
        files = hc.package_files(cohort, self.labels_path, work)
        tar = self.base / "h2.tar"
        custody.register(self.registry, "h2", custody.seal(files, work, tar, "h2"))
        g2c = hc.g2c_record(cohort, custody.sha256_file(tar))
        hc.register_g2c(g2c, self.base / "g2c-record.json", self.registry)

        # calibration (first stored cal support maps)
        out_dir = self.root / "h2-corpus" / "runs" / f"cal-{self.proc_hash}"
        kw = dict(registry_path=self.registry, procedure_record_path=self.proc_path)
        with self.assertRaises(hc.HarnessError):
            hc.calibration_run(cohort["cal_genuine_ids"], self.root, self.linker, g2c,
                               self.root / "h2-corpus" / "runs" / "cal-other", **kw)
        with self.assertRaises(hc.HarnessError):
            hc.calibration_run(cohort["cal_genuine_ids"], self.root, self.linker,
                               dict(g2c, n=96), out_dir, **kw)          # unregistered G2c record
        changed = dict(hp.code_hashes(CODE), **{"linker.py": "0" * 64})
        with mock.patch.object(hp, "code_hashes", return_value=changed):
            with self.assertRaises(hc.HarnessError):
                hc.calibration_run(cohort["cal_genuine_ids"], self.root, self.linker, g2c, out_dir, **kw)
        self.assertFalse(out_dir.exists())
        cal = hc.calibration_run(cohort["cal_genuine_ids"], self.root, self.linker, g2c, out_dir, **kw)
        self.assertTrue((out_dir / "support.jsonl").is_file())
        self.assertEqual(len(cal), 100)
        trec = hc.threshold_record(cal, self.proc)
        self.assertEqual((trec["beta"], trec["m"], trec["k"], trec["t"]), (0.01, 100, 100, 3.0))
        hc.register_threshold(trec, self.base / "threshold-record.json", self.registry)

        abort = self.base / "abort.json"
        hc.abort_checks_template(abort)
        abort.write_text(json.dumps({k: True for k in custody.REQUIRED_CHECKS}), encoding="utf-8")
        args = (tar, self.registry)
        rest = (abort, trec, self.proc, self.splits, self.root, self.dev_composites)
        kw = dict(procedure_record_path=self.proc_path, linker=self.linker)
        with self.assertRaises(ValueError):                    # β 0.05 refused before opening
            hc.certify(*args, self.base / "never", abort, dict(trec, beta=0.05), *rest[2:], **kw)
        self.assertFalse((self.base / "never").exists())
        with mock.patch.object(hp, "code_hashes", return_value=changed):
            with self.assertRaises(hc.HarnessError):
                hc.certify(*args, self.base / "never", *rest, **kw)
        dup = [_composite_result("c00") for _ in range(97)] + self.dev_composites[97:]
        with self.assertRaises(hc.HarnessError):
            hc.certify(*args, self.base / "never", *rest[:-1], dup, **kw)
        self.assertFalse((self.base / "never").exists())
        self.assertFalse(Path(str(tar) + ".unsealed.json").exists())
        cert = hc.certify(*args, self.base / "opened", *rest, **kw)
        print("\nToy dry-run certificate:\n" + json.dumps(
            {k: v for k, v in cert.items() if k != "threshold_record"}, indent=1, sort_keys=True))

        d = cert["decision"]
        self.assertEqual((cert["n"], cert["x"]), (97, 1))      # genuine_with_error(author) accused
        self.assertEqual(cert["verdict_counts"][COMPOSITE], 1)
        self.assertEqual(cert["verdict_counts"][UNPARSED], 1)  # unparsed unit stays in n
        self.assertAlmostEqual(d["U"], stats.cp_upper(1, 97), delta=1e-12)
        self.assertEqual(cert["recall_final"], 0.97)
        self.assertEqual(cert["recall_dev_freeze"], 1.0)
        self.assertEqual(d["alpha"], 0.05)
        self.assertTrue((self.base / "opened" / "support.jsonl").is_file())

        # open once: a second call fails on the custody marker
        with self.assertRaises(custody.CustodyError):
            hc.certify(*args, self.base / "opened-2", *rest, **kw)

        # descriptive tables from the stored test run
        draws = [json.loads(line) for line in
                 (self.base / "opened" / "support.jsonl").read_text(encoding="utf-8").splitlines()]
        sealed = hc.sealed_labels(self.base / "opened")
        self.assertEqual(sealed, labels)
        with self.assertRaises(hc.HarnessError):
            hc.sealed_labels(work)
        endoi_items = [("endoi", "u006", 2)]
        endoi = list(hp.run_items(endoi_items, self.root, self.linker, None, None, store=False,
                                  procedure_record_path=self.proc_path))
        self.assertEqual(endoi[0]["verdict"], UNPARSED)                  # replayed anyway
        self.assertIsNotNone(endoi[0]["support_map"])
        self.assertEqual(set(endoi[0]["channels"]), {"doiorg", "openalex"})
        tables = hc.descriptive_tables(draws, sealed, endoi, cal)
        self.assertEqual(tables["endoi_missing_controls"], 99)
        self.assertEqual(sum(tables["exclusion_funnel"].values()), 100)

    def test_all_genuine_mode(self):
        labels = hc.final_labels(self.labels_path)
        labeled = hc.cohorts(labels, self.splits, procedure_record=self.proc, data_root=self.root)
        self.assertEqual(labeled["cal_mode"], "labeled")                 # self.proc registers labeled
        proc = _procedure(0.01, self.dev_composites, cal_mode="all_genuine")
        cohort = hc.cohorts(labels, self.splits, procedure_record=proc, data_root=self.root)
        self.assertEqual(cohort["cal_mode"], "all_genuine")
        self.assertEqual(cohort["m"], 100)                     # 101 cal citations, 1 parse-ineligible
        self.assertEqual(cohort["excluded"]["cal"], {"parse_ineligible": 1})
        self.assertEqual(cohort["n"], labeled["n"])                       # test still labeled
        items = [hc.parse_item_id(i) for i in cohort["cal_genuine_ids"]]
        cal = list(hp.run_items(items, self.root, self.linker, None, None, store=False,
                                procedure_record_path=self.proc_path))
        trec = hc.threshold_record(cal, proc, cal_mode="all_genuine")
        self.assertEqual((trec["cal_mode"], trec["m"], trec["n_unparsed"]), ("all_genuine", 100, 0))
        self.assertEqual(hc.check_threshold(trec, proc), 3.0)


class QueueLabelsIntegration(unittest.TestCase):
    """Q4 queue → labels keyed by its case ids → cohorts (m, n)."""

    def test_queue_labels_to_cohorts(self):
        from citelink import annotate, h2_queue as hq
        from citelink.ndltd import NdltdIndex

        queue_toy = FIXTURES / "h2_queue_toy"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "data"
            shutil.copytree(queue_toy / "extracted", root / "extracted")
            snapshots = root / "h2-corpus" / "snapshots"
            shutil.copytree(TOY / "snapshots", snapshots)
            csv_dir = base / "ndltd-csv"
            csv_dir.mkdir()
            shutil.copy2(FIXTURES / "ndltd_mini.csv", csv_dir / "111ndltd.csv")
            build_index(csv_dir, base / "ndltd.sqlite")
            with mock.patch.dict(os.environ, {"CITELINK_DATA": str(root)}):
                splits = json.loads((queue_toy / "splits.json").read_text(encoding="utf-8"))
                linker = hp.make_linker(snapshots, ndltd_db=base / "ndltd.sqlite")
                registry, record = base / "registry.json", base / "procedure-record.json"
                hp.write_record(_procedure(0.01), record, registry)
                out = root / "h2-corpus" / "queue"
                count = hq.build(hq.confirmation_items(splits), root, linker, record, out,
                                 seed=splits["seed"], registry_path=registry,
                                 ndltd_index=NdltdIndex(base / "ndltd.sqlite"), snapshot_root=snapshots)
                self.assertEqual(count, 9)
                queue = annotate.load_queue(out / hq.QUEUE_NAME)
                plan = {"c01#001": "genuine", "c01#002": "genuine:venue_variant",
                        "c01#003": "genuine_with_error(year)", "c01#004": "unresolvable",
                        "c02#001": "genuine", "c02#002": "not_a_thesis",
                        "t01#002": "genuine_with_error(author)", "t02#001": "genuine",
                        "t03#001": "foreign_institution"}
                self.assertEqual({r["case_id"] for r in queue}, set(plan))
                labels_path = base / "labels.jsonl"
                labels_path.write_text("".join(
                    json.dumps({"op_id": f"op{n}", "case_id": r["case_id"],
                                "label": plan[r["case_id"]]}) + "\n"
                    for n, r in enumerate(queue)), encoding="utf-8")
                cohort = hc.cohorts(hc.final_labels(labels_path), splits, procedure_record=_procedure(0.01))
        self.assertEqual((cohort["m"], cohort["n"]), (4, 2))
        self.assertEqual(cohort["cal_genuine_ids"],
                         ["cal:c01#001", "cal:c01#002", "cal:c01#003", "cal:c02#001"])
        self.assertEqual(cohort["test_genuine_ids"], ["test:t01#002", "test:t02#001"])
        self.assertEqual(cohort["excluded"], {"cal": {"not_a_thesis": 1, "unresolvable": 1},
                                              "test": {"foreign_institution": 1}})


if __name__ == "__main__":
    unittest.main()
