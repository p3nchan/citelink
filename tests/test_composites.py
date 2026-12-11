from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from citelink import composites
from citelink.composites import FilterIndex, backfill_plan, bucket, date_feasible, gates, host_order, select
from citelink.fieldeq import n_diffs


FIXTURES = Path(__file__).parent / "fixtures"
TOY = FIXTURES / "composites_toy"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _write_toy_sqlite(rows, path: Path) -> None:
    """A toy NDLTD index (the columns composites.load_rows reads) from fixture rows."""

    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE records(rid INTEGER PRIMARY KEY, record_id TEXT NOT NULL UNIQUE, title_zh TEXT, title_en TEXT,"
        " author TEXT, year INTEGER, school TEXT, dept TEXT, degree TEXT, title_zh_key TEXT, author_key TEXT, dept_key TEXT)"
    )
    for rid, row in enumerate(reversed(rows), 1):  # insertion order differs from record_id order
        connection.execute(
            "INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (rid, row["record_id"], row["title_zh"], None, row["author"], row["year"], row["school"], row["dept"],
             row["degree"], row["title_zh_key"], row["author_key"], row["dept_key"]),
        )
    connection.commit()
    connection.close()


class _Forced:
    """A stand-in RNG whose choice returns the named records in order (each must be in the list)."""

    def __init__(self, record_ids) -> None:
        self.queue = list(record_ids)

    def choice(self, seq):
        rid = self.queue.pop(0)
        for row in seq:
            if row["record_id"] == rid:
                return row
        raise AssertionError(f"{rid} is not in the host's candidate list")


def _host(fx, doc_id) -> dict:
    h = fx["hosts"][doc_id]
    return {"doc_id": doc_id, "collection": h["collection"], "year": h["year"]}


class ToyRootTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _load("fixture-h1a.json")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "ndltd.sqlite"
        _write_toy_sqlite(self.fx["records_ndltd"], self.db)
        self.fields = composites.load_host_fields(TOY / "host-fields.json")

    def test_eligible_rows_from_toy_sqlite(self) -> None:
        rows, stats = composites.eligible_rows(self.db)
        self.assertEqual([r["record_id"] for r in rows], sorted(r["record_id"] for r in self.fx["records_ndltd"]))
        self.assertEqual(stats["n_rows"], 13)
        self.assertEqual(stats["n_eligible"], 13)
        self.assertEqual(stats["n_unresolved_school_strings"], 0)

    def _inventory(self) -> dict:
        rows, _ = composites.eligible_rows(self.db)
        return composites.inventory_hosts(
            TOY, TOY / "splits.json", TOY / "ledger-ids.txt", TOY / "crawl" / "manifest.jsonl", self.fields, rows
        )

    def test_inventory_excludes_frame_and_ledger_and_counts_classes(self) -> None:
        hosts = self._inventory()
        docs = {d["doc_id"]: d for d in hosts["docs"]}
        self.assertEqual(sorted(docs), ["4001", "4002", "4003", "4004", "4005", "4006"])
        self.assertEqual(
            hosts["totals"],
            {
                "n_files": 10, "n_frame_excluded": 3, "n_ledger_excluded": 1, "n_outside_frame": 6,
                "n_ge5_cjk": 5, "n_named_collection": 4, "n_date_feasible": 3, "n_usable": 3,
            },
        )
        d = docs["4001"]
        self.assertEqual(d["by_class"], {"en_doi": 1, "en_other": 4, "zh_journal": 2, "zh_other": 1, "zh_thesis": 3})
        self.assertEqual((d["n_rows"], d["n_cjk"], d["n_zh_thesis_nodoi"]), (11, 6, 3))
        self.assertEqual(docs["4002"]["n_zh_thesis_nodoi"], 0)  # its zh_thesis row carries a DOI
        self.assertEqual((d["collection"], d["year"]), ("5", 2020))
        self.assertFalse(docs["4005"]["named_collection"])  # collection 148 not in the toy host-fields
        self.assertFalse(docs["4006"]["ge5_cjk"])
        self.assertEqual({k for k, v in docs.items() if v["usable"]}, {"4001", "4002", "4003"})
        self.assertTrue(all(v["bucket_fallback"] for k, v in docs.items() if v["named_collection"]))
        for doc in hosts["docs"]:
            self.assertNotIn("raw", json.dumps(doc))

    def test_hosts_dated_2015_or_earlier_are_infeasible(self) -> None:
        hosts = self._inventory()
        docs = {d["doc_id"]: d for d in hosts["docs"]}
        self.assertFalse(docs["4004"]["date_feasible"])
        self.assertEqual(hosts["infeasible_by_year"], {"2015": 1})
        rows, _ = composites.eligible_rows(self.db)
        self.assertFalse(date_feasible(bucket(rows, ["圖書"], 2015)[0]))  # 學年 {102, 103}
        self.assertTrue(date_feasible(bucket(rows, ["圖書"], 2016)[0]))   # 學年 {102, 103, 104}

    def test_cal_test_documents_are_never_opened(self) -> None:
        # 7002 (cal) and 7003 (test) hold non-JSON text: reading either would raise.
        self._inventory()
        with self.assertRaises(PermissionError):
            composites.assert_not_cal_test("7003", {"7002", "7003"})

    def test_host_order_deterministic(self) -> None:
        hosts = self._inventory()
        a = host_order(hosts, 12345, n_primary=2, n_reserve=1)
        b = host_order(hosts, 12345, n_primary=2, n_reserve=1)
        self.assertEqual(a, b)
        self.assertEqual(sorted(a["primary"] + a["reserve"] + a["unused"]), ["4001", "4002", "4003"])
        self.assertEqual((len(a["primary"]), len(a["reserve"]), len(a["unused"])), (2, 1, 0))
        self.assertEqual(a["n_usable"], 3)


class HostFieldsTest(unittest.TestCase):
    def test_plain_and_prefixed_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hf.json"
            path.write_text(json.dumps({"5": ["圖書"], "123456789/9": ["歷史"]}), encoding="utf-8")
            self.assertEqual(composites.load_host_fields(path), {"5": ["圖書"], "9": ["歷史"]})
        self.assertEqual(composites.collection_id("123456789/105"), "105")
        self.assertEqual(composites._keywords({"105": ["社會"]}, "123456789/105"), ["社會"])



class SelectionFixtureTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _load("fixture-h1a.json")
        self.rows = sorted(self.fx["records_ndltd"], key=lambda r: r["record_id"])
        self.by_id = {r["record_id"]: r for r in self.rows}
        self.work_of = self.fx["work_of"]
        self.fields = composites.load_host_fields(TOY / "host-fields.json")
        self.fi = FilterIndex(self.rows)

    def _run(self, hosts, slots, plan, used, max_attempts=composites.MAX_ATTEMPTS, split="test"):
        return select(
            [_host(self.fx, h) for h in hosts], split, self.rows, self.work_of, used, 0, slots, self.fields,
            filter_index=self.fi, rng_factory=lambda doc, slot: _Forced(plan[(doc, slot)]), max_attempts=max_attempts,
        )

    def test_forced_sequence_reproduces_accepted_composites(self) -> None:
        plan = {}
        for c in self.fx["composites"]:
            _, doc, slot = c["composite_id"].split(":")
            plan[(doc, int(slot))] = [c["donors"]["title"], c["donors"]["author"]]
        used: set[str] = set()
        got, controls, tallies = self._run(["4001", "4002"], 2, plan, used)
        more, _, _ = self._run(["4003"], [1], plan, used)
        got += more
        self.assertEqual(controls, [])
        self.assertEqual(tallies["n_accepted"], 4)
        want = {c["composite_id"]: c for c in self.fx["composites"]}
        self.assertEqual([s["composite_id"] for s in got], list(want))
        for s in got:
            w = want[s["composite_id"]]
            with self.subTest(composite=s["composite_id"]):
                self.assertEqual(s["values"], w["values"])
                self.assertEqual(s["donors"], w["donors"])
                self.assertEqual(s["works"], w["works"])
                self.assertEqual(s["template"], w["template"])
                self.assertEqual(s["degree"], w["degree"])
                self.assertEqual(s["attempts"], 1)
                self.assertTrue(s["bucket_fallback"])
                for rid in set(s["donors"].values()):
                    self.assertEqual(n_diffs(s["values"], self.by_id[rid]), 2)
        self.assertEqual(used, {w for c in self.fx["composites"] for w in c["works"].values()})

    def test_rejected_selections(self) -> None:
        for rej in self.fx["rejected_selections"]:
            slot = 1 if rej["template"] == "T1" else 2
            used = set(rej["used_works_before"])
            with self.subTest(rej=rej["selection_id"]):
                self.assertEqual(
                    composites.composite_values(self.by_id[rej["A"]], self.by_id[rej["B"]], rej["template"]), rej["values"]
                )
                got, controls, tallies = self._run(
                    [rej["host_doc_id"]], [slot], {(rej["host_doc_id"], slot): [rej["A"], rej["B"]]}, used, max_attempts=1
                )
                self.assertEqual(got, [])
                reasons = tallies["per_host"][rej["host_doc_id"]]["slots"][str(slot)]["reasons"]
                self.assertEqual(reasons, {rej["expect_reason"]: 1})
                self.assertEqual(used, set(rej["used_works_before"]))
                if rej["expect_reason"].startswith("single_work_error"):
                    self.assertEqual(len(controls), 1)
                    self.assertEqual(controls[0]["n_diffs"], 1)
                    self.assertEqual(len(controls[0]["differing_fields"]), 1)
                else:
                    self.assertEqual(controls, [])
        hosts = [r["host_doc_id"] for r in self.fx["rejected_selections"] if r["selection_id"] in ("rej:sameauthor", "rej:sametitle")]
        self.assertEqual(hosts, ["4001", "4002"])

    def test_every_donor_prints_no_later_than_its_host(self) -> None:
        pairs = [(c["host_doc_id"], list(c["donors"].values())) for c in self.fx["composites"]]
        pairs += [(r["host_doc_id"], [r["A"], r["B"]]) for r in self.fx["rejected_selections"]]
        for host, donors in pairs:
            year = self.fx["hosts"][host]["year"]
            for rid in donors:
                with self.subTest(host=host, donor=rid):
                    self.assertLessEqual(self.by_id[rid]["year"] + 1912, year)

    def test_title_donor_not_required_in_candidate_set(self) -> None:
        values = self.fx["composites"][0]["values"]  # cmp:4001:1
        cands = self.fi.candidates(values)
        self.assertNotIn("ndltd:p01", cands)
        self.assertIn("ndltd:p03", cands)
        self.assertIsNone(composites._filter_reason(values, self.by_id["ndltd:p01"], self.by_id["ndltd:p03"], self.fi))

    def test_date_inadmissible_example(self) -> None:
        ex = self.fx["date_inadmissible_example"]
        L_h, fallback = bucket(self.rows, composites._keywords(self.fields, "105"), ex["host_year"])
        ids = [r["record_id"] for r in L_h]
        self.assertTrue(fallback)
        self.assertEqual(ids, sorted(ids))
        for rid in (ex["record_id"], "ndltd:p11", "ndltd:p05"):
            self.assertNotIn(rid, ids)
        self.assertIn("ndltd:p07", ids)

    def test_used_works_prevent_reuse_across_splits(self) -> None:
        used: set[str] = set()
        dev, _, _ = self._run(["4001"], [1], {("4001", 1): ["ndltd:p01", "ndltd:p03"]}, used, split="dev")
        self.assertEqual(len(dev), 1)
        got, _, tallies = self._run(["4002"], [1], {("4002", 1): ["ndltd:p02", "ndltd:p10"]}, used, max_attempts=1)
        self.assertEqual(got, [])
        self.assertEqual(tallies["reasons"], {f"reuse_cap:{self.work_of['ndltd:p02']}": 1})

    def test_real_rng_path_is_seeded(self) -> None:
        run = lambda: select(
            [_host(self.fx, h) for h in ("4001", "4002", "4003")], "dev", self.rows, self.work_of, set(), 99, 2,
            self.fields, filter_index=self.fi, max_attempts=50,
        )
        a, b = run(), run()
        self.assertEqual(a, b)
        works = [w for s in a[0] for w in {s["works"]["title"], s["works"]["author"]}]
        self.assertEqual(len(works), len(set(works)))
        for s in a[0]:
            self.assertTrue(all(n_diffs(s["values"], self.by_id[r]) == 2 for r in set(s["donors"].values())))

    def test_parser_standard_form_rejected_and_slot_resamples(self) -> None:
        #: a donor pair whose standard fallback rendering is not recovered by the
        # frozen parser is rejected at selection (parser_standard_form) and the slot resamples.
        def row(rid, title, author, school, dept, year):
            return {"record_id": rid, "title_zh": title, "title_zh_key": composites.norm_key(title), "author": author,
                    "author_key": composites.norm_key(author), "year": year, "school": school, "dept": dept,
                    "dept_key": composites.norm_key(dept), "degree": "碩士"}

        extra = [
            row("ndltd:x01", "港口物流（2014）之效率評估", "林雨青", "國立成功大學", "交通管理科學系", 104),
            row("ndltd:x02", "山區步道遊憩承載量", "黃子晴", "國立中興大學", "森林學系", 102),
        ]
        rows = sorted(self.rows + extra, key=lambda r: r["record_id"])
        work_of = dict(self.work_of, **{"ndltd:x01": "work:x01", "ndltd:x02": "work:x02"})
        bad = composites.composite_values(extra[0], extra[1], "T1")
        self.assertFalse(composites.parser_recovers(bad, "碩士"))
        good = self.fx["composites"][0]  # cmp:4001:1
        self.assertTrue(composites.parser_recovers(good["values"], good["degree"]))
        plan = ["ndltd:x01", "ndltd:x02", good["donors"]["title"], good["donors"]["author"]]
        used: set[str] = set()
        got, controls, tallies = select(
            [_host(self.fx, "4001")], "test", rows, work_of, used, 0, [1], self.fields,
            filter_index=FilterIndex(rows), rng_factory=lambda doc, slot: _Forced(plan),
        )
        self.assertEqual(controls, [])
        self.assertEqual(tallies["reasons"], {"parser_standard_form": 1})
        self.assertEqual(tallies["reason_classes"], {"parser_standard_form": 1})
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["attempts"], 2)
        self.assertEqual(got[0]["values"], good["values"])
        self.assertNotIn("work:x01", used)
        self.assertNotIn("work:x02", used)
        got, _, tallies = select(
            [_host(self.fx, "4001")], "test", rows, work_of, set(), 0, [1], self.fields,
            filter_index=FilterIndex(rows), rng_factory=lambda doc, slot: _Forced(plan[:2]), max_attempts=1,
        )
        self.assertEqual(got, [])
        self.assertEqual(tallies["n_unfilled"], 1)


class FilterCasesTest(unittest.TestCase):
    def test_rank61_found_without_title_search(self) -> None:
        cases = _load("fixture-h1a-edges.json")["filter_cases"]
        for case in cases[:2]:
            row = case["row"]
            fi = FilterIndex([row])
            with self.subTest(expect=case["expect_n_diffs"]):
                self.assertIn(row["record_id"], fi.candidates(case["values"]))
                self.assertEqual(fi.matches(case["values"]), [(row["record_id"], case["expect_n_diffs"])])
        # the rank-61 row shares neither the author nor the title key: only the (school_id, 學年) cell finds it
        case = cases[1]
        self.assertNotIn(case["row"]["record_id"], FilterIndex([case["row"]]).by_author.get("另人", []))

    def test_bucket_without_fallback(self) -> None:
        rows = [
            {"record_id": f"ndltd:x{i:04d}", "year": 104, "dept": "圖書資訊學系" if i < 600 else "化學系", "dept_key": None}
            for i in range(700)
        ]
        L_h, fallback = bucket(rows, ["圖書"], 2020)
        self.assertFalse(fallback)
        self.assertEqual(len(L_h), 600)
        L_h, fallback = bucket(rows[:450] + rows[600:], ["圖書"], 2020)
        self.assertTrue(fallback)
        self.assertEqual(len(L_h), 550)


class BackfillTest(unittest.TestCase):
    RESERVE = [f"r{i:02d}" for i in range(40)]

    def _simulate(self, start, yields, losses=lambda round_no: 0):
        accepted, consumed, rounds = start, [], 0
        while True:
            plan = backfill_plan(accepted, self.RESERVE, consumed)
            if not plan:
                break
            rounds += 1
            for host in plan:
                consumed.append(host)
                accepted += yields(host)
            accepted -= losses(rounds)
        return accepted, consumed, rounds

    def test_one_slot_losses(self) -> None:
        start = 110 * 2 + 70 * 1
        self.assertEqual(start, 290)
        accepted, consumed, _ = self._simulate(start, lambda h: 2)
        self.assertEqual((accepted, len(consumed)), (360, 35))
        accepted, consumed, rounds = self._simulate(start, lambda h: 1 + int(h[1:]) % 2)
        self.assertEqual(consumed, self.RESERVE[: len(consumed)])
        self.assertTrue(accepted >= 360 or len(consumed) == 40)
        self.assertLessEqual(accepted, 361)
        self.assertGreater(rounds, 1)

    def test_post_ncl_losses(self) -> None:
        accepted, consumed, rounds = self._simulate(290, lambda h: 2, losses=lambda r: 3 if r == 1 else 0)
        self.assertEqual((accepted, rounds), (361, 2))  # 290 + 70 - 3 = 357 -> two more hosts
        self.assertEqual(consumed, self.RESERVE[:37])

    def test_reserve_exhaustion(self) -> None:
        accepted, consumed, _ = self._simulate(290, lambda h: 0)
        self.assertEqual((accepted, consumed), (290, self.RESERVE))

    def test_overshoot_at_most_one(self) -> None:
        for start in range(300, 361):
            accepted, _, _ = self._simulate(start, lambda h: 2)
            self.assertIn(accepted - 360, (0, 1))
        self.assertEqual(backfill_plan(360, self.RESERVE, []), [])
        self.assertEqual(backfill_plan(359, self.RESERVE, []), ["r00"])


class GatesTest(unittest.TestCase):
    @staticmethod
    def _case(n_composites, n_primary_hosts, per_host=2):
        comps = [{"composite_id": f"c{i}"} for i in range(n_composites)]
        component = {f"c{i}": f"h:{i // per_host}" for i in range(n_composites)}
        mask = [(f"c{per_host * h}", e) for h in range(n_primary_hosts) for e in composites.ELEMENTS]
        return comps, mask, component

    def test_gates_independent(self) -> None:
        g = gates(*self._case(300, 149))
        self.assertEqual((g["n_composites"], g["n_primary_components"], g["gate_300"], g["gate_150"]), (300, 149, True, False))
        g = gates(*self._case(298, 200, per_host=1))
        self.assertEqual((g["gate_300"], g["gate_150"]), (False, True))
        comps, mask, component = self._case(300, 150)
        g = gates(comps, mask[:-1], {"component_of_composite": component})  # one element short
        self.assertEqual((g["n_primary_components"], g["gate_150"]), (149, False))


if __name__ == "__main__":
    unittest.main()
