from __future__ import annotations

import json
import random
import sqlite3
import unittest
from pathlib import Path

from citelink import entity


FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _works(rows, work_of) -> dict[str, list[dict]]:
    by_id = {row["record_id"]: row for row in rows}
    return {wid: [by_id[r] for r in ids] for wid, ids in entity.members(work_of).items()}


class FixtureH1aEntityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _load("fixture-h1a.json")

    def test_work_of_and_members(self) -> None:
        work_of = entity.resolve_ndltd(self.fx["records_ndltd"])
        self.assertEqual(work_of, self.fx["work_of"])
        got = entity.members(work_of)
        self.assertEqual(got, self.fx["members"])
        self.assertEqual(len(got), 12)
        self.assertEqual(work_of["ndltd:p01"], work_of["ndltd:p02"])

    def test_composite_works_match_resolver(self) -> None:
        work_of = entity.resolve_ndltd(self.fx["records_ndltd"])
        for composite in self.fx["composites"]:
            for element, rid in composite["donors"].items():
                self.assertEqual(composite["works"][element], work_of[rid])

    def test_stability_under_shuffle(self) -> None:
        rows = list(self.fx["records_ndltd"])
        expected = entity.resolve_ndltd(rows)
        for seed in range(5):
            random.Random(seed).shuffle(rows)
            self.assertEqual(entity.resolve_ndltd(rows), expected)

    def test_keys_computed_when_absent(self) -> None:
        rows = [
            {k: v for k, v in row.items() if not k.endswith("_key")}
            for row in self.fx["records_ndltd"]
        ]
        self.assertEqual(entity.resolve_ndltd(rows), self.fx["work_of"])

    def test_work_id(self) -> None:
        self.assertEqual(entity.work_id(["ndltd:p02", "ndltd:p01"]), "work:d7fd5e609973c5ed")
        self.assertEqual(entity.work_id(["ndltd:p01", "ndltd:p02"]), "work:d7fd5e609973c5ed")

    def test_remap_changes_works_and_leaves_donors(self) -> None:
        work_of = entity.resolve_ndltd(self.fx["records_ndltd"])
        new = dict(work_of)
        new["ndltd:p01"] = new["ndltd:p02"] = "work:merged"
        before = [dict(c) for c in self.fx["composites"]]
        out = entity.remap(self.fx["composites"], new)
        self.assertEqual([c["donors"] for c in out], [c["donors"] for c in before])
        self.assertEqual(out[0]["works"]["title"], "work:merged")
        self.assertEqual(out[0]["works"]["year"], "work:merged")
        self.assertEqual(out[0]["works"]["author"], work_of["ndltd:p03"])
        # input untouched
        self.assertEqual(self.fx["composites"][0]["works"]["title"], work_of["ndltd:p01"])
        self.assertEqual(entity.remap(self.fx["composites"], work_of), self.fx["composites"])


class EdgesEntityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _load("fixture-h1a-edges.json")
        self.er = self.fx["entity_resolution"]

    def test_ndltd_merge(self) -> None:
        work_of = entity.resolve_ndltd(self.fx["records_ndltd"])
        self.assertEqual(work_of, self.er["work_of_ndltd"])
        self.assertEqual(work_of["ndltd:e11"], work_of["ndltd:e12"])
        self.assertNotEqual(work_of["ndltd:e13"], work_of["ndltd:e14"])

    def test_ncl_attachment(self) -> None:
        rows = self.fx["records_ndltd"]
        work_of = entity.resolve_ndltd(rows)
        attached, ambiguous = entity.attach_ncl(self.fx["records_ncl"], _works(rows, work_of))
        expected = {rid: item["attached_to"] for rid, item in self.er["ncl_attachment"].items()}
        self.assertEqual(attached, expected)
        self.assertEqual(ambiguous, ["ncl:n06"])
        combined = {**work_of, **attached}
        self.assertEqual(entity.members(combined), self.er["members_after_attachment"])

    def test_attachment_order_independent(self) -> None:
        rows = self.fx["records_ndltd"]
        works = _works(rows, entity.resolve_ndltd(rows))
        records = list(self.fx["records_ncl"])
        expected = entity.attach_ncl(records, works)
        random.Random(3).shuffle(records)
        self.assertEqual(entity.attach_ncl(records, works), expected)

    def test_ncl_school_mismatch_does_not_attach(self) -> None:
        rows = self.fx["records_ndltd"]
        works = _works(rows, entity.resolve_ndltd(rows))
        record = dict(self.fx["records_ncl"][0], record_id="ncl:x", venue="國立政治大學圖書資訊學系")
        attached, ambiguous = entity.attach_ncl([record], works)
        self.assertEqual(attached, {"ncl:x": None})
        self.assertEqual(ambiguous, [])


class AuditTest(unittest.TestCase):
    def setUp(self) -> None:
        fx = _load("fixture-h1a-edges.json")
        self.rows = fx["records_ndltd"]
        self.ncl = fx["records_ncl"]
        self.work_of = entity.resolve_ndltd(self.rows)
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(
            "CREATE TABLE records(rid INTEGER PRIMARY KEY, record_id TEXT, title_zh TEXT);"
            "CREATE VIRTUAL TABLE titles_fts USING fts5(key, rid UNINDEXED, which UNINDEXED, tokenize='trigram');"
        )
        for rid, row in enumerate(self.rows, 1):
            self.db.execute("INSERT INTO records VALUES (?, ?, ?)", (rid, row["record_id"], row["title_zh"]))
            self.db.execute("INSERT INTO titles_fts VALUES (?, ?, 'zh')", (row["title_zh_key"], rid))

    def tearDown(self) -> None:
        self.db.close()

    def test_audit_sample_deterministic(self) -> None:
        ids = sorted(set(self.work_of.values()))
        a = entity.audit_sample(list(reversed(ids)), 12345, n=5)
        self.assertEqual(a, random.Random("12345:er").sample(ids, 5))
        self.assertEqual(len(entity.audit_sample(ids, 1, n=50)), len(ids))

    def test_missed_duplicates_never_merge(self) -> None:
        wid = self.work_of["ndltd:e03"]
        members = [r for r in self.rows if self.work_of[r["record_id"]] == wid]
        unattached = [n for n in self.ncl if n["record_id"] in {"ncl:n05", "ncl:n02", "ncl:n03", "ncl:n06"}]
        before = dict(self.work_of)
        out = entity.missed_duplicate_candidates(
            {"work_id": wid, "members": members}, self.db, unattached, work_of=self.work_of
        )
        self.assertEqual(self.work_of, before)
        neighbour_ids = [n["record_id"] for n in out["ndltd_neighbours"]]
        self.assertIn("ndltd:e05", neighbour_ids)  # same title, other work
        self.assertNotIn("ndltd:e03", neighbour_ids)
        self.assertLessEqual(len(neighbour_ids), 5)
        self.assertEqual([c["record_id"] for c in out["ncl_candidates"]], ["ncl:n05"])

    def test_audit_report(self) -> None:
        works = _works(self.rows, self.work_of)
        sample = sorted(works)[:3]
        report = entity.audit_report(sample, works, self.db, [], work_of=self.work_of)
        self.assertIn("# ER audit worksheet", report)
        self.assertIn("work_id,row_id,verdict", report)
        for wid in sample:
            self.assertIn(wid, report)


if __name__ == "__main__":
    unittest.main()
