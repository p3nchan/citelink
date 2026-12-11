from __future__ import annotations

import json
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path

from citelink import h1a_pool
from citelink.fieldeq import author_query, title_query
from citelink.h1a_pool import PoolIndex, build_pool_index, build_pool_index_from_rows, interleave, reference_ranking


FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _row(record_id: str, title: str, author: str = "甲乙", year: int = 110, school: str = "國立臺灣大學", dept: str = "圖書資訊學系") -> dict:
    return {"record_id": record_id, "title_zh": title, "author": author, "year": year, "school": school, "dept": dept}


class _IndexCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._n = 0

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def index(self, rows) -> PoolIndex:
        self._n += 1
        path = self.tmp / f"pool-{self._n}.sqlite"
        build_pool_index_from_rows(rows, path)
        idx = PoolIndex(path)
        self.addCleanup(idx.close)
        return idx


class FixtureRankingsTest(_IndexCase):
    def _check_fixture(self, fx: dict) -> None:
        rows = fx["records_ndltd"]
        idx = self.index(rows)
        composites = {c["composite_id"]: c for c in fx["composites"]}
        for cid, exp in fx["expected"]["bm25_rankings"].items():
            values = composites[cid]["values"]
            for field, query in (("title", title_query(values)), ("author", author_query(values))):
                want_ids = exp[f"{field}_ranking"]
                want_scores = exp[f"{field}_scores"]
                for engine, got in (
                    ("fts5", idx.ranking(query)),
                    ("reference", reference_ranking(rows, query, h1a_pool.DEPTH)),
                ):
                    with self.subTest(composite=cid, field=field, engine=engine):
                        self.assertEqual([rid for rid, _ in got], want_ids)
                        self.assertEqual(dict(got), want_scores)
            for token, df in {**exp["title_df"], **exp["author_df"]}.items():
                self.assertEqual(idx.df(token), df)
        for cid, want in fx["expected"]["pools"].items():
            k = composites[cid].get("pool_k", h1a_pool.K_DEFAULT)
            with self.subTest(composite=cid, engine="fts5-pool"):
                self.assertEqual(idx.pool(composites[cid]["values"], k=k), want)
            with self.subTest(composite=cid, engine="reference-pool"):
                self.assertEqual(h1a_pool.reference_pool(rows, composites[cid]["values"], k=k), want)

    def test_fixture_h1a(self) -> None:
        fx = _load("fixture-h1a.json")
        self.assertEqual(len(fx["expected"]["pools"]), 5)
        self._check_fixture(fx)

    def test_fixture_edges_including_k2_seam_and_empty_pool(self) -> None:
        fx = _load("fixture-h1a-edges.json")
        self.assertEqual(fx["expected"]["pools"]["edge:5003:1"], ["ndltd:e03", "ndltd:e10"])
        self.assertEqual(fx["expected"]["pools"]["edge:5003:2"], [])
        self._check_fixture(fx)


class RetrieverCasesTest(_IndexCase):
    def test_tie_beyond_depth(self) -> None:
        case = _load("fixture-h1a-edges.json")["retriever_cases"]["tie_beyond_depth"]
        rows = case["records"]
        self.assertEqual(len(rows), 45)
        self.assertEqual(rows[0]["record_id"], "ndltd:t44")  # inserted in reverse ID order
        query = title_query(case["query_values"])
        idx = self.index(rows)
        for got in (idx.ranking(query), reference_ranking(rows, query, h1a_pool.DEPTH)):
            self.assertEqual([rid for rid, _ in got], case["expect_title_ranking"])
            self.assertEqual(len({s for _, s in got}), 1)

    def test_accented_token(self) -> None:
        case = _load("fixture-h1a-edges.json")["retriever_cases"]["accented_token"]
        rows = case["records"]
        idx = self.index(rows)
        self.assertEqual(title_query(case["query_values"]), sorted(case["expect_title_query_tokens"]))
        self.assertEqual(idx.df("café"), case["expect_df_cafe_accented"])
        self.assertEqual(idx.df("cafe"), 1)
        for got in (idx.ranking(["cafe"]), reference_ranking(rows, ["cafe"], 40)):
            self.assertEqual([rid for rid, _ in got], ["ndltd:x02"])
        for got in (idx.ranking(["café"]), reference_ranking(rows, ["café"], 40)):
            self.assertEqual([rid for rid, _ in got], ["ndltd:x01"])

    def test_df_equal_n_gets_idf_floor(self) -> None:
        rows = [_row(f"ndltd:u{i}", f"共同{c}{c}", author=f"作者{c}") for i, c in enumerate("甲乙丙")]
        idx = self.index(rows)
        # 共同 is in all three documents; every document has the same length
        for got in (idx.ranking(["共同"]), reference_ranking(rows, ["共同"], 40)):
            self.assertEqual([rid for rid, _ in got], ["ndltd:u0", "ndltd:u1", "ndltd:u2"])
            # tf = 1, dl = avgdl -> score = idf * 2.2 / 2.2 = 1e-6
            for _, score in got:
                self.assertEqual(score, round(1e-6, 6))
        raw = idx.connection.execute(
            "SELECT -bm25(docs) FROM docs WHERE docs MATCH ?", ('"' + h1a_pool.hex_token("共同") + '"',)
        ).fetchall()
        for (value,) in raw:
            self.assertAlmostEqual(value, 1e-6, delta=1e-15)

    def test_rounded_zero_is_kept_and_ranked_last(self) -> None:
        # five documents all share 共同; one long document (dl > 3.5 x avgdl) matches only on it
        rows = [
            _row("ndltd:z1", "共同", author="稀有"),
            _row("ndltd:z2", "共同", author="其他"),
            _row("ndltd:z3", "共同", author="另外"),
            _row("ndltd:z4", "共同", author="再者"),
            {"record_id": "ndltd:z0", "title_zh": "共同 " + " ".join(f"w{i}" for i in range(80)), "author": "長文", "year": None, "school": None, "dept": None},
        ]
        idx = self.index(rows)
        lengths = {r["record_id"]: len(h1a_pool.record_tokens(r)) for r in rows}
        avgdl = sum(lengths.values()) / len(rows)
        self.assertGreater(lengths["ndltd:z0"], 3.5 * avgdl)
        norm = h1a_pool.K1 * (1 - h1a_pool.B + h1a_pool.B * lengths["ndltd:z0"] / avgdl)
        raw_long = 1e-6 * (h1a_pool.K1 + 1) / (1 + norm)
        self.assertLess(raw_long, 5e-7)
        self.assertEqual(round(raw_long, 6), 0.0)
        query = ["共同", "稀有"]
        fts = idx.ranking(query)
        ref = reference_ranking(rows, query, 40)
        self.assertEqual(fts, ref)
        self.assertEqual(fts[-1], ("ndltd:z0", 0.0))
        self.assertEqual({rid for rid, _ in fts}, {r["record_id"] for r in rows})
        self.assertEqual(fts[0][0], "ndltd:z1")
        raw = dict(
            idx.connection.execute(
                "SELECT record_id, -bm25(docs) FROM docs WHERE docs MATCH ?",
                (" OR ".join(f'"{h1a_pool.hex_token(t)}"' for t in query),),
            ).fetchall()
        )
        self.assertTrue(0 < raw["ndltd:z0"] < 5e-7)
        self.assertTrue(math.isclose(raw["ndltd:z0"], raw_long, rel_tol=1e-9))

    def test_empty_query(self) -> None:
        rows = [_row("ndltd:a1", "圖書服務")]
        idx = self.index(rows)
        self.assertEqual(idx.ranking([]), [])
        self.assertEqual(reference_ranking(rows, [], 40), [])
        self.assertEqual(idx.pool({"title": "", "author": ""}), [])


class InterleaveTest(unittest.TestCase):
    def test_unequal_lengths_and_duplicates(self) -> None:
        self.assertEqual(interleave(["a", "b", "c", "d"], ["x"], 20), ["a", "x", "b", "c", "d"])
        self.assertEqual(interleave(["a"], ["x", "y", "z"], 20), ["a", "x", "y", "z"])
        self.assertEqual(interleave(["a", "b", "c"], ["b", "a", "d"], 20), ["a", "b", "c", "d"])
        self.assertEqual(interleave(["a", "b", "c"], ["x", "y", "z"], 3), ["a", "x", "b"])
        self.assertEqual(interleave([], [], 20), [])
        self.assertEqual(interleave(["a"], ["a"], 20), ["a"])


class BuildFromSqliteTest(unittest.TestCase):
    def test_build_from_ndltd_shaped_sqlite(self) -> None:
        fx = _load("fixture-h1a.json")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ndltd.sqlite"
            con = sqlite3.connect(src)
            con.execute(
                "CREATE TABLE records(rid INTEGER PRIMARY KEY, record_id TEXT, title_zh TEXT, title_en TEXT,"
                " author TEXT, year INTEGER, school TEXT, dept TEXT)"
            )
            for rid, r in enumerate(fx["records_ndltd"], 101):
                con.execute(
                    "INSERT INTO records VALUES (?,?,?,?,?,?,?,?)",
                    (rid, r["record_id"], r["title_zh"], None, r["author"], r["year"], r["school"], r["dept"]),
                )
            con.commit()
            con.close()
            out = Path(tmp) / "h1a" / "pool-index.sqlite"
            info = build_pool_index(src, out)
            self.assertEqual(info["n_docs"], 13)
            self.assertEqual(info["n_tokens"], 117)
            self.assertEqual(len(info["sha256"]), 64)
            self.assertIn("sqlite_version", info)
            self.assertTrue(info["fts5_source_id"])
            with self.assertRaises(FileExistsError):
                build_pool_index(src, out)
            with PoolIndex(out) as idx:
                rowids = [r[0] for r in idx.connection.execute("SELECT rowid FROM docs ORDER BY rowid")]
                self.assertEqual(rowids, list(range(101, 114)))
                values = fx["composites"][0]["values"]
                self.assertEqual(idx.pool(values), fx["expected"]["pools"]["cmp:4001:1"])


if __name__ == "__main__":
    unittest.main()
