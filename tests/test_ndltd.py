from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from citelink.ndltd import Candidate, IndexUnavailable, NdltdIndex, build_index, fetch_csvs
from citelink.normalize import NORMALIZATION_VERSION, sim


FIXTURES = Path(__file__).parent / "fixtures"


class NdltdIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.csv_dir = self.root / "ndltd-csv"
        self.csv_dir.mkdir()
        shutil.copy2(FIXTURES / "ndltd_mini.csv", self.csv_dir / "111ndltd.csv")
        self.db_path = self.root / "ndltd-index" / "ndltd.sqlite"
        self.report = build_index(self.csv_dir, self.db_path)
        self.index = NdltdIndex(self.db_path)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_fixture_has_exactly_thirty_data_rows(self) -> None:
        with (FIXTURES / "ndltd_mini.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(len(rows) - 1, 30)

    def test_build_report_and_rejects_match_fixture(self) -> None:
        file_report = self.report["files"][0]
        self.assertEqual(file_report["rows_read"], 30)
        self.assertEqual(file_report["rows_inserted"], 28)
        self.assertEqual(file_report["rows_rejected"], 2)
        self.assertEqual(file_report["empty_title_zh"], 1)
        self.assertEqual(file_report["empty_author"], 1)
        self.assertEqual(file_report["multi_advisor"], 1)
        rejects = [
            json.loads(line)
            for line in (self.db_path.parent / "rejects.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual([item["reason"] for item in rejects], ["ncols!=9", "dup_record_id"])
        self.assertEqual(self.report["totals"]["rows_rejected"], 2)

    def test_build_accepts_the_legacy_title_header(self) -> None:
        legacy_dir = self.root / "legacy-csv"
        legacy_dir.mkdir()
        legacy_csv = legacy_dir / "111ndltd.csv"
        contents = (FIXTURES / "ndltd_mini.csv").read_text(encoding="utf-8-sig")
        legacy_csv.write_text(
            contents.replace("論文名稱(中文)", "論文名稱", 1), encoding="utf-8"
        )

        report = build_index(legacy_dir, self.root / "legacy-index" / "ndltd.sqlite")

        self.assertEqual(report["totals"]["rows_inserted"], 28)

    def test_schema_and_meta_are_present(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
                )
            }
            indexes = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index'"
                )
            }
            meta = dict(connection.execute("SELECT k, v FROM meta"))
        self.assertIn("records", tables)
        self.assertIn("titles_fts", tables)
        self.assertIn("meta", tables)
        self.assertTrue(
            {
                "ix_records_author_key",
                "ix_records_title_zh_key",
                "ix_records_title_en_key",
            }.issubset(indexes)
        )
        self.assertEqual(meta["normalization_version"], NORMALIZATION_VERSION)
        self.assertEqual(meta["n_records"], "28")
        synthesized_manifest = json.loads(meta["csv_manifest"])
        self.assertIsNone(synthesized_manifest["files"][0]["http_status"])

    def test_missing_index_raises_index_unavailable(self) -> None:
        with self.assertRaises(IndexUnavailable):
            NdltdIndex(self.root / "does-not-exist.sqlite")

    def test_valid_database_without_meta_raises_index_unavailable(self) -> None:
        empty_db = self.root / "empty.sqlite"
        sqlite3.connect(empty_db).close()
        with self.assertRaises(IndexUnavailable):
            NdltdIndex(empty_db)

    def test_stale_or_missing_normalization_version_requires_rebuild(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "UPDATE meta SET v = '0' WHERE k = 'normalization_version'"
            )
        with self.assertRaisesRegex(IndexUnavailable, "rebuild"):
            NdltdIndex(self.db_path)
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("DELETE FROM meta WHERE k = 'normalization_version'")
        with self.assertRaisesRegex(IndexUnavailable, "rebuild"):
            NdltdIndex(self.db_path)

    def test_corrupted_database_lookup_returns_error(self) -> None:
        corrupt = self.root / "corrupt.sqlite"
        corrupt.write_bytes(b"not a sqlite database")
        index = NdltdIndex(corrupt)
        result = index.lookup(title="任意論文題名")
        self.assertEqual(result.status, "error")
        self.assertIsNotNone(result.error)
        self.assertEqual(result.candidates, [])

    def test_traditional_query_matches_simplified_variant(self) -> None:
        result = self.index.lookup(title="虚构纸桥模型的色彩排序方法研究")
        self.assertEqual(result.status, "hit")
        self.assertEqual(result.candidates[0].record.record_id, "ndltd:tw0001")
        self.assertEqual(result.candidates[0].title_score, 1.0)

    def test_short_title_uses_exact_key_path(self) -> None:
        result = self.index.lookup(title="短題")
        self.assertEqual(result.status, "hit")
        self.assertEqual(result.candidates[0].record.record_id, "ndltd:ss0028")

    def test_author_search_returns_every_match_deterministically(self) -> None:
        candidates = self.index.search(author="共同作者")
        self.assertEqual(
            [candidate.record.record_id for candidate in candidates],
            ["ndltd:cm0003", "ndltd:cm0010", "ndltd:cm0015"],
        )
        separated = self.index.search(author="不存在、共同作者")
        self.assertEqual(
            [candidate.record.record_id for candidate in separated],
            ["ndltd:cm0003", "ndltd:cm0010", "ndltd:cm0015"],
        )

    def test_exact_point_eighty_five_decision_boundary(self) -> None:
        query = "abcdefghijklmnopqrXYZ"
        self.assertEqual(sim(query, "abcdefghijklmnopqrstu"), 0.85)
        title_only = self.index.lookup(title=query)
        supported = self.index.lookup(title=query, author="邊界作者")
        self.assertEqual(title_only.candidates[0].title_score, 0.85)
        self.assertEqual(title_only.candidates[0].decision, "below")
        self.assertEqual(title_only.status, "no_match")
        self.assertEqual(supported.candidates[0].title_score, 0.85)
        self.assertEqual(supported.candidates[0].author_score, 1.0)
        self.assertEqual(supported.candidates[0].decision, "hit")
        self.assertEqual(supported.status, "hit")

    def test_normalized_key_scoring_preserves_containment(self) -> None:
        result = self.index.lookup(title="虛構紙橋模型的色彩排序")
        self.assertEqual(result.status, "hit")
        self.assertEqual(result.candidates[0].record.record_id, "ndltd:tw0001")
        self.assertEqual(result.candidates[0].title_score, 0.95)

    def test_search_logs_and_returns_empty_for_malformed_row_data(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "UPDATE records SET title_zh_key = ? WHERE record_id = 'ndltd:tw0001'",
                (sqlite3.Binary(b"\xff"),),
            )
        with self.assertLogs("citelink.ndltd", level="ERROR"):
            candidates = self.index.search(title="虚构纸桥模型的色彩排序方法研究")
        self.assertEqual(candidates, [])

    def test_author_year_lookup_requires_a_unique_match(self) -> None:
        unique = self.index.lookup(author="共同作者", year=2020)
        ambiguous = self.index.lookup(author="共同作者", year=2022)
        self.assertEqual(unique.status, "hit")
        self.assertEqual(unique.candidates[0].record.record_id, "ndltd:cm0010")
        self.assertEqual(ambiguous.status, "no_match")

    def test_get_stats_and_json_shape(self) -> None:
        record = self.index.get("ndltd:ml0004")
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record.advisor, "指導乙乙\n指導丙丙")
        self.assertEqual(record.ad_years(), (2020, 2021))
        self.assertIsNone(self.index.get("ndltd:absent"))
        self.assertEqual(self.index.stats()["n_records"], 28)
        result = self.index.lookup(title="短題").to_dict()
        self.assertEqual(
            list(result),
            [
                "status",
                "query",
                "query_keys",
                "thresholds",
                "candidates",
                "n_candidates_scanned",
                "elapsed_ms",
                "error",
            ],
        )
        self.assertEqual(result["candidates"][0]["record_id"], "ndltd:ss0028")

    def test_rebuild_is_atomic_and_keeps_record_count(self) -> None:
        before = self.index.stats()["n_records"]
        report = build_index(self.csv_dir, self.db_path)
        after = NdltdIndex(self.db_path).stats()["n_records"]
        self.assertEqual(before, after)
        self.assertEqual(report["totals"]["rows_inserted"], before)
        self.assertFalse(Path(f"{self.db_path}.tmp").exists())

    def test_interrupted_build_cleans_created_temporary_artifacts(self) -> None:
        temporary_db = Path(f"{self.db_path}.tmp")
        temporary_artifacts = (
            temporary_db,
            Path(f"{temporary_db}-journal"),
            Path(f"{temporary_db}-wal"),
            Path(f"{temporary_db}-shm"),
            self.db_path.parent / "build-report.json.tmp",
            self.db_path.parent / "rejects.jsonl.tmp",
        )
        real_replace = os.replace

        def interrupt_database_publish(source: object, destination: object) -> None:
            if Path(source) == temporary_db:
                raise KeyboardInterrupt
            real_replace(source, destination)

        with mock.patch("citelink.ndltd.os.replace", side_effect=interrupt_database_publish):
            with self.assertRaises(KeyboardInterrupt):
                build_index(self.csv_dir, self.db_path)

        self.assertTrue(all(not path.exists() for path in temporary_artifacts))
        report = build_index(self.csv_dir, self.db_path)
        self.assertEqual(report["totals"]["rows_inserted"], 28)

    def test_lookup_status_considers_a_hit_beyond_top_k(self) -> None:
        below_record = self.index.get("ndltd:tw0001")
        hit_record = self.index.get("ndltd:bd0002")
        assert below_record is not None
        assert hit_record is not None
        ranked = [
            Candidate(
                record=below_record,
                score=0.89,
                title_score=0.89,
                author_score=0.0,
                year_score=None,
                school_score=None,
                title_field="zh",
                decision="below",
            ),
            Candidate(
                record=hit_record,
                score=0.88,
                title_score=0.85,
                author_score=1.0,
                year_score=None,
                school_score=None,
                title_field="zh",
                decision="below",
            ),
        ]
        with mock.patch.object(self.index, "_search_with_count", return_value=(ranked, 2)):
            result = self.index.lookup(title="query", author="邊界作者", top_k=1)

        self.assertEqual(result.status, "hit")
        self.assertEqual([candidate.decision for candidate in result.candidates], ["below"])

    def test_fetch_reuses_a_manifest_verified_file_without_network(self) -> None:
        cached_dir = self.root / "cached-csv"
        cached_dir.mkdir()
        csv_path = cached_dir / "111ndltd.csv"
        payload = b"already downloaded"
        csv_path.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        (cached_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "fetched_at": "2026-09-02T00:00:00+08:00",
                    "files": [
                        {
                            "year": 110,
                            "path": None,
                            "http_status": 404,
                            "bytes": 0,
                            "sha256": None,
                        },
                        {
                            "year": 111,
                            "path": "111ndltd.csv",
                            "http_status": 200,
                            "bytes": len(payload),
                            "sha256": digest,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with mock.patch("requests.get") as request:
            manifest = fetch_csvs(range(111, 112), cached_dir)
        request.assert_not_called()
        self.assertEqual([item["year"] for item in manifest["files"]], [110, 111])
        self.assertEqual(manifest["files"][0]["http_status"], 404)
        self.assertEqual(manifest["files"][1]["sha256"], digest)
        self.assertEqual(manifest["files"][1]["bytes"], len(payload))


if __name__ == "__main__":
    unittest.main()
