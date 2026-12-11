from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from citelink.cli import main
from citelink.parse import parse
from citelink.splits import canonical_bytes, make_splits


PRE_INDEX = "林安禾（2007）。虛構紙橋模型觀測方法之研究。未出版之碩士論文，淡江大學，嘉義市。"
INDEX = "王小明（2019）。測試題名［未出版之碩士論文］。國立臺灣大學資訊學系。"
INDEX_TWO = "陳小華（2020）。另一測試題名。未出版之碩士論文，國立臺灣大學，臺北市。"
BAD = "這不是可解析的學位論文引用"


def _entry(doc_id: str, idx: int, raw: str, **updates: object) -> dict:
    entry = {
        "doc_id": doc_id,
        "idx": idx,
        "raw": raw,
        "class": "zh_thesis",
        "script": "han",
        "lang_block": "zh",
        "doi": None,
        "year_hint": None,
        "page_start": 1,
        "page_end": 2,
        "line_start": 1,
        "line_end": 2,
        "start_ok": True,
        "n_lines": 1,
    }
    entry.update(updates)
    return entry


class SplitsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.extracted = self.root / "extracted"
        self.crawl = self.root / "crawl"
        self.fixtures = self.root / "fixtures"
        self.extracted.mkdir()
        self.crawl.mkdir()
        self.fixtures.mkdir()

        self.manifest = self.crawl / "manifest.jsonl"
        self.manifest.write_text('{"handle":"toy"}\n', encoding="utf-8")
        self.manifest_digest = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        self.freeze = self.root / "freeze.json"
        self.freeze.write_text(
            json.dumps(
                {"draw_seed": 17, "manifest_sha256": self.manifest_digest}
            ),
            encoding="utf-8",
        )
        self.sample = self.root / "sample.jsonl"
        self.sample.write_text(
            json.dumps({"doc_id": "001"})
            + "\n"
            + json.dumps({"doc_id": "014"})
            + "\n",
            encoding="utf-8",
        )
        self.ledger_ids = self.root / "ledger-ids.txt"
        self.ledger_ids.write_text("  tdr-002  \n\ntdr-017\n", encoding="utf-8")
        (self.fixtures / "burn.jsonl").write_text(
            json.dumps({"citation": INDEX}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        self._write_doc("001", [_entry("001", 3, INDEX)])
        self._write_doc("002", [_entry("002", 2, INDEX)])
        self._write_doc("003", [_entry("003", 4, PRE_INDEX)])
        for number in range(4, 14):
            doc_id = f"{number:03d}"
            self._write_doc(
                doc_id,
                [
                    _entry(doc_id, 7, INDEX_TWO),
                    _entry(doc_id, 3, PRE_INDEX),
                    _entry(doc_id, 8, BAD),
                    _entry(
                        doc_id,
                        9,
                        "Smith, J. (2021). Article title. Journal. doi:10.1234/example",
                        **{"class": "en_doi", "doi": "10.1234/example"},
                    ),
                ],
            )
        self._write_doc("014", [_entry("014", 1, BAD)])
        self._write_doc("015", [_entry("015", 1, INDEX, doi="10.1234/thesis")])
        self._write_doc(
            "016",
            [
                _entry(
                    "016",
                    1,
                    "Smith, J. (2021). Article title. Journal. doi:10.1234/example",
                    **{"class": "en_doi", "doi": "10.1234/example"},
                )
            ],
        )
        self._write_doc("_ignored", [_entry("_ignored", 1, INDEX)])

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_doc(self, doc_id: str, entries: list[dict]) -> None:
        payload = "".join(
            json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries
        )
        (self.extracted / f"{doc_id}.refs.jsonl").write_text(
            payload, encoding="utf-8"
        )

    def _make(self, *, seed: int = 17, n_cal: int = 3) -> dict:
        return make_splits(
            self.root,
            self.sample,
            self.fixtures,
            (" tdr-003 ", "015"),
            self.ledger_ids.read_text(encoding="utf-8").splitlines(),
            n_cal,
            seed,
            self.manifest_digest,
        )

    def test_canonical_output_is_byte_identical(self) -> None:
        first = canonical_bytes(self._make())
        second = canonical_bytes(self._make())
        self.assertEqual(first, second)
        self.assertTrue(first.endswith(b"\n"))

    def test_partition_and_all_burn_reasons(self) -> None:
        result = self._make()
        dev = {item["doc_id"] for item in result["dev"]}
        cal = {item["doc_id"] for item in result["cal"]}
        test = {item["doc_id"] for item in result["test"]}
        self.assertFalse(dev & cal or dev & test or cal & test)
        self.assertEqual(dev | cal | test, {f"{number:03d}" for number in range(1, 14)})
        self.assertEqual(dev, {"001", "002", "003"})
        self.assertEqual(
            {item["doc_id"]: item["reasons"] for item in result["dev"]},
            {
                "001": ["fixture", "sample"],
                "002": ["fixture", "ledger"],
                "003": ["manual"],
            },
        )
        self.assertEqual(result["counts"]["burned_eligible"], 3)
        self.assertEqual(result["counts"]["burned_not_eligible"], 3)
        self.assertEqual(result["counts"]["burned_total"], 6)

    def test_ledger_ids_are_canonicalized_and_missing_file_is_recorded(self) -> None:
        result = self._make()
        burn_record = {item["doc_id"]: item for item in result["burn_record"]}
        self.assertIn("002", burn_record)
        self.assertNotIn("tdr-002", burn_record)
        self.assertEqual(
            burn_record["017"],
            {
                "doc_id": "017",
                "reasons": ["ledger", "no_extracted_file"],
                "eligible": False,
            },
        )
        holdout = {
            item["doc_id"]
            for split in ("cal", "test")
            for item in result[split]
        }
        self.assertFalse({"002", "017"} & holdout)

    def test_test_draws_and_cal_lists_contain_only_eligible_citations(self) -> None:
        result = self._make()
        for item in result["test"]:
            entries = list(
                json.loads(line)
                for line in (self.extracted / f"{item['doc_id']}.refs.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            selected = next(entry for entry in entries if entry["idx"] == item["idx"])
            self.assertEqual(selected["class"], "zh_thesis")
            self.assertFalse(selected["doi"])
            parsed = parse(selected)
            self.assertTrue(parsed.parse_ok)
            self.assertEqual(
                item["band"], "pre_index" if parsed.year <= 2013 else "index"
            )
        for item in result["cal"]:
            self.assertEqual(item["citations"], [3, 7])

    def test_failed_parse_and_thesis_with_doi_are_not_eligible(self) -> None:
        result = self._make()
        assigned = {
            item["doc_id"]
            for name in ("dev", "cal", "test")
            for item in result[name]
        }
        self.assertEqual(result["counts"]["docs_with_refs"], 16)
        self.assertEqual(result["counts"]["eligible_docs"], 13)
        self.assertEqual(result["counts"]["docs_dropped_no_parse_ok"], 1)
        self.assertNotIn("014", assigned)
        self.assertNotIn("015", assigned)

    def test_different_seed_changes_cal_test_assignment(self) -> None:
        first = self._make(seed=17)
        second = self._make(seed=18)
        first_cal = {item["doc_id"] for item in first["cal"]}
        second_cal = {item["doc_id"] for item in second["cal"]}
        self.assertNotEqual(first_cal, second_cal)

    def test_unrelated_doc_does_not_change_per_doc_test_draw(self) -> None:
        before = self._make()
        self._write_doc(
            "099", [_entry("099", 3, PRE_INDEX), _entry("099", 7, INDEX_TWO)]
        )
        after = self._make()
        before_draws = {item["doc_id"]: item["idx"] for item in before["test"]}
        after_draws = {item["doc_id"]: item["idx"] for item in after["test"]}
        common = before_draws.keys() & after_draws.keys()
        self.assertTrue(common)
        self.assertEqual(
            {doc_id: before_draws[doc_id] for doc_id in common},
            {doc_id: after_draws[doc_id] for doc_id in common},
        )

    def test_n_cal_must_be_smaller_than_pool(self) -> None:
        with self.assertRaises(ValueError):
            self._make(n_cal=10)

    def test_cli_success_checksum_mismatch_and_existing_output(self) -> None:
        output = self.root / "split.json"
        argv = [
            "splits",
            "make",
            "--freeze",
            str(self.freeze),
            "--ledger-ids",
            str(self.ledger_ids),
            "--sample",
            str(self.sample),
            "--fixtures",
            str(self.fixtures),
            "--burn",
            "003,015",
            "--n-cal",
            "3",
            "--out",
            str(output),
            "--data-root",
            str(self.root),
        ]
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(argv), 0)
        self.assertEqual(json.loads(stdout.getvalue())["eligible_docs"], 13)
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        self.assertEqual(
            output.with_name("split.json.sha256").read_text(encoding="utf-8"),
            f"{digest}  split.json\n",
        )
        fixture_lines = "".join(
            f"{path.name} {hashlib.sha256(path.read_bytes()).hexdigest()}\n"
            for path in sorted(self.fixtures.iterdir(), key=lambda path: path.name)
            if path.is_file()
        )
        invocation = json.loads(
            output.with_name("split.json.invocation.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            invocation["inputs"],
            {
                "freeze": hashlib.sha256(self.freeze.read_bytes()).hexdigest(),
                "ledger_ids": hashlib.sha256(self.ledger_ids.read_bytes()).hexdigest(),
                "sample": hashlib.sha256(self.sample.read_bytes()).hexdigest(),
                "fixtures_dir_digest": hashlib.sha256(
                    fixture_lines.encode("utf-8")
                ).hexdigest(),
            },
        )
        self.assertEqual(invocation["argv"], argv)

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(main(argv), 2)
        self.assertIn("already exists", stderr.getvalue())

        bad_freeze = self.root / "bad-freeze.json"
        bad_freeze.write_text(
            json.dumps({"draw_seed": 17, "manifest_sha256": "0" * 64}),
            encoding="utf-8",
        )
        mismatch_argv = list(argv)
        mismatch_argv[mismatch_argv.index(str(self.freeze))] = str(bad_freeze)
        mismatch_argv[mismatch_argv.index(str(output))] = str(self.root / "other.json")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(main(mismatch_argv), 2)
        self.assertIn("manifest SHA-256 mismatch", stderr.getvalue())

    def test_cli_requires_ledger_ids(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            main(
                [
                    "splits",
                    "make",
                    "--freeze",
                    str(self.freeze),
                    "--sample",
                    str(self.sample),
                    "--fixtures",
                    str(self.fixtures),
                    "--n-cal",
                    "3",
                    "--out",
                    str(self.root / "split.json"),
                    "--data-root",
                    str(self.root),
                ]
            )
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--ledger-ids", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
