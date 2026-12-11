"""Q4 toy tests: confirmation queue (invented strings only; replay against toy stores)."""

from __future__ import annotations

import builtins
import io
import json
import os
import random
import shutil
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

from citelink import annotate, custody, h2_procedure as hp, h2_queue as hq
from citelink.h2_score import (
    COMPOSITE, H2_LINKER_CONFIG, NO_EVIDENCE, PARTIAL, PASSED, UNPARSED, UNSUPPORTED,
)
from citelink.linker import LinkerConfig
from citelink.ndltd import NdltdIndex, build_index

FIXTURES = Path(__file__).parent / "fixtures"
TOY = FIXTURES / "h2_queue_toy"
SNAPSHOTS = FIXTURES / "h2_procedure_toy" / "snapshots"   # reused read-only
VERDICT_STRINGS = (UNPARSED, NO_EVIDENCE, PASSED, COMPOSITE, UNSUPPORTED, PARTIAL)
NCL_ID = "ncl:990000000000000001"
NDLTD_ID = "ndltd:tw0001"


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


class _Tracked(dict):
    live = 0
    peak = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        type(self).live += 1
        type(self).peak = max(type(self).peak, type(self).live)

    def __del__(self):
        type(self).live -= 1


class _FakeResult:
    def __init__(self, cid):
        self.cid = cid

    def to_dict(self):
        return _Tracked(cid=self.cid, channels={}, elements={}, full_tuple={"record_ids": []})


class _FakeLinker:
    config = H2_LINKER_CONFIG

    def __init__(self):
        self.calls = 0
        self.live_at_call: list[int] = []

    def link(self, citation):
        self.calls += 1
        self.live_at_call.append(_Tracked.live)
        return _FakeResult(citation.cid)


class QueueToy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.class_tmp = tempfile.TemporaryDirectory()
        csv_dir = Path(cls.class_tmp.name) / "ndltd-csv"
        csv_dir.mkdir()
        shutil.copy2(FIXTURES / "ndltd_mini.csv", csv_dir / "111ndltd.csv")
        cls.ndltd_db = Path(cls.class_tmp.name) / "ndltd.sqlite"
        build_index(csv_dir, cls.ndltd_db)
        cls.splits = json.loads((TOY / "splits.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.class_tmp.cleanup()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "data"
        shutil.copytree(TOY / "extracted", self.root / "extracted")
        shutil.copytree(SNAPSHOTS, self.root / "h2-corpus" / "snapshots")
        self.snapshots = self.root / "h2-corpus" / "snapshots"
        self.out = self.root / "h2-corpus" / "queue"
        self.out.mkdir()
        self.env = mock.patch.dict(os.environ, {"CITELINK_DATA": str(self.root)})
        self.env.start()
        self.linker = hp.make_linker(self.snapshots, ndltd_db=self.ndltd_db)
        self.items = hq.confirmation_items(self.splits)
        self.registry = self.base / "registry.json"
        self.record = self.base / "procedure-record.json"

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def _register(self, **overrides) -> None:
        record = {
            "schema": "citelink.h2-procedure/1",
            "tool_hash": custody.sha256_file(Path(annotate.__file__)),
            "annotate_sha256": custody.sha256_file(Path(annotate.__file__)),
            "linker_config": hp._jsonable(asdict(H2_LINKER_CONFIG)),
            "cal_mode": "labeled",
        }
        frozen = hp.procedure_record(Path(hp.__file__).resolve().parent, 0.01,
                                     {"beta": 0.01, "t_dev": {}, "recall": {}, "m_dev": 0,
                                      "n_composites": 100, "n_missing": 0},
                                     "c" * 64, record["tool_hash"], cal_mode="labeled")
        record.update(code_hashes=frozen["code_hashes"], code_digest=frozen["code_digest"])
        record.update(overrides)
        hp.write_record(record, self.record, self.registry)

    def _build(self, linker=None, out=None) -> int:
        return hq.build(self.items, self.root, linker or self.linker, self.record,
                        out or self.out, seed=self.splits["seed"], registry_path=self.registry,
                        ndltd_index=NdltdIndex(self.ndltd_db), snapshot_root=self.snapshots)

    def _rows(self) -> list[dict]:
        return annotate.load_queue(self.out / hq.QUEUE_NAME)

    def _candidates(self) -> dict:
        return json.loads((self.out / hq.CANDIDATES_NAME).read_text(encoding="utf-8"))


class TestItemsAndOrder(QueueToy):
    def test_confirmation_items_cal_then_test(self):
        self.assertEqual(len(self.items), 9)
        self.assertEqual(sum(k == "cal" for k, _, _ in self.items), 6)
        self.assertEqual(sum(k == "test" for k, _, _ in self.items), 3)
        self.assertNotIn("x01", {d for _, d, _ in self.items})

    def test_all_genuine_items_are_test_draws_only(self):
        items = hq.confirmation_items(self.splits, "all_genuine")
        self.assertEqual(items, [i for i in self.items if i[0] == "test"])
        self.assertEqual(len(items), len(self.splits["test"]))
        self.assertEqual(hq.confirmation_items(self.splits, "labeled"), self.items)
        with self.assertRaises(ValueError):
            hq.confirmation_items(self.splits, "other")

    def test_duplicate_case_id_refused(self):
        splits = dict(self.splits, test=self.splits["test"] + [{"doc_id": "c01", "idx": 1}])
        with self.assertRaises(ValueError):
            hq.confirmation_items(splits)

    def test_ordering_deterministic_permutation(self):
        first = hq.ordered_ids(self.items, self.splits["seed"])
        self.assertEqual(first, hq.ordered_ids(list(reversed(self.items)), self.splits["seed"]))
        ids = sorted(hq.case_id(item) for item in self.items)
        self.assertEqual(sorted(first), ids)
        expected = list(ids)
        random.Random(f"{self.splits['seed']}:queue").shuffle(expected)
        self.assertEqual(first, expected)
        self.assertNotEqual(first, hq.ordered_ids(self.items, 8))
        self.assertTrue(all(":" not in cid for cid in first))   # kind never shown


class TestBuild(QueueToy):
    def test_rows_keys_candidates_and_order(self):
        self._register()
        self.assertEqual(self._build(), 9)
        rows = self._rows()
        self.assertEqual([r["case_id"] for r in rows], hq.ordered_ids(self.items, self.splits["seed"]))
        for row in rows:
            self.assertEqual(tuple(row), hq.ROW_KEYS)
            self.assertFalse(hq.FORBIDDEN_KEYS & set(row))
        candidates = self._candidates()
        self.assertEqual(list(candidates), [r["case_id"] for r in rows])
        self.assertEqual({r["case_id"]: (r["candidate"] or {}).get("record_id") for r in rows},
                         candidates)
        by_case = {r["case_id"]: r for r in rows}
        # NCL candidate resolved from the snapshot store
        self.assertEqual(candidates["c01#002"], NCL_ID)
        self.assertEqual(by_case["c01#002"]["candidate"]["source"], "ncl")
        self.assertEqual(by_case["c01#002"]["candidate"]["year"], 2005)
        self.assertEqual(candidates["c01#001"], NDLTD_ID)
        # parsed (ditto carry) but no attested record → null; unparsed → null
        self.assertIsNone(candidates["c01#003"])
        self.assertEqual(by_case["c01#003"]["authors"], by_case["c01#002"]["authors"])
        self.assertIsNone(candidates["t03#001"])
        self.assertIsNone(by_case["t03#001"]["title"])
        raw = json.loads((TOY / "extracted" / "c01.refs.jsonl").read_text(encoding="utf-8")
                         .splitlines()[1])["raw"]
        self.assertEqual(by_case["c01#002"]["raw"], raw)
        registry = json.loads(self.registry.read_text(encoding="utf-8"))
        self.assertEqual(registry[hq.QUEUE_ID], custody.sha256_file(self.out / hq.QUEUE_NAME))

    def test_all_genuine_build_holds_test_draws_only(self):
        self._register()
        self._build()
        labeled = {r["case_id"]: r for r in self._rows()}
        shutil.rmtree(self.out)
        self.out.mkdir()
        self.registry, self.record = self.base / "registry-2.json", self.base / "procedure-record-2.json"
        self._register(cal_mode="all_genuine", beta=0.01)
        with self.assertRaisesRegex(hq.QueueError, "test draws only"):
            self._build()                                    # 414-style items after an all_genuine freeze
        self.items = hq.confirmation_items(self.splits, "all_genuine")
        self.assertEqual(self._build(), len(self.splits["test"]))
        rows = self._rows()
        tests = {f"{e['doc_id']}#{int(e['idx']):03d}" for e in self.splits["test"]}
        self.assertEqual({r["case_id"] for r in rows}, tests)
        self.assertEqual([r["case_id"] for r in rows], hq.ordered_ids(self.items, self.splits["seed"]))
        self.assertEqual(rows, [labeled[r["case_id"]] for r in rows])   # same row format and content
        self.assertEqual(list(self._candidates()), [r["case_id"] for r in rows])

    def test_record_without_cal_mode_refused(self):
        self._register(cal_mode=None)
        with self.assertRaisesRegex(hq.QueueError, "registers no cal_mode"):
            self._build()
        self.assertFalse((self.out / hq.QUEUE_NAME).exists())

    def test_second_build_refused(self):
        self._register()
        self._build()
        with self.assertRaises(hq.QueueError):
            self._build()

    def test_out_dir_must_be_h2_corpus_queue(self):
        self._register()
        with self.assertRaises(hq.QueueError):
            self._build(out=self.root / "queue")


class TestResolution(QueueToy):
    def _sm(self, rid):
        return {"elements": {"title": {"value": "玩具", "records": [{"record_id": rid}]}},
                "full_tuple": {"record_ids": []}}

    def test_ncl_candidate_from_snapshot(self):
        cid, row = hq.queue_row(("cal", "c01", 2), {"raw": "r"}, self._sm(NCL_ID),
                                NdltdIndex(self.ndltd_db), self.snapshots)
        self.assertEqual(cid, NCL_ID)
        self.assertEqual(row["candidate"]["source"], "ncl")

    def test_unresolvable_id_raises_never_null(self):
        for rid in ("ncl:000000000000000000", "ndltd:missing", "other:1"):
            with self.assertRaises(annotate.CandidateResolutionError):
                hq.queue_row(("cal", "c01", 2), {"raw": "r"}, self._sm(rid),
                             NdltdIndex(self.ndltd_db), self.snapshots)

    def test_no_attested_record_is_null(self):
        cid, row = hq.queue_row(("test", "t03", 1), {"raw": "r"}, {}, None, self.snapshots)
        self.assertIsNone(cid)
        self.assertIsNone(row["candidate"])


class TestRefusals(QueueToy):
    def _assert_refused(self, **kwargs):
        before = _tree(self.base)
        with self.assertRaises(hq.QueueError):
            self._build(**kwargs)
        self.assertEqual(_tree(self.base), before)

    def test_missing_record_refused(self):
        self._assert_refused()

    def test_tool_hash_mismatch_refused(self):
        self._register(tool_hash="0" * 64)
        self._assert_refused()

    def test_unregistered_record_refused(self):
        self.record.write_text(json.dumps({"tool_hash": custody.sha256_file(Path(annotate.__file__))}))
        self._assert_refused()

    def test_record_changed_after_registration_refused(self):
        self._register()
        self.record.write_bytes(self.record.read_bytes().replace(b"h2-procedure/1", b"h2-procedure/2"))
        self._assert_refused()

    def test_code_inventory_mismatch_refused(self):
        # linker/parser code changed after the freeze → no queue
        hashes = hp.code_hashes(Path(hp.__file__).resolve().parent)
        hashes["linker.py"] = "0" * 64
        self._register(code_hashes=hashes)
        self._assert_refused()
        self.assertFalse((self.out / hq.QUEUE_NAME).exists())

    def test_record_without_code_inventory_refused(self):
        self._register(code_hashes=None)
        self._assert_refused()

    def test_linker_config_mismatch_refused(self):
        self._register()
        self._assert_refused(linker=hp.Linker(None, None, None, LinkerConfig()))

    def test_record_mode_refused(self):
        self._register()
        fake = _FakeLinker()
        fake.ncl = mock.Mock(store=mock.Mock(mode="record"))
        self._assert_refused(linker=fake)


class TestFirewall(QueueToy):
    def test_only_two_files_created_and_no_score_or_verdict(self):
        self._register()
        before = _tree(self.base)
        writes, reads = [], []
        real_open = io.open

        def spy(file, mode="r", *args, **kwargs):
            (writes if any(c in mode for c in "wax+") else reads).append(Path(file).resolve())
            return real_open(file, mode, *args, **kwargs)

        with mock.patch("io.open", spy), mock.patch.object(builtins, "open", spy):
            self._build()
        after = _tree(self.base)
        created = set(after) - set(before)
        changed = {p for p in set(after) & set(before) if after[p] != before[p]}
        self.assertEqual(created, {"data/h2-corpus/queue/candidates.json",
                                   "data/h2-corpus/queue/queue.jsonl"})
        self.assertEqual(changed, {"registry.json"})
        self.assertEqual(set(writes), {(self.out / hq.CANDIDATES_NAME).resolve(),
                                       (self.out / hq.QUEUE_NAME).resolve(),
                                       self.registry.resolve()})
        self.assertNotIn((self.root / "extracted" / "x01.refs.jsonl").resolve(), reads)
        for name in (hq.CANDIDATES_NAME, hq.QUEUE_NAME):
            text = (self.out / name).read_text(encoding="utf-8")
            for needle in ("score", "verdict", "full_tuple", "channels", '"status"') + VERDICT_STRINGS:
                self.assertNotIn(needle, text)

    def test_one_support_map_at_a_time(self):
        self._register()
        fake = _FakeLinker()
        _Tracked.live = _Tracked.peak = 0
        self.assertEqual(self._build(linker=fake), 9)
        self.assertEqual(fake.calls, 7)                 # 9 cases − 2 unparsed
        self.assertEqual(fake.live_at_call, [0] * 7)    # previous map dropped before each link
        self.assertEqual(_Tracked.peak, 1)
        self.assertEqual(_Tracked.live, 0)
        self.assertEqual(set(self._candidates().values()), {None})


if __name__ == "__main__":
    unittest.main()
