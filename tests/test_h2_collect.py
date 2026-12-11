"""Q1 acceptance tests for the blind H2 evidence collector (toy data only)."""

from __future__ import annotations

import builtins
from collections import Counter
import json
import os
import re
import shutil
import stat
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from citelink import h2_collect as hc
from citelink.adapters import DoiOrgAdapter, NclAdapter, OpenAlexAdapter, SnapshotStore
from citelink.linker import Linker, ParsedCitation


TOY = Path(__file__).parent / "fixtures" / "h2_collect_toy"
PAYLOADS = TOY / "payloads"
CJK = re.compile(r"[⺀-⿿぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯]")
# Every invented citation substring that must never reach the manifest or the logs.
TOY_STRINGS = (
    "林小華", "林 小華", "陳大同", "張測試", "吳測甲", "測試題名", "測試論文", "玩具題名",
    "Doe", "Roe", "invented toy title", "Toy Studies", "toy.2015", "toy.x", "alma.",
)

CQL_C1_TITLE = 'alma.title all "測試題名甲之研究"'
CQL_C3_TITLE = 'alma.title all "台灣測試題名丙"'      # errors on night 1, succeeds on night 2
CQL_LIN = 'alma.creator="林 小華"'                  # errors every time
CQL_T1_TITLE = 'alma.title all "測試論文丁之研究"'
CQL_T1_AUTHOR = 'alma.creator="張 測試"'


class FakeResponse:
    def __init__(self, status_code: int, content: bytes, url: str, json_body=None) -> None:
        self.status_code = status_code
        self.content = content
        self.url = url
        self.headers: dict[str, str] = {}
        self._json = json_body

    def json(self):
        if self._json is None:
            raise ValueError("not JSON")
        return self._json


class FakeSession:
    """Canned NCL XML and doi.org / OpenAlex JSON."""

    def __init__(self) -> None:
        self.hits = {CQL_C1_TITLE, CQL_C3_TITLE, CQL_T1_TITLE, CQL_T1_AUTHOR}
        self.errors_left = {CQL_C3_TITLE: 1, CQL_LIN: None}  # None = always
        self.calls: list[str] = []

    def request(self, method, url, headers=None, params=None, timeout=None, allow_redirects=True):
        if "alma.exlibrisgroup.com" in url:
            cql = params["query"]
            self.calls.append(cql)
            if cql in self.errors_left:
                left = self.errors_left[cql]
                if left is None or left > 0:
                    if left is not None:
                        self.errors_left[cql] = left - 1
                    return FakeResponse(400, b"", url)
            name = "ncl_hit.xml" if cql in self.hits else "ncl_zero.xml"
            return FakeResponse(200, (PAYLOADS / name).read_bytes(), url)
        if url.startswith("https://doi.org/"):
            self.calls.append("doiorg:" + url)
            body = json.loads((PAYLOADS / "doiorg_csl.json").read_text(encoding="utf-8"))
            return FakeResponse(200, b"{}", url, body)
        if url.startswith("https://api.openalex.org/works/"):
            self.calls.append("openalex:by_doi")
            body = json.loads((PAYLOADS / "openalex_work.json").read_text(encoding="utf-8"))
            return FakeResponse(200, b"{}", url, body)
        if url == "https://api.openalex.org/works":
            self.calls.append("openalex:search")
            body = json.loads((PAYLOADS / "openalex_search.json").read_text(encoding="utf-8"))
            return FakeResponse(200, b"{}", url, body)
        raise AssertionError("unexpected URL")

    def ncl_calls(self) -> list[str]:
        return [call for call in self.calls if call.startswith("alma.")]


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ToyRoot(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "data"
        shutil.copytree(TOY / "extracted", self.root / "extracted")
        self.splits = json.loads((TOY / "splits.json").read_text(encoding="utf-8"))
        self.h2 = self.root / "h2-corpus"
        self.corpus = self.h2 / "snapshots"
        self.manifest = self.h2 / hc.MANIFEST_NAME
        self.session = FakeSession()
        sleeper = mock.patch("citelink.adapters.base.time.sleep")
        sleeper.start()
        self.addCleanup(sleeper.stop)

    def tearDown(self) -> None:
        for path in [self.root, *self.root.rglob("*")]:
            if path.exists() and not path.is_symlink():
                path.chmod(path.stat().st_mode | stat.S_IWUSR)
        self._tmp.cleanup()

    def adapters(self, store: SnapshotStore) -> dict:
        kwargs = {"mailto": "toy@example.org", "min_interval_s": 1.0, "session": self.session}
        return {
            "ncl": NclAdapter(store, **kwargs),
            "doiorg": DoiOrgAdapter(store, **kwargs),
            "openalex": OpenAlexAdapter(store, **kwargs),
        }

    def run_night(self, night: int, day: date, kinds=("cal", "test", "endoi")) -> dict:
        store = SnapshotStore(self.corpus, "record")
        items = hc.load_items(self.splits, self.root, set(kinds))
        return hc.collect(
            items, self.adapters(store), store, self.manifest, night,
            self.h2 / "logs" / f"night-{night}.log", data_root=self.root, today=day,
        )

    def live_ncl_since(self, start: int) -> list[str]:
        return self.session.ncl_calls()[start:]


class ManifestFirewallTests(ToyRoot):
    def test_1_manifest_and_log_carry_no_citation_text(self) -> None:
        self.run_night(1, date(2026, 10, 2))
        self.run_night(2, date(2026, 10, 4))
        written = [self.manifest, self.h2 / hc.RESIDUAL_NAME, *(self.h2 / "logs").iterdir()]
        for path in written:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(CJK.search(text), path.name)
            for toy in TOY_STRINGS:
                self.assertNotIn(toy, text, path.name)
        allowed = {"kind", "doc_id", "idx", "channel", "op", "key", "status", "http_status",
                   "n_records", "from_snapshot", "night", "attempt", "fetched_at"}
        for row in _rows(self.manifest):
            self.assertEqual(set(row), allowed)
            if row["key"] is not None:
                self.assertRegex(row["key"], r"^[0-9a-f]{32}$")
        # the snapshots do hold the evidence, keyed like the adapters' own store
        self.assertTrue(any((self.corpus / "ncl").glob("*.json")))


class QueryTests(unittest.TestCase):
    def test_2_author_query_is_unconditional(self) -> None:
        fields = {"authors": ["張測試"], "title": "測試論文丁之研究", "year": 2011}
        self.assertEqual(
            hc.thesis_queries(fields),
            [
                ("ncl", "search", {"title": "測試論文丁之研究", "author": "張測試", "year": 2011}),
                ("ncl", "search", {"author": "張測試", "year": 2011}),
            ],
        )
        self.assertEqual(
            hc.thesis_queries({"authors": [], "title": "測試論文丁之研究", "year": 2011}),
            [("ncl", "search", {"title": "測試論文丁之研究", "author": None, "year": 2011})],
        )

    def test_2_thesis_queries_match_linker_calls(self) -> None:
        fields = {"authors": ["張測試"], "title": "測試論文丁之研究", "year": 2011,
                  "source_type": "zh_thesis"}
        ncl = mock.Mock()
        ncl.search.side_effect = RuntimeError("no network")
        Linker(None, None, None, ncl=ncl).link(ParsedCitation.from_dict(fields))
        linker_calls = [("ncl", "search", call.kwargs) for call in ncl.search.call_args_list]
        self.assertEqual(hc.thesis_queries(fields), linker_calls)

    def test_7_endoi_queries_match_linker_calls(self) -> None:
        rows = hc._read_rows(TOY, "t1")
        row = rows[1]
        fields = hc.parsed_fields(rows, 2)
        queries = hc.endoi_queries(row, fields)
        doi = "10.1234/toy.2015.001"
        self.assertEqual(
            queries,
            [
                ("doiorg", "resolve", {"doi": doi}),
                ("openalex", "by_doi", {"doi": doi}),
                ("openalex", "search", {"title": "An invented toy title for testing", "per_page": 10}),
                ("openalex", "search", {"author": "Doe", "year": 2015, "per_page": 10}),
            ],
        )
        doiorg, openalex = mock.Mock(), mock.Mock()
        doiorg.resolve.side_effect = RuntimeError("no network")
        openalex.by_doi.side_effect = RuntimeError("no network")
        openalex.search.side_effect = RuntimeError("no network")
        citation = dict(fields, doi=row["doi"], lang="en")
        Linker(None, openalex, doiorg).link(ParsedCitation.from_dict(citation))
        linker_calls = [("doiorg", "resolve", {"doi": c.args[0]}) for c in doiorg.resolve.call_args_list]
        linker_calls += [("openalex", "by_doi", {"doi": c.args[0]}) for c in openalex.by_doi.call_args_list]
        linker_calls += [("openalex", "search", c.kwargs) for c in openalex.search.call_args_list]
        self.assertEqual(queries, linker_calls)

    def test_7_doi_only_when_parse_fails(self) -> None:
        rows = hc._read_rows(TOY, "t1")
        self.assertIsNone(hc.parsed_fields(rows, 3))
        self.assertEqual(
            hc.endoi_queries(rows[2], None),
            [("doiorg", "resolve", {"doi": "10.1234/toy.x"}),
             ("openalex", "by_doi", {"doi": "10.1234/toy.x"})],
        )

    def test_10_ditto_carry_parses(self) -> None:
        dev = hc._read_rows(TOY, "d1")
        self.assertEqual(hc.parsed_fields(dev, 2)["authors"], ["吳測甲"])     # ── marker
        cal = hc._read_rows(TOY, "c1")
        self.assertEqual(hc.parsed_fields(cal, 2)["authors"], ["林小華"])     # — marker
        self.assertEqual(hc.parsed_fields(cal, 2)["title"], "測試題名乙：續篇")
        # no predecessor in the document: fails closed
        self.assertIsNone(hc.parsed_fields(cal[1:], 2))
        # a predecessor that fails to parse breaks the carry
        self.assertIsNone(hc.parsed_fields([dev[2], dev[1]], 2))


class CollectionTests(ToyRoot):
    def test_2_title_witness_case_still_gets_author_query(self) -> None:
        self.run_night(1, date(2026, 10, 2), kinds=("test",))
        self.assertIn(CQL_T1_TITLE, self.session.ncl_calls())
        self.assertIn(CQL_T1_AUTHOR, self.session.ncl_calls())

    def test_3_same_night_rerun_issues_no_live_request_for_recorded_keys(self) -> None:
        self.run_night(1, date(2026, 10, 2))
        before = len(self.session.ncl_calls())
        first_rows = len(_rows(self.manifest))
        summary = self.run_night(1, date(2026, 10, 2))
        again = self.live_ncl_since(before)
        self.assertEqual(set(again), {CQL_LIN, CQL_C3_TITLE})   # only the night-1 error keys
        first = _rows(self.manifest)[:first_rows]
        recorded_keys = {r["key"] for r in first if r["status"] in {"hit", "no_match"}}
        rerun = [r for r in _rows(self.manifest)[first_rows:] if r["key"] in recorded_keys]
        self.assertTrue(rerun)
        self.assertTrue(all(r["from_snapshot"] for r in rerun))
        self.assertEqual(summary["requests"]["live"], 2)
        self.assertEqual(self.session.calls.count("openalex:search"), 2)

    def test_4_night_2_retries_exactly_the_error_keys(self) -> None:
        self.run_night(1, date(2026, 10, 2))
        night1 = _rows(self.manifest)
        error_keys = {r["key"] for r in night1 if r["status"] == "error" and not r["from_snapshot"]}
        self.assertEqual(len(error_keys), 2)
        self.run_night(2, date(2026, 10, 4))
        night2 = [r for r in _rows(self.manifest) if r["night"] == 2]
        live_keys = {r["key"] for r in night2 if not r["from_snapshot"]
                     and r["status"] in {"hit", "no_match", "error", "rate_limited"}}
        self.assertEqual(live_keys, error_keys)
        c3 = [r for r in night2 if r["doc_id"] == "c1" and r["idx"] == 3 and not r["from_snapshot"]]
        self.assertEqual(c3[0]["status"], "hit")
        self.assertEqual(c3[0]["attempt"], 2)

    def test_5_exhausted_key_is_skipped_and_residual(self) -> None:
        store = SnapshotStore(self.corpus, "record")
        lin_key = store.key("ncl", "search", {"cql": CQL_LIN})
        for night, day in ((1, date(2026, 10, 2)), (1, date(2026, 10, 2)),
                           (1, date(2026, 10, 2)),   # third run that night: deferred
                           (2, date(2026, 10, 4)), (2, date(2026, 10, 4))):
            self.run_night(night, day)
        rows = _rows(self.manifest)
        self.assertEqual(hc.attempts_so_far(rows, lin_key), 4)
        self.assertEqual(self.session.ncl_calls().count(CQL_LIN), 4)
        self.run_night(3, date(2026, 10, 6))
        self.assertEqual(self.session.ncl_calls().count(CQL_LIN), 4)
        night3 = [r for r in _rows(self.manifest) if r["night"] == 3 and r["key"] == lin_key]
        self.assertTrue(night3)
        self.assertTrue(all(r["status"] == "retries_exhausted" for r in night3))
        residual = hc.residual_errors(self.manifest)
        self.assertEqual([entry["key"] for entry in residual], [lin_key])
        self.assertEqual(residual[0]["status"], "retries_exhausted")
        self.assertEqual(residual[0]["attempts"], 4)
        self.assertIn(["cal", "c1", 1], residual[0]["items"])

    def test_6_same_date_night_refused(self) -> None:
        self.run_night(1, date(2026, 10, 2))
        with self.assertRaises(hc.CollectError):
            self.run_night(2, date(2026, 10, 2))
        with self.assertRaises(hc.CollectError):
            self.run_night(3, date(2026, 10, 4))          # night 2 never ran
        self.run_night(2, date(2026, 10, 3))
        with self.assertRaises(hc.CollectError):
            self.run_night(1, date(2026, 10, 5))          # going back refused

    def test_holdout_items_refuse_the_standard_store(self) -> None:
        store = SnapshotStore(self.root / "snapshots", "record")
        items = hc.load_items(self.splits, self.root, {"cal"})
        with self.assertRaises(hc.CollectError):
            hc.collect(items, self.adapters(store), store, self.root / "m.jsonl", 1,
                       self.root / "logs" / "n.log", data_root=self.root, today=date(2026, 10, 2))
        self.assertEqual(self.session.calls, [])

    def test_dev_items_use_the_standard_store(self) -> None:
        items = hc.load_items(self.splits, self.root, {"dev"})
        self.assertEqual(items, [("dev", "d1", 1), ("dev", "d1", 2)])
        store = SnapshotStore(self.root / "snapshots", "record")
        out = Path(self._tmp.name) / "dev-out"
        summary = hc.collect(items, self.adapters(store), store, out / hc.MANIFEST_NAME, 1,
                             out / "logs" / "night-1.log", data_root=self.root,
                             today=date(2026, 10, 2))
        self.assertEqual(summary["items"], 2)
        self.assertFalse(self.h2.exists())

    def test_8_load_items_never_opens_outside_documents(self) -> None:
        outside = self.root / "extracted" / "x9.refs.jsonl"
        outside.write_text(
            json.dumps({"doc_id": "x9", "idx": 1, "class": "en_doi", "doi": "10.1234/toy.out",
                        "raw": "Outside, O. (2001). Outside toy. Toy J. https://doi.org/10.1234/toy.out"})
            + "\n", encoding="utf-8")
        real_open = builtins.open
        opened: list[str] = []

        def spy(file, *args, **kwargs):
            opened.append(os.fspath(file))
            return real_open(file, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=spy):
            items = hc.load_items(self.splits, self.root, set(hc.KINDS))
        self.assertEqual([item for item in items if item[1] == "x9"], [])
        self.assertNotIn(os.fspath(outside), opened)
        self.assertFalse(any(path.endswith("x9.refs.jsonl") for path in opened))
        self.assertFalse(any(path.endswith("c1.refs.jsonl") for path in opened))  # cal: splits only
        self.assertEqual(
            sorted(items),
            sorted([("dev", "d1", 1), ("dev", "d1", 2), ("cal", "c1", 1), ("cal", "c1", 2),
                    ("cal", "c1", 3), ("test", "t1", 1), ("endoi", "t1", 2), ("endoi", "t1", 3)]),
        )

    def test_9_freeze_corpus(self) -> None:
        self.run_night(1, date(2026, 10, 2))
        ndltd = self.root / "ndltd.sqlite"
        ndltd.write_bytes(b"toy index")
        twin = Path(self._tmp.name) / "twin" / "h2-corpus"
        shutil.copytree(self.h2, twin)
        digest = hc.freeze_corpus(self.corpus, ndltd, self.h2 / hc.CORPUS_DIGEST_NAME)
        self.assertEqual(
            digest, hc.freeze_corpus(twin / "snapshots", ndltd, twin / hc.CORPUS_DIGEST_NAME))
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        listing = (self.h2 / hc.CORPUS_DIGEST_NAME).read_text(encoding="utf-8").splitlines()
        self.assertEqual(listing[:-1], sorted(listing[:-1]))
        self.assertTrue(listing[-1].startswith("ndltd.sqlite "))
        names = {line.split(" ")[0] for line in listing}
        self.assertIn(hc.MANIFEST_NAME, names)
        self.assertIn(hc.RESIDUAL_NAME, names)
        self.assertIn("logs/night-1.log", names)
        self.assertTrue(any(name.startswith("snapshots/ncl/") for name in names))

        def writable(path: Path) -> bool:
            return bool(path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))

        for name in names - {"ndltd.sqlite"}:
            self.assertFalse(writable(self.h2 / name), name)
        for directory in [self.corpus, *(p for p in self.corpus.rglob("*") if p.is_dir())]:
            self.assertFalse(writable(directory), directory.name)
        self.assertTrue(writable(self.h2))
        (self.h2 / "queue").mkdir()
        (self.h2 / "queue" / "q.jsonl").write_text("{}\n", encoding="utf-8")
        with self.assertRaises(hc.CollectError):
            self.run_night(2, date(2026, 10, 4))             # no refills after the freeze


class KeyedToyRoot(ToyRoot):
    KEY = "FAKEKEY123"

    def setUp(self) -> None:
        super().setUp()
        self.sent: list[tuple[str, dict]] = []
        self._spy()

    def _spy(self) -> None:
        inner = self.session.request

        def spy(method, url, headers=None, **kwargs):
            self.sent.append((url, dict(headers or {})))
            return inner(method, url, headers=headers, **kwargs)

        self.session.request = spy

    def adapters(self, store: SnapshotStore) -> dict:
        adapters = super().adapters(store)
        adapters["openalex"] = hc.openalex_adapter(
            store, mailto="toy@example.org", min_interval_s=1.0, session=self.session,
        )
        return adapters

    def _run_two_nights(self) -> None:
        self.run_night(1, date(2026, 10, 20))
        self.run_night(2, date(2026, 10, 21))

    def _snapshot_files(self) -> list[str]:
        return sorted(str(p.relative_to(self.corpus)) for p in self.corpus.rglob("*.json"))


class OpenAlexKeyTests(KeyedToyRoot):
    def test_unset_key_builds_plain_adapter_and_sends_no_auth(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENALEX_API_KEY", None)
            store = SnapshotStore(self.corpus, "record")
            self.assertIs(type(self.adapters(store)["openalex"]), OpenAlexAdapter)
            self._run_two_nights()
        self.assertTrue(self.sent)
        self.assertTrue(all("Authorization" not in headers for _, headers in self.sent))

    def test_key_header_only_on_openalex_and_never_written(self) -> None:
        with mock.patch.dict(os.environ, {"OPENALEX_API_KEY": self.KEY}):
            self._run_two_nights()
        openalex = [h for url, h in self.sent if url.startswith("https://api.openalex.org/")]
        others = [h for url, h in self.sent if not url.startswith("https://api.openalex.org/")]
        self.assertTrue(openalex)
        self.assertTrue(others)
        self.assertTrue(all(h.get("Authorization") == f"Bearer {self.KEY}" for h in openalex))
        self.assertTrue(all("Authorization" not in h for h in others))
        self.assertTrue(all(self.KEY not in url for url, _ in self.sent))
        written = [p for p in Path(self._tmp.name).rglob("*") if p.is_file()]
        self.assertTrue(any(p.parent.name == "openalex" for p in written))
        for path in written:
            self.assertNotIn(self.KEY.encode(), path.read_bytes(), str(path))

    def test_snapshot_keys_identical_with_and_without_key(self) -> None:
        with mock.patch.dict(os.environ, {"OPENALEX_API_KEY": self.KEY}):
            self._run_two_nights()
        keyed = self._snapshot_files()
        shutil.rmtree(self.h2)
        self.session = FakeSession()
        self._spy()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENALEX_API_KEY", None)
            self._run_two_nights()
        self.assertTrue(any(name.startswith("openalex/") for name in keyed))
        self.assertEqual(keyed, self._snapshot_files())


class SecretReflectionTests(KeyedToyRoot):
    """A response that echoes the key must abort the run before anything holds it."""

    def reflect(self, where: str) -> None:
        inner = self.session.request
        key = self.KEY

        def reflecting(method, url, headers=None, **kwargs):
            response = inner(method, url, headers=headers, **kwargs)
            if url.startswith("https://api.openalex.org/"):
                if where == "url":
                    response.url = f"{url}?api_key={key}"
                elif where == "header":
                    response.headers = {"x-ratelimit-echo": f"Bearer {key}"}
                elif where == "body":
                    response._json = dict(response._json, echo=key)
            return response

        self.session.request = reflecting

    def assert_aborts_clean(self, where: str) -> None:
        self.reflect(where)
        with mock.patch.dict(os.environ, {"OPENALEX_API_KEY": self.KEY}):
            with self.assertRaises(hc.SecretLeak) as raised:
                self.run_night(1, date(2026, 10, 20), kinds=("endoi",))
        self.assertNotIn(self.KEY, str(raised.exception))
        written = [p for p in Path(self._tmp.name).rglob("*") if p.is_file()]
        self.assertTrue(written)
        for path in written:
            self.assertNotIn(self.KEY.encode(), path.read_bytes(), str(path))
        self.assertEqual(list(self.corpus.glob("openalex/*.json")), [])

    def test_reflected_redirect_url_aborts(self) -> None:
        self.assert_aborts_clean("url")

    def test_reflected_header_aborts(self) -> None:
        self.assert_aborts_clean("header")

    def test_reflected_body_aborts(self) -> None:
        self.assert_aborts_clean("body")

    def test_log_line_with_key_is_refused(self) -> None:
        log = self.h2 / "logs" / "x.log"
        with self.assertRaises(hc.SecretLeak):
            hc._log(log, f"echo {self.KEY}", (self.KEY,))
        self.assertFalse(log.exists())
        hc._log(log, "clean line", (self.KEY,))
        self.assertIn("clean line", log.read_text(encoding="ascii"))

    def test_normal_keyed_run_unaffected(self) -> None:
        with mock.patch.dict(os.environ, {"OPENALEX_API_KEY": self.KEY}):
            summary = self.run_night(1, date(2026, 10, 20))
        self.assertTrue(list((self.corpus / "openalex").glob("*.json")))
        self.assertGreater(summary["requests"]["live"], 0)


class MultiKeyTests(KeyedToyRoot):
    K1, K2 = "KEYONE111", "KEYTWO222"
    ENV = " KEYONE111 , ,KEYTWO222 "

    def limit(self, budgets: dict[str, int], reflect_key2: bool = False) -> None:
        """429 each key after its budget of OpenAlex calls; log every OpenAlex call."""
        inner = self.session.request
        self.oa: list[tuple[str, str, int]] = []   # (url, key, status)
        used: Counter = Counter()

        def limited(method, url, headers=None, **kwargs):
            if not url.startswith("https://api.openalex.org/"):
                return inner(method, url, headers=headers, **kwargs)
            key = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
            used[key] += 1
            if used[key] > budgets.get(key, 10**6):
                self.oa.append((url, key, 429))
                response = FakeResponse(429, b"", url)
                response.headers = {"Retry-After": "3600"}
                return response
            response = inner(method, url, headers=headers, **kwargs)
            if reflect_key2 and key == self.K2:
                response._json = dict(response._json, echo=key)
            self.oa.append((url, key, response.status_code))
            return response

        self.session.request = limited

    def night(self, kinds=("endoi",)) -> None:
        with mock.patch.dict(os.environ, {"OPENALEX_API_KEY": self.ENV}):
            self.run_night(1, date(2026, 10, 20), kinds=kinds)

    def oa_rows(self) -> list[dict]:
        return [r for r in _rows(self.manifest) if r["channel"] == "openalex"]

    def log_text(self) -> str:
        return (self.h2 / "logs" / "night-1.log").read_text(encoding="ascii")

    def test_factory_parses_key_list(self) -> None:
        store = SnapshotStore(self.corpus, "record")
        for env, keys in ((self.ENV, (self.K1, self.K2)), (self.K1, (self.K1,))):
            with mock.patch.dict(os.environ, {"OPENALEX_API_KEY": env}):
                self.assertEqual(hc.openalex_adapter(store, mailto="t@e.org")._api_keys, keys)
        with mock.patch.dict(os.environ, {"OPENALEX_API_KEY": " , "}):
            self.assertIs(type(hc.openalex_adapter(store, mailto="t@e.org")), OpenAlexAdapter)

    def test_key_1_spent_switches_to_key_2_at_no_cost(self) -> None:
        self.limit({self.K1: 1})
        self.night()
        self.assertEqual([k for _, k, _ in self.oa[:3]], [self.K1, self.K1, self.K2])
        self.assertEqual(self.oa[1][2], 429)
        self.assertEqual(self.oa[1][0], self.oa[2][0])                # same request re-issued
        self.assertTrue(all(k == self.K2 for _, k, _ in self.oa[2:]))
        rows = self.oa_rows()
        self.assertTrue(rows)
        self.assertTrue(all(r["status"] in {"hit", "no_match"} for r in rows))
        manifest = _rows(self.manifest)
        self.assertTrue(all(hc.attempts_so_far(manifest, r["key"]) == 0 for r in rows))
        log = self.log_text()
        self.assertEqual(log.count("openalex key 2 of 2 in use"), 1)
        self.assertNotIn("quota guard", log)

    def test_switch_rows_match_unlimited_run(self) -> None:
        self.limit({})
        self.night()
        baseline = [(r["key"], r["status"], r["attempt"]) for r in self.oa_rows()]
        shutil.rmtree(self.h2)
        self.session = FakeSession()
        self.limit({self.K1: 1})
        self.night()
        self.assertEqual([(r["key"], r["status"], r["attempt"]) for r in self.oa_rows()], baseline)

    def test_both_keys_spent_trips_guard(self) -> None:
        self.limit({self.K1: 1, self.K2: 0})
        self.night()
        statuses = [r["status"] for r in self.oa_rows()]
        self.assertEqual(statuses[:2], ["hit", "rate_limited"])
        self.assertTrue(statuses[2:])
        self.assertTrue(all(s == "deferred" for s in statuses[2:]))
        self.assertEqual(len(self.oa), 3)                              # ok, 429 key 1, 429 key 2
        log = self.log_text()
        self.assertEqual(log.count("openalex key 2 of 2 in use"), 1)
        self.assertEqual(log.count("quota guard"), 1)

    def test_three_keys_log_every_switch_once(self) -> None:
        k3 = "KEYTHREE333"
        self.ENV = f"{self.K1},{self.K2},{k3}"
        self.limit({})
        self.night()
        baseline = (len(_rows(self.manifest)), self._snapshot_files())
        shutil.rmtree(self.h2)
        self.session = FakeSession()
        self.limit({self.K1: 0, self.K2: 0})
        self.night()
        self.assertEqual([(k, s) for _, k, s in self.oa[:3]], [(self.K1, 429), (self.K2, 429), (k3, 200)])
        log = self.log_text()
        self.assertEqual(log.count("openalex key 2 of 3 in use"), 1)
        self.assertEqual(log.count("openalex key 3 of 3 in use"), 1)
        self.assertNotIn("quota guard", log)
        self.assertEqual((len(_rows(self.manifest)), self._snapshot_files()), baseline)

    def test_reflection_of_key_2_aborts_clean(self) -> None:
        self.limit({self.K1: 1}, reflect_key2=True)
        with self.assertRaises(hc.SecretLeak) as raised:
            self.night()
        self.assertNotIn(self.K2, str(raised.exception))
        for path in (p for p in Path(self._tmp.name).rglob("*") if p.is_file()):
            data = path.read_bytes()
            self.assertNotIn(self.K1.encode(), data, str(path))
            self.assertNotIn(self.K2.encode(), data, str(path))


class QuotaGuardTests(ToyRoot):
    def limit_openalex_after(self, n_ok: int) -> None:
        inner = self.session.request
        self.openalex_calls = 0

        def limited(method, url, headers=None, **kwargs):
            if url.startswith("https://api.openalex.org/"):
                self.openalex_calls += 1
                if self.openalex_calls > n_ok:
                    self.session.calls.append("openalex:429")
                    response = FakeResponse(429, b"", url)
                    response.headers = {"Retry-After": "3600"}
                    return response
            return inner(method, url, headers=headers, **kwargs)

        self.session.request = limited

    def openalex_rows(self, night: int) -> list[dict]:
        return [r for r in _rows(self.manifest) if r["night"] == night and r["channel"] == "openalex"]

    def test_rate_limit_defers_later_openalex_keys(self) -> None:
        self.limit_openalex_after(1)
        self.run_night(1, date(2026, 10, 2), kinds=("endoi",))
        rows = self.openalex_rows(1)
        statuses = [r["status"] for r in rows]
        self.assertEqual(statuses[:2], ["hit", "rate_limited"])
        later = rows[2:]
        self.assertTrue(later)
        self.assertTrue(all(r["status"] == "deferred" and r["attempt"] is None for r in later))
        self.assertEqual(self.openalex_calls, 2)                       # nothing issued after the 429
        self.assertEqual(self.session.calls.count("openalex:429"), 1)
        manifest = _rows(self.manifest)
        for r in later:
            self.assertEqual(hc.attempts_so_far(manifest, r["key"]), 0)
        self.assertEqual(hc.attempts_so_far(manifest, rows[1]["key"]), 1)
        doiorg = [c for c in self.session.calls if c.startswith("doiorg:")]
        self.assertEqual(len(doiorg), 2)                               # both endoi items, incl. after the trip
        log = (self.h2 / "logs" / "night-1.log").read_text(encoding="utf-8")
        self.assertEqual(log.count("quota guard"), 1)

    def test_guard_leaves_ncl_and_doiorg_unchanged(self) -> None:
        def ncl_view() -> tuple[list[tuple], list[str]]:
            rows = [r for r in _rows(self.manifest) if r["channel"] in {"ncl", "doiorg"}]
            return ([(r["key"], r["status"], r["from_snapshot"], r["attempt"]) for r in rows],
                    [c for c in self.session.calls if not c.startswith("openalex")])

        self.run_night(1, date(2026, 10, 2))
        baseline = ncl_view()
        shutil.rmtree(self.h2)
        self.session = FakeSession()
        self.limit_openalex_after(0)
        self.run_night(1, date(2026, 10, 2))
        self.assertIn("rate_limited", {r["status"] for r in self.openalex_rows(1)})
        self.assertTrue(baseline[0])
        self.assertEqual(ncl_view(), baseline)

    def test_no_rate_limit_no_guard(self) -> None:
        self.run_night(1, date(2026, 10, 2))
        self.assertNotIn("deferred", {r["status"] for r in self.openalex_rows(1)})
        log = (self.h2 / "logs" / "night-1.log").read_text(encoding="utf-8")
        self.assertNotIn("quota guard", log)


class CliTests(unittest.TestCase):
    def test_dev_without_out_dir_and_holdout_on_standard_store_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"CITELINK_MAILTO": "toy@example.org"}):
            base = ["--splits", str(TOY / "splits.json"), "--data-root", tmp, "--night", "1"]
            self.assertEqual(hc.main(base + ["--which", "dev", "--corpus-root", f"{tmp}/snapshots"]), 2)
            self.assertEqual(hc.main(base + ["--which", "cal", "--corpus-root", f"{tmp}/snapshots"]), 2)
            self.assertEqual(
                hc.main(base + ["--which", "dev,cal", "--corpus-root", f"{tmp}/h2-corpus/snapshots"]), 2)
            self.assertFalse(any(Path(tmp).iterdir()))


if __name__ == "__main__":
    unittest.main()
