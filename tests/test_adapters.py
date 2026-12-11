from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import requests

from citelink.adapters import (
    ConfigError,
    DoiOrgAdapter,
    OpenAlexAdapter,
    RateLimiter,
    SnapshotStore,
    normalize_doi,
)


FIXTURES = Path(__file__).parent / "fixtures" / "snapshots"


class FakeResponse:
    def __init__(
        self,
        status_code: int,
        body: object = None,
        *,
        headers: dict[str, str] | None = None,
        url: str = "https://example.test/final",
    ) -> None:
        self.status_code = status_code
        self.body = body
        self.headers = headers or {}
        self.url = url

    def json(self) -> object:
        if isinstance(self.body, BaseException):
            raise self.body
        return self.body


def openalex_work(
    *,
    work_id: str = "W9000000122",
    doi: str | None = "10.9999/synthetic.paper003",
) -> dict:
    return {
        "id": f"https://openalex.org/{work_id}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "display_name": "Synthetic paper on imaginary archive gardens",
        "publication_year": 2013,
        "type": "article",
        "authorships": [
            {"author": {"display_name": "Jane Doe"}},
            {"author": {"display_name": "John Roe"}},
        ],
        "primary_location": {
            "source": {"display_name": "SYNTHETIC EXAMPLE JOURNAL"}
        },
        "ids": {"doi": f"https://doi.org/{doi}" if doi else None},
    }


class ReplayAcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        store = SnapshotStore(FIXTURES, "replay")
        self.doiorg = DoiOrgAdapter(store, session=mock.Mock())
        self.openalex = OpenAlexAdapter(store, session=mock.Mock())

    def test_a1_crossref_csl_record(self) -> None:
        result = self.doiorg.resolve("10.9999/synthetic.paper001")
        self.assertEqual(result.status, "hit")
        self.assertTrue(result.from_snapshot)
        record = result.records[0]
        self.assertEqual(
            record.title,
            "Synthetic observation of paper boats in a model classroom",
        )
        self.assertEqual(
            record.venue,
            "Journal of Synthetic Examples",
        )
        self.assertEqual(record.year, 2022)
        self.assertEqual(record.authors[0], "Example, Alice")
        self.assertEqual(record.type, "journal-article")

    def test_a2_airiti_string_year_and_literal_authors(self) -> None:
        result = self.doiorg.resolve("10.9998/imaginary.paper-bridge(gamma)")
        self.assertEqual(result.status, "hit")
        record = result.records[0]
        self.assertEqual(record.title, "合成紙船觀測案例106研究")
        self.assertEqual(record.venue, "虛構紙橋示例學刊")
        self.assertEqual(record.year, 2012)
        self.assertEqual(record.authors, ("王安和", "王松林"))

    def test_a3_malformed_doi_normalizes_to_shared_snapshot(self) -> None:
        malformed = "https://doi.org/doi.org/10.9997/imaginary.paper-boat-alpha"
        clean = "10.9997/imaginary.paper-boat-alpha"
        self.assertEqual(normalize_doi(malformed), clean)
        store = self.doiorg.store
        self.assertEqual(
            store.key("doiorg", "resolve", {"doi": clean}),
            store.key(
                "doiorg",
                "resolve",
                {"doi": normalize_doi(malformed).lower()},
            ),
        )
        malformed_result = self.doiorg.resolve(malformed)
        clean_result = self.doiorg.resolve(clean)
        self.assertEqual(malformed_result.status, "hit")
        self.assertTrue(malformed_result.records[0].metadata_available)
        self.assertEqual(malformed_result.records, clean_result.records)

    def test_a4_unknown_doi_is_no_match(self) -> None:
        result = self.doiorg.resolve("10.9999/does.not.exist.2026")
        self.assertEqual((result.status, result.http_status), ("no_match", 404))

    def test_a5_invalid_doi_is_config_error_and_has_no_key(self) -> None:
        before = set(FIXTURES.rglob("*.json"))
        result = self.doiorg.resolve("not a doi")
        self.assertEqual((result.status, result.error), ("error", "config"))
        self.assertEqual(before, set(FIXTURES.rglob("*.json")))

    def test_a6_registration_agencies(self) -> None:
        airiti = self.doiorg.registration_agency("10.9996/SYNTHETIC001")
        crossref = self.doiorg.registration_agency("10.9999/synthetic.paper001")
        self.assertEqual((airiti.status, airiti.meta["ra"]), ("hit", "Airiti"))
        self.assertEqual(
            (crossref.status, crossref.meta["ra"]), ("hit", "Crossref")
        )

    def test_a7_openalex_doi_record(self) -> None:
        result = self.openalex.by_doi("10.9999/synthetic.paper003")
        self.assertEqual(result.status, "hit")
        record = result.records[0]
        self.assertEqual(record.record_id, "openalex:W9000000122")
        self.assertEqual(record.year, 2013)
        self.assertEqual(record.venue.casefold(), "synthetic example journal")

    def test_a8_openalex_404_html_is_no_match(self) -> None:
        result = self.openalex.by_doi("10.9999/does.not.exist.2026")
        self.assertEqual((result.status, result.http_status), ("no_match", 404))
        self.assertIsNone(result.error)

    def test_a9_openalex_search_preserves_duplicate_works(self) -> None:
        result = self.openalex.search(
            title="Synthetic paper on imaginary archive gardens",
            author="Doe",
        )
        self.assertEqual(result.status, "hit")
        self.assertGreaterEqual(len(result.records), 2)
        self.assertTrue(
            all(
                record.title.casefold()
                == "synthetic paper on imaginary archive gardens"
                for record in result.records
            )
        )
        self.assertTrue(any(record.doi for record in result.records))
        self.assertTrue(any(record.doi is None for record in result.records))

    def test_a10_empty_openalex_results_are_no_match(self) -> None:
        result = self.openalex.search(title="合成紙船觀測案例023研究")
        self.assertEqual(result.status, "no_match")
        self.assertEqual(result.records, ())

    def test_a11_replay_miss_never_calls_http(self) -> None:
        session = mock.Mock()
        adapter = OpenAlexAdapter(
            SnapshotStore(FIXTURES, "replay"),
            session=session,
        )
        result = adapter.search(title="zzz never recorded")
        self.assertEqual((result.status, result.error), ("error", "snapshot_miss"))
        session.request.assert_not_called()


class TransportPolicyTests(unittest.TestCase):
    def test_a2_parentheses_are_percent_encoded_in_request_path(self) -> None:
        csl = {
            "DOI": "10.9998/imaginary.paper-bridge(gamma)",
            "title": "合成紙船觀測案例106研究",
            "container-title": "虛構紙橋示例學刊",
            "issued": {"date-parts": [["2012", "1", "1"]]},
            "author": [{"literal": "王安和"}, {"literal": "王松林"}],
            "type": "article-journal",
        }
        session = mock.Mock()
        session.request.return_value = FakeResponse(200, csl)
        with tempfile.TemporaryDirectory() as temporary:
            adapter = DoiOrgAdapter(
                SnapshotStore(Path(temporary), "record"),
                mailto="tests@example.org",
                min_interval_s=0,
                session=session,
            )
            result = adapter.resolve("10.9998/imaginary.paper-bridge(gamma)")
        self.assertEqual(result.status, "hit")
        requested_url = session.request.call_args.args[1]
        self.assertIn("paper-bridge%28gamma%29", requested_url)

    def test_a12_short_429_retries_once_then_succeeds(self) -> None:
        session = mock.Mock()
        session.request.side_effect = [
            FakeResponse(429, headers={"Retry-After": "2"}),
            FakeResponse(200, openalex_work()),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            adapter = OpenAlexAdapter(
                SnapshotStore(Path(temporary), "record"),
                mailto="tests@example.org",
                min_interval_s=0,
                session=session,
            )
            with mock.patch("citelink.adapters.base.time.sleep") as sleep:
                result = adapter.by_doi("10.9999/synthetic.paper003")
            snapshots = list(Path(temporary).rglob("*.json"))
        self.assertEqual(result.status, "hit")
        self.assertEqual(result.meta["retries"], 1)
        sleep.assert_called_once_with(2.0)
        self.assertEqual(len(snapshots), 1)

    def test_a13_long_429_is_rate_limited_and_not_recorded(self) -> None:
        session = mock.Mock()
        session.request.return_value = FakeResponse(
            429, headers={"Retry-After": "300"}
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter = OpenAlexAdapter(
                SnapshotStore(root, "record"),
                mailto="tests@example.org",
                min_interval_s=0,
                session=session,
            )
            result = adapter.by_doi("10.9999/synthetic.paper003")
            self.assertEqual(list(root.rglob("*.json")), [])
        self.assertEqual(result.status, "rate_limited")
        self.assertEqual(result.retry_after_s, 300)

    def test_a14_timeout_retries_twice_with_backoff(self) -> None:
        session = mock.Mock()
        session.request.side_effect = [
            requests.Timeout(),
            requests.Timeout(),
            requests.Timeout(),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            adapter = OpenAlexAdapter(
                SnapshotStore(Path(temporary), "record"),
                mailto="tests@example.org",
                min_interval_s=0,
                session=session,
            )
            with mock.patch("citelink.adapters.base.time.sleep") as sleep:
                result = adapter.by_doi("10.9999/synthetic.paper003")
        self.assertEqual((result.status, result.error), ("error", "timeout"))
        self.assertEqual(sleep.call_args_list, [mock.call(2.0), mock.call(4.0)])
        self.assertEqual(session.request.call_count, 3)

    def test_a15_openalex_html_200_is_bad_json(self) -> None:
        session = mock.Mock()
        session.request.return_value = FakeResponse(200, ValueError("html"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter = OpenAlexAdapter(
                SnapshotStore(root, "record"),
                mailto="tests@example.org",
                min_interval_s=0,
                session=session,
            )
            result = adapter.by_doi("10.9999/synthetic.paper003")
            self.assertEqual(list(root.rglob("*.json")), [])
        self.assertEqual((result.status, result.error), ("error", "bad_json"))

    def test_a16_rate_limiter_spaces_three_calls(self) -> None:
        limiter = RateLimiter(1.0)
        started = time.monotonic()
        limiter.wait()
        limiter.wait()
        limiter.wait()
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 1.9)

    def test_a17_mailto_required_except_in_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict(
            os.environ, {}, clear=True
        ):
            root = Path(temporary)
            with self.assertRaises(ConfigError):
                OpenAlexAdapter(SnapshotStore(root, "record"), mailto=None)
            OpenAlexAdapter(SnapshotStore(root, "replay"), mailto=None)

    def test_a18_openalex_filter_syntax_is_escaped(self) -> None:
        session = mock.Mock()
        session.request.return_value = FakeResponse(200, {"meta": {"count": 0}, "results": []})
        with tempfile.TemporaryDirectory() as temporary:
            adapter = OpenAlexAdapter(
                SnapshotStore(Path(temporary), "live"),
                mailto="tests@example.org",
                min_interval_s=0,
                session=session,
            )
            result = adapter.search(title="Ethics, cataloging: a study")
        self.assertEqual(result.status, "no_match")
        params = session.request.call_args.kwargs["params"]
        self.assertEqual(
            params["filter"],
            "title.search:Ethics  cataloging  a study",
        )
        headers = session.request.call_args.kwargs["headers"]
        self.assertEqual(
            headers["User-Agent"],
            "citelink/0.1 (mailto:tests@example.org)",
        )
        self.assertEqual(params["mailto"], "tests@example.org")
        self.assertNotIn("mailto", result.meta["final_url"])
        self.assertNotIn("tests@example.org", result.meta["final_url"])

    def test_search_404_is_error_and_is_replayable(self) -> None:
        session = mock.Mock()
        session.request.return_value = FakeResponse(404, ValueError("html"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = SnapshotStore(root, "record")
            adapter = OpenAlexAdapter(
                store,
                mailto="tests@example.org",
                min_interval_s=0,
                session=session,
            )
            result = adapter.search(title="404 search")
            replay = OpenAlexAdapter(SnapshotStore(root, "replay")).search(
                title="404 search"
            )
        self.assertEqual((result.status, result.error), ("error", "http_404"))
        self.assertEqual((replay.status, replay.error), ("error", "http_404"))
        self.assertTrue(replay.from_snapshot)


class MappingAndSnapshotTests(unittest.TestCase):
    def test_doiorg_non_json_200_is_existing_record_without_metadata(self) -> None:
        session = mock.Mock()
        session.request.return_value = FakeResponse(
            200,
            ValueError("landing page"),
            url="https://publisher.example/article",
        )
        with tempfile.TemporaryDirectory() as temporary:
            adapter = DoiOrgAdapter(
                SnapshotStore(Path(temporary), "live"),
                mailto="tests@example.org",
                min_interval_s=0,
                session=session,
            )
            result = adapter.resolve("10.1234/example")
        self.assertEqual(result.status, "hit")
        self.assertFalse(result.records[0].metadata_available)
        self.assertEqual(result.records[0].url, "https://publisher.example/article")

    def test_record_to_dict_turns_authors_into_json_list(self) -> None:
        record = OpenAlexAdapter.to_record(openalex_work())
        self.assertIsInstance(record.authors, tuple)
        self.assertIsInstance(record.to_dict()["authors"], list)

    def test_snapshot_store_never_overwrites_existing_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = SnapshotStore(Path(temporary), "record")
            query = {"doi": "10.1234/example"}
            store.put("doiorg", "resolve", query, {"status": "first"})
            store.put("doiorg", "resolve", query, {"status": "second"})
            self.assertEqual(
                store.get("doiorg", "resolve", query), {"status": "first"}
            )


if __name__ == "__main__":
    unittest.main()
