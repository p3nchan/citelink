from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from citelink.crawl import (
    BASE_URL,
    USER_AGENT,
    CrawlError,
    TdrCrawler,
    normalize_collection,
    parse_browse_page,
    parse_item_page,
    status,
)


BROWSE_HTML = """
<div class="panel-heading text-center">顯示 1 到 5 筆資料，總共 5 筆</div>
<table class="table">
<tr><td headers="t1"><em>2024</em></td><td headers="t2"><a href="/handle/123456789/101">第一篇中文題名<br>First English title</a></td></tr>
<tr><td headers="t1"><em>2024</em></td><td headers="t2"><a href="/handle/123456789/102">第二篇 &amp; 題名<br>Second title</a></td></tr>
<tr><td headers="t1"><em>2024</em></td><td headers="t2"><a href="/handle/123456789/103">第三篇題名<br>Third title</a></td></tr>
<tr><td headers="t1"><em>2024</em></td><td headers="t2"><a href="/handle/123456789/104">第四篇題名</a></td></tr>
<tr><td headers="t1"><em>2024</em></td><td headers="t2"><a href="/handle/123456789/105">第五篇題名</a></td></tr>
</table>
"""

OPEN_ITEM_HTML = """
<meta name="citation_pdf_url" content="http://tdr.lib.ntu.edu.tw/jspui/bitstream/123456789/101/1/ntu-113-1.pdf">
<a href="/bitstream/123456789/101/1/ntu-113-1.pdf">PDF</a>
<div>同意授權(全球公開)</div>
"""

UNAVAILABLE_ITEM_HTML = """
<div class="panel-heading">文件中的檔案：</div>
<div>未授權公開取用</div>
"""

RESTRICTED_LINK_HTML = """
<a href="/bitstream/123456789/103/1/ntu-113-3.pdf">PDF</a>
<div>授權僅限NTU校內IP使用（校園外請利用VPN校外連線服務）</div>
"""


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.value += seconds


class FakeResponse:
    def __init__(self, body: str | bytes, status_code: int = 200) -> None:
        self.status_code = status_code
        if isinstance(body, str):
            self.text = body
            self.content = body.encode("utf-8")
        else:
            self.content = body
            self.text = body.decode("utf-8", errors="replace")
        self.closed = False

    def iter_content(self, chunk_size: int):
        for offset in range(0, len(self.content), chunk_size):
            yield self.content[offset : offset + chunk_size]

    def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(
        self,
        routes: dict[str, list[FakeResponse] | FakeResponse],
        clock: FakeClock,
    ) -> None:
        self.headers: dict[str, str] = {}
        self.routes = {
            url: responses if isinstance(responses, list) else [responses]
            for url, responses in routes.items()
        }
        self.clock = clock
        self.calls: list[tuple[str, float, bool]] = []

    def get(self, url: str, *, timeout, stream: bool = False) -> FakeResponse:
        self.calls.append((url, self.clock(), stream))
        try:
            responses = self.routes[url]
        except KeyError as exc:
            raise AssertionError(f"unexpected request: {url}") from exc
        if not responses:
            raise AssertionError(f"route exhausted: {url}")
        return responses.pop(0)


def browse_url() -> str:
    return (
        f"{BASE_URL}/handle/123456789/5/browse"
        "?type=dateissued&value=2024&rpp=20&offset=0"
    )


class ParserTests(unittest.TestCase):
    def test_browse_parser_uses_first_language_title(self) -> None:
        items, total = parse_browse_page(BROWSE_HTML)
        self.assertEqual(total, 5)
        self.assertEqual(
            [item.handle for item in items],
            ["101", "102", "103", "104", "105"],
        )
        self.assertEqual(items[0].title, "第一篇中文題名")
        self.assertEqual(items[1].title, "第二篇 & 題名")

    def test_item_parser_uses_canonical_https_bitstream(self) -> None:
        self.assertEqual(
            parse_item_page(OPEN_ITEM_HTML, "101"),
            f"{BASE_URL}/bitstream/123456789/101/1/ntu-113-1.pdf",
        )

    def test_item_parser_rejects_restricted_link(self) -> None:
        self.assertIsNone(parse_item_page(RESTRICTED_LINK_HTML, "103"))
        self.assertIsNone(parse_item_page(UNAVAILABLE_ITEM_HTML, "102"))

    def test_collection_normalization(self) -> None:
        self.assertEqual(normalize_collection("5"), "123456789/5")
        self.assertEqual(normalize_collection("123456789/5"), "123456789/5")
        with self.assertRaises(ValueError):
            normalize_collection("bad/5")


class CrawlTests(unittest.TestCase):
    def _routes(self) -> dict[str, FakeResponse]:
        return {
            browse_url(): FakeResponse(BROWSE_HTML),
            f"{BASE_URL}/handle/123456789/101": FakeResponse(OPEN_ITEM_HTML),
            f"{BASE_URL}/bitstream/123456789/101/1/ntu-113-1.pdf": FakeResponse(
                b"%PDF-1.7\nfixture\n%%EOF\n"
            ),
            f"{BASE_URL}/handle/123456789/102": FakeResponse(UNAVAILABLE_ITEM_HTML),
            f"{BASE_URL}/handle/123456789/103": FakeResponse(RESTRICTED_LINK_HTML),
        }

    def test_run_writes_manifest_pdf_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clock = FakeClock()
            session = FakeSession(self._routes(), clock)
            crawler = TdrCrawler(
                root,
                session=session,
                clock=clock,
                sleep=clock.sleep,
            )
            report = crawler.run(collection="123456789/5", years=[2024], max_items=3)
            self.assertEqual(
                {
                    key: report[key]
                    for key in (
                        "examined",
                        "processed",
                        "skipped",
                        "downloaded",
                        "unavailable",
                        "errors",
                    )
                },
                {
                    "examined": 3,
                    "processed": 3,
                    "skipped": 0,
                    "downloaded": 1,
                    "unavailable": 2,
                    "errors": 0,
                },
            )
            self.assertEqual(session.headers["User-Agent"], USER_AGENT)
            call_times = [call[1] for call in session.calls]
            self.assertTrue(
                all(right - left >= 2.0 for left, right in zip(call_times, call_times[1:]))
            )

            manifest = root / "crawl" / "manifest.jsonl"
            entries = [
                json.loads(line)
                for line in manifest.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(entries), 3)
            self.assertEqual(
                set(entries[0]),
                {
                    "handle",
                    "collection",
                    "year",
                    "title",
                    "has_bitstream",
                    "pdf_path",
                    "sha256",
                    "fetched_at",
                    "http_status",
                },
            )
            self.assertTrue(entries[0]["has_bitstream"])
            self.assertEqual(entries[1]["has_bitstream"], False)
            self.assertEqual(entries[2]["has_bitstream"], False)
            pdf = root / entries[0]["pdf_path"]
            self.assertEqual(pdf.read_bytes()[:5], b"%PDF-")
            self.assertEqual(
                entries[0]["sha256"],
                hashlib.sha256(pdf.read_bytes()).hexdigest(),
            )

            second_clock = FakeClock()
            second_session = FakeSession({browse_url(): FakeResponse(BROWSE_HTML)}, second_clock)
            second = TdrCrawler(
                root,
                session=second_session,
                clock=second_clock,
                sleep=second_clock.sleep,
            ).run(collection="123456789/5", years=[2024], max_items=3)
            self.assertEqual(second["processed"], 0)
            self.assertEqual(second["skipped"], 3)
            self.assertEqual(second["downloaded"], 0)
            self.assertEqual(len(second_session.calls), 1)
            self.assertEqual(len(manifest.read_text(encoding="utf-8").splitlines()), 3)

            stats = status(root)
            self.assertEqual(
                {
                    key: stats[key]
                    for key in (
                        "items",
                        "open",
                        "unavailable",
                        "pdfs",
                        "missing_pdfs",
                        "invalid_pdfs",
                    )
                },
                {
                    "items": 3,
                    "open": 1,
                    "unavailable": 2,
                    "pdfs": 1,
                    "missing_pdfs": 0,
                    "invalid_pdfs": 0,
                },
            )

    def test_non_pdf_response_is_not_committed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clock = FakeClock()
            routes = self._routes()
            routes[f"{BASE_URL}/bitstream/123456789/101/1/ntu-113-1.pdf"] = FakeResponse(
                "<html>login</html>"
            )
            session = FakeSession(routes, clock)
            report = TdrCrawler(
                root,
                session=session,
                clock=clock,
                sleep=clock.sleep,
            ).run(collection="5", years=[2024], max_items=1)
            self.assertEqual((report["downloaded"], report["errors"]), (0, 1))
            self.assertFalse((root / "crawl" / "pdfs" / "101.pdf").exists())
            entry = json.loads(
                (root / "crawl" / "manifest.jsonl").read_text(encoding="utf-8")
            )
            self.assertTrue(entry["has_bitstream"])
            self.assertIsNone(entry["sha256"])

    def test_tdr_multipart_pdf_is_unwrapped_before_hashing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clock = FakeClock()
            pdf_payload = b"%PDF-1.7\r\nfixture\r\n%%EOF\r\n"
            boundary = b"----------------------------fixture"
            wrapped = (
                boundary
                + b"\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.pdf\""
                + b"\r\nContent-Type: application/octet-stream\r\n\r\n"
                + pdf_payload
                + b"\r\n"
                + boundary
                + b"--\r\n"
            )
            routes = self._routes()
            routes[
                f"{BASE_URL}/bitstream/123456789/101/1/ntu-113-1.pdf"
            ] = FakeResponse(wrapped)
            report = TdrCrawler(
                root,
                session=FakeSession(routes, clock),
                clock=clock,
                sleep=clock.sleep,
            ).run(collection="5", years=[2024], max_items=1)
            self.assertEqual((report["downloaded"], report["errors"]), (1, 0))
            pdf = root / "crawl" / "pdfs" / "101.pdf"
            self.assertEqual(pdf.read_bytes(), pdf_payload)
            entry = json.loads(
                (root / "crawl" / "manifest.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(entry["sha256"], hashlib.sha256(pdf_payload).hexdigest())

    def test_corrupt_manifest_stops_before_network(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "crawl" / "manifest.jsonl"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("not json\n", encoding="utf-8")
            clock = FakeClock()
            session = FakeSession({}, clock)
            crawler = TdrCrawler(root, session=session, clock=clock, sleep=clock.sleep)
            with self.assertRaises(CrawlError):
                crawler.run(collection="5", years=[2024], max_items=1)
            self.assertEqual(session.calls, [])


if __name__ == "__main__":
    unittest.main()
