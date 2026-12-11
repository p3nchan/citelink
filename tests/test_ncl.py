from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock
from xml.etree import ElementTree

from citelink.adapters import NclAdapter, SnapshotStore


FIXTURES = Path(__file__).parent / "fixtures" / "snapshots"
FAKE_TITLE = "合成紙船對臺北模型花園之影響ZZQX2026"
HIT_CASES = (
    ("王遠禾", 2005, "合成紙船觀測案例104研究"),
    ("王禾松", 2013, "合成紙船觀測案例206研究"),
    ("王禾雅", 2000, "博士論文合成紙船觀測案例085研究"),
)

ZERO_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<searchRetrieveResponse xmlns="http://www.loc.gov/zing/srw/">
  <version>1.2</version>
  <numberOfRecords>0</numberOfRecords>
</searchRetrieveResponse>
"""

HIT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<searchRetrieveResponse xmlns="http://www.loc.gov/zing/srw/">
  <version>1.2</version>
  <numberOfRecords>1</numberOfRecords>
  <records>
    <record>
      <recordData>
        <record xmlns="http://www.loc.gov/MARC21/slim">
          <leader>00000nam a2200000 i 4500</leader>
          <controlfield tag="001">9912345678901234</controlfield>
          <datafield tag="100" ind1="1" ind2=" ">
            <subfield code="a">王|小明,</subfield>
          </datafield>
          <datafield tag="245" ind1="1" ind2="0">
            <subfield code="a">臺灣研究 /</subfield>
            <subfield code="b">資料與方法 =</subfield>
            <subfield code="c">王小明[撰]</subfield>
          </datafield>
          <datafield tag="264" ind1=" " ind2="1">
            <subfield code="c">民110.06[2021.06]</subfield>
          </datafield>
          <datafield tag="502" ind1=" " ind2=" ">
            <subfield code="a">碩士論文--國立臺灣大學圖書資訊學系</subfield>
          </datafield>
        </record>
      </recordData>
    </record>
  </records>
</searchRetrieveResponse>
""".encode()


class FakeXmlResponse:
    def __init__(
        self,
        content: bytes,
        *,
        status_code: int = 200,
        url: str = "https://ap01.alma.exlibrisgroup.com/view/sru/886NCL_INST",
    ) -> None:
        self.status_code = status_code
        self.content = content
        self.headers: dict[str, str] = {}
        self.url = url

    def json(self) -> object:
        raise ValueError("XML response")


class ReplayNclAcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = mock.Mock()
        self.adapter = NclAdapter(
            SnapshotStore(FIXTURES, "replay"),
            session=self.session,
        )

    def test_n1_required_title_hits(self) -> None:
        for author, year, title in HIT_CASES:
            with self.subTest(title=title):
                result = self.adapter.search(title=title, author=author, year=year)
                self.assertEqual(result.status, "hit")
                self.assertTrue(result.from_snapshot)
                self.assertEqual(result.meta["hit_rung"], "title_words")
                record = result.records[0]
                self.assertIn(title, record.title or "")
                self.assertIn(author, record.authors)
                self.assertEqual(record.year, year)
                self.assertEqual(record.type, "thesis")
                self.assertTrue(record.raw["is_thesis"])
                self.assertTrue(record.record_id.startswith("ncl:"))

    def test_n2_fake_title_is_no_match_after_all_three_rungs(self) -> None:
        result = self.adapter.search(title=FAKE_TITLE)
        self.assertEqual(result.status, "no_match")
        self.assertTrue(result.from_snapshot)
        self.assertEqual(
            [step["rung"] for step in result.meta["trail"]],
            ["title_words", "title_exact", "title_exact_tai_variant"],
        )
        self.assertTrue(all(step["from_snapshot"] for step in result.meta["trail"]))

    def test_n3_author_only_uses_surname_space(self) -> None:
        result = self.adapter.search(author="王遠禾")
        self.assertEqual(result.status, "hit")
        self.assertGreaterEqual(len(result.records), 1)
        self.assertEqual(result.meta["trail"][0]["cql"], 'alma.creator="王 遠禾"')
        self.assertTrue(any("王遠禾" in record.authors for record in result.records))

    def test_n4_replay_never_calls_http(self) -> None:
        self.adapter.search(title=HIT_CASES[0][2])
        self.session.request.assert_not_called()


class NclTransportAndMappingTests(unittest.TestCase):
    def adapter_for(self, session: mock.Mock) -> tuple[NclAdapter, tempfile.TemporaryDirectory]:
        temporary = tempfile.TemporaryDirectory()
        adapter = NclAdapter(
            SnapshotStore(Path(temporary.name), "live"),
            mailto="tests@example.org",
            session=session,
        )
        adapter.rate_limiter.wait = mock.Mock()
        return adapter, temporary

    def test_query_ladder_and_utf8_params(self) -> None:
        session = mock.Mock()
        session.request.side_effect = [
            FakeXmlResponse(ZERO_XML),
            FakeXmlResponse(ZERO_XML),
            FakeXmlResponse(HIT_XML),
        ]
        adapter, temporary = self.adapter_for(session)
        self.addCleanup(temporary.cleanup)

        result = adapter.search(title="臺灣研究：副題")

        self.assertEqual(result.status, "hit")
        self.assertEqual(result.meta["hit_rung"], "title_exact_tai_variant")
        self.assertEqual(session.request.call_count, 3)
        queries = [
            call.kwargs["params"]["query"] for call in session.request.call_args_list
        ]
        self.assertEqual(
            queries,
            [
                'alma.title all "臺灣研究 副題"',
                'alma.title="臺灣研究"',
                'alma.title="台灣研究"',
            ],
        )
        self.assertTrue(all(isinstance(query, str) for query in queries))
        params = session.request.call_args.kwargs["params"]
        self.assertEqual(params["recordSchema"], "marcxml")
        self.assertEqual(params["maximumRecords"], 10)

    def test_title_hit_does_not_issue_author_search(self) -> None:
        session = mock.Mock()
        session.request.return_value = FakeXmlResponse(HIT_XML)
        adapter, temporary = self.adapter_for(session)
        self.addCleanup(temporary.cleanup)

        result = adapter.search(title="臺灣研究", author="王小明")

        self.assertEqual(result.status, "hit")
        self.assertEqual(session.request.call_count, 1)
        self.assertNotIn("creator", session.request.call_args.kwargs["params"]["query"])

    def test_title_miss_falls_back_to_exact_author(self) -> None:
        session = mock.Mock()
        session.request.side_effect = [
            FakeXmlResponse(ZERO_XML),
            FakeXmlResponse(ZERO_XML),
            FakeXmlResponse(HIT_XML),
        ]
        adapter, temporary = self.adapter_for(session)
        self.addCleanup(temporary.cleanup)

        result = adapter.search(title="不存在的題名", author="歐陽小明")

        self.assertEqual(result.status, "hit")
        self.assertEqual(result.meta["hit_rung"], "author_exact")
        self.assertEqual(
            session.request.call_args.kwargs["params"]["query"],
            'alma.creator="歐陽 小明"',
        )

    def test_marc_mapping(self) -> None:
        marc = ElementTree.fromstring(HIT_XML).find(
            ".//{http://www.loc.gov/MARC21/slim}record"
        )
        assert marc is not None
        record = NclAdapter.to_record(marc)
        self.assertEqual(record.record_id, "ncl:9912345678901234")
        self.assertEqual(record.title, "臺灣研究 資料與方法")
        self.assertEqual(record.raw["titles"], ["臺灣研究", "資料與方法"])
        self.assertEqual(record.authors, ("王小明",))
        self.assertEqual(record.year, 2021)
        self.assertEqual(record.venue, "國立臺灣大學圖書資訊學系")
        self.assertEqual(record.type, "thesis")
        self.assertIn("docid=alma9912345678901234", record.url or "")

    def test_marc_fallbacks_and_year_forms(self) -> None:
        template = """<record xmlns="http://www.loc.gov/MARC21/slim">
          <controlfield tag="001">{identifier}</controlfield>
          <datafield tag="245"><subfield code="a">題名 /</subfield>
            <subfield code="c">李小華撰</subfield></datafield>
          <datafield tag="{year_tag}"><subfield code="c">{year}</subfield></datafield>
          <datafield tag="710"><subfield code="a">國立測試大學</subfield></datafield>
        </record>"""
        cases = (
            ("民98.06", "260", 2009),
            ("民86", "260", 1997),
            ("2019.07", "264", 2019),
            ("2012[民101]", "260", 2012),
        )
        for index, (raw_year, tag, expected) in enumerate(cases):
            with self.subTest(raw_year=raw_year):
                marc = ElementTree.fromstring(
                    template.format(
                        identifier=f"99{index}",
                        year_tag=tag,
                        year=raw_year,
                    )
                )
                record = NclAdapter.to_record(marc)
                self.assertEqual(record.authors, ("李小華",))
                self.assertEqual(record.year, expected)
                self.assertEqual(record.venue, "國立測試大學")
                self.assertEqual(record.type, "thesis")

    def test_diagnostics_and_bad_xml_are_errors(self) -> None:
        diagnostic = b"""<searchRetrieveResponse xmlns="http://www.loc.gov/zing/srw/">
          <diagnostics><diagnostic><message>Unsupported query</message></diagnostic></diagnostics>
        </searchRetrieveResponse>"""
        for content, expected in (
            (diagnostic, "sru_diagnostic"),
            (b"<html>not closed", "bad_xml"),
        ):
            with self.subTest(expected=expected):
                session = mock.Mock()
                session.request.return_value = FakeXmlResponse(content)
                adapter, temporary = self.adapter_for(session)
                try:
                    result = adapter.search(author="王遠禾")
                finally:
                    temporary.cleanup()
                self.assertEqual((result.status, result.error), ("error", expected))

    def test_institution_and_rate_limit_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            adapter = NclAdapter(
                SnapshotStore(Path(temporary), "replay"),
                institution_code="886NCL_NBINET",
            )
            self.assertTrue(adapter.endpoint.endswith("/886NCL_NBINET"))
            self.assertEqual(adapter.rate_limiter.min_interval_s, 1.0)
            with self.assertRaises(ValueError):
                NclAdapter(
                    SnapshotStore(Path(temporary), "replay"),
                    min_interval_s=0.99,
                )


if __name__ == "__main__":
    unittest.main()
