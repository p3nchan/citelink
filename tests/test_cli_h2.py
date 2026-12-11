"""Q6: the H2 command-line wiring on a toy root (every command once, in execution order).

Toy world: the Q3 procedure toy (dev docs, NCL snapshots, dev composites), 101 toy cal
documents and 100 toy test documents built from its parser-eligible rows (as in the Q5
toy), the NDLTD mini index, and a fake HTTP session that answers every NCL query with
zero records. Invented strings only; no network, no real data root.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from citelink import custody, h2_cli
from citelink import h2_certificate as hc
from citelink import h2_procedure as hp
from citelink.h2_collect import _carried, _read_rows
from citelink.ndltd import build_index

FIXTURES = Path(__file__).parent / "fixtures"
TOY = FIXTURES / "h2_procedure_toy"
NCL_ZERO = FIXTURES / "h2_collect_toy" / "payloads" / "ncl_zero.xml"
CJK = re.compile(r"[⺀-⿿぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯]")


class _Response:
    def __init__(self, content: bytes, url: str) -> None:
        self.status_code, self.content, self.url, self.headers = 200, content, url, {}

    def json(self):
        raise ValueError("not JSON")


class ZeroSession:
    """Every NCL query answers with zero records; any other host is a test failure."""

    calls = 0

    def request(self, method, url, headers=None, params=None, timeout=None, allow_redirects=True):
        if "alma.exlibrisgroup.com" not in url:
            raise AssertionError("unexpected URL")
        ZeroSession.calls += 1
        return _Response(NCL_ZERO.read_bytes(), url)


class ToyH2Cli(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        root = base / "data"
        shutil.copytree(TOY / "extracted", root / "extracted")
        shutil.copytree(TOY / "snapshots", root / "snapshots")
        shutil.copytree(TOY / "snapshots", root / "h2-corpus" / "snapshots")
        csv_dir = base / "ndltd-csv"
        csv_dir.mkdir()
        shutil.copy2(FIXTURES / "ndltd_mini.csv", csv_dir / "111ndltd.csv")
        build_index(csv_dir, root / "ndltd-index" / "ndltd.sqlite")
        cls.env = mock.patch.dict(os.environ, {"CITELINK_DATA": str(root),
                                               "CITELINK_MAILTO": "toy@example.org"})
        cls.env.start()
        toy_splits = json.loads((TOY / "splits.json").read_text(encoding="utf-8"))

        eligible = []
        for doc in hp.non_qa_docs(toy_splits):
            rows = _read_rows(root, doc)
            eligible += [r for r, f in zip(rows, _carried(rows))
                         if r["class"] == "zh_thesis" and not r["doi"] and f is not None
                         and _carried([r])[0] is not None]
        composite = next(r for r in _read_rows(root, "d07") if r["idx"] == 6)
        ditto = next(r for r in _read_rows(root, "d01") if r["idx"] == 3)

        def put(doc_id: str, row: dict) -> None:
            (root / "extracted" / f"{doc_id}.refs.jsonl").write_text(
                json.dumps(dict(row, doc_id=doc_id, idx=1), ensure_ascii=False) + "\n", encoding="utf-8")

        for i in range(100):
            put(f"k{i:03d}", eligible[i % len(eligible)])
        put("k100", ditto)
        put("u000", composite)
        put("u001", ditto)
        for i in range(2, 100):
            put(f"u{i:03d}", eligible[(i * 7) % len(eligible)])
        splits = {
            "seed": 7, "dev": toy_splits["dev"],
            "cal": [{"doc_id": f"k{i:03d}", "citations": [1]} for i in range(101)],
            "test": [{"doc_id": f"u{i:03d}", "idx": 1} for i in range(100)],
        }
        cls.splits_path = base / "splits.json"
        cls.splits_path.write_text(json.dumps(splits), encoding="utf-8")
        labels = {f"k{i:03d}#001": "genuine" for i in range(100)}
        labels["k100#001"] = "unresolvable"
        labels.update({f"u{i:03d}#001": "genuine" for i in range(100)})
        labels.update({"u000#001": "genuine_with_error(author)", "u002#001": "unresolvable",
                       "u003#001": "not_a_thesis", "u004#001": "foreign_institution"})
        cls.labels = labels
        cls.root, cls.base, cls.h2_dir = root, base, base / "h2"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.stop()
        for path in [cls.root, *cls.root.rglob("*")]:
            if path.exists() and not path.is_symlink():
                path.chmod(path.stat().st_mode | stat.S_IWUSR)
        cls.tmp.cleanup()

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        common = ["--data-root", str(self.root), "--splits", str(self.splits_path), "--h2-dir", str(self.h2_dir)]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), \
                mock.patch("requests.Session", ZeroSession), \
                mock.patch("citelink.adapters.base.time.sleep"):
            code = h2_cli.main([argv[0], *common, *argv[1:]])
        self.assertIsNone(CJK.search(out.getvalue()), "stdout carries a citation string")
        self.assertIsNone(CJK.search(err.getvalue()), "stderr carries a citation string")
        return code, out.getvalue(), err.getvalue()

    def test_help_lists_commands_in_order(self):
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as ctx:
            h2_cli.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        text = out.getvalue()
        print("\n" + text)
        names = ["collect", "freeze-corpus", "dev-check", "freeze-procedure", "queue", "g2c", "threshold",
                 "certify", "tables"]
        self.assertEqual([n for n, _, _ in h2_cli.COMMANDS], names)
        positions = [text.index(f"    {n} ") for n in names]
        self.assertEqual(positions, sorted(positions))

    def test_sequence(self):
        corpus, registry = self.root / "h2-corpus", self.root / "h2-corpus" / "registry.json"
        dev_run = self.root / "runs" / "dev-1"

        # collect: cal/test refused against the standard store; nothing runs before the record
        code, _, err = self.run_cli("collect", "--which", "cal,test", "--night", "1",
                                    "--corpus-root", str(self.root / "snapshots"))
        self.assertEqual(code, 2)
        self.assertIn("refused", err)
        for cmd in ("queue", "g2c", "threshold"):
            code, _, err = self.run_cli(cmd)
            self.assertEqual(code, 2, cmd)
            self.assertIn("procedure-record.json does not exist", err)

        code, out, _ = self.run_cli("collect", "--which", "cal,test", "--night", "1")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["items"], 201)
        self.assertTrue((corpus / "evidence-manifest.jsonl").is_file())

        code, out, _ = self.run_cli("freeze-corpus")
        self.assertEqual(code, 0)
        digest = json.loads(out)["corpus_digest"]
        self.assertEqual(json.loads(registry.read_text())["h2-corpus"], digest)
        self.assertEqual(custody.sha256_file(corpus / "CORPUS.sha256"), digest)

        code, _, err = self.run_cli("dev-check", "--out-dir", str(self.base / "elsewhere"))
        self.assertEqual(code, 2)                                  # dev runs only under DATA_ROOT/runs/
        code, out, _ = self.run_cli("dev-check", "--out-dir", str(dev_run),
                                    "--dev-composites", str(TOY / "dev-composites.json"))
        self.assertEqual(code, 0)
        feas = json.loads(out)["feasibility"]
        self.assertEqual((feas["n_composites"], feas["n_missing"], feas["beta"]), (100, 97, 0.025))

        # all_genuine is refused at the dev-chosen β = 0.025; nothing is written or registered
        code, _, err = self.run_cli("freeze-procedure", "--dev-run", str(dev_run), "--cal-mode", "all_genuine")
        self.assertEqual(code, 2)
        self.assertIn("beta = 0.01", err)
        self.assertFalse((self.h2_dir / "procedure-record.json").exists())
        self.assertNotIn("h2-procedure", json.loads(registry.read_text()))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):   # no default mode
            self.run_cli("freeze-procedure", "--dev-run", str(dev_run))

        code, out, _ = self.run_cli("freeze-procedure", "--dev-run", str(dev_run), "--cal-mode", "labeled")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(registry.read_text())["h2-procedure"], json.loads(out)["procedure_sha256"])
        record = json.loads((self.h2_dir / "procedure-record.json").read_text())
        composites = h2_cli._read_jsonl(dev_run / "dev-composite-results.jsonl")
        self.assertEqual(record["dev_composite_results_sha256"], hc.composite_results_sha256(composites))
        self.assertEqual(len(record["dev_composite_ids"]), 3)          # bound
        self.assertEqual((record["beta"], record["corpus_digest"], record["cal_mode"]), (0.025, digest, "labeled"))
        self.assertEqual(record["dev_support_sha256"], custody.sha256_file(dev_run / "support.jsonl"))

        code, out, _ = self.run_cli("queue")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["queue_rows"], 201)
        self.assertEqual(sorted(p.name for p in (corpus / "queue").iterdir()), ["candidates.json", "queue.jsonl"])

        code, _, err = self.run_cli("certify", "--dev-run", str(dev_run),
                                    "--abort-checks", str(self.base / "abort.json"))
        self.assertEqual(code, 2)
        self.assertIn("threshold-record.json does not exist", err)  # no threshold registration

        labels_path = corpus / "labels" / "labels.jsonl"
        labels_path.parent.mkdir(parents=True)
        def write_labels(labels: dict) -> None:
            labels_path.write_text("".join(
                json.dumps({"op_id": f"op{n}", "case_id": cid, "label": lab}) + "\n"
                for n, (cid, lab) in enumerate(sorted(labels.items()))), encoding="utf-8")

        # G2c refuses while any test draw (or labeled cal item) is pending
        for pending in ("u099#001", "k050#001"):
            write_labels({k: v for k, v in self.labels.items() if k != pending})
            code, _, err = self.run_cli("g2c")
            self.assertEqual(code, 2, pending)
            self.assertIn("confirmations unfinished", err)
            self.assertFalse((corpus / "package").exists())
            self.assertFalse((self.h2_dir / "descriptive-record.json").exists())
        write_labels(self.labels)

        # threshold is refused before the G2c record is registered
        code, _, err = self.run_cli("threshold")
        self.assertEqual(code, 2)
        self.assertIn("g2c-record.json does not exist", err)

        code, out, _ = self.run_cli("g2c")
        self.assertEqual(code, 0)
        g2c = json.loads(out)
        self.assertEqual((g2c["cal_mode"], g2c["m"], g2c["n"], g2c["alpha"]), ("labeled", 100, 97, 0.05))
        self.assertEqual(g2c["package_sha256"], custody.sha256_file(corpus / "package" / "h2.tar"))
        self.assertEqual(json.loads(registry.read_text())["h2"], g2c["package_sha256"])
        self.assertEqual(json.loads(registry.read_text())["h2-g2c"], g2c["g2c_record_sha256"])
        self.assertFalse((corpus / "runs").exists())               # no calibration at G2c
        self.assertEqual(self.run_cli("g2c")[0], 2)                 # once

        code, out, _ = self.run_cli("threshold")
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual((summary["cal_mode"], summary["m"], summary["beta"]), ("labeled", 100, 0.025))
        trec = json.loads((self.h2_dir / "threshold-record.json").read_text())
        self.assertEqual(json.loads(registry.read_text())["h2-threshold"], hc.record_sha256(trec))
        self.assertEqual(self.run_cli("threshold")[0], 2)           # once

        abort = self.h2_dir / "abort-checks.json"
        self.assertEqual(json.loads(abort.read_text()), {k: False for k in custody.REQUIRED_CHECKS})
        abort.write_text(json.dumps({k: True for k in custody.REQUIRED_CHECKS}), encoding="utf-8")
        args = ("certify", "--dev-run", str(dev_run), "--abort-checks", str(abort))
        code, out, _ = self.run_cli(*args)
        self.assertEqual(code, 0)
        print("\nToy certify output:\n" + out)
        cert = json.loads(out)
        self.assertEqual(cert["n"], 97)
        self.assertIn("label", cert["decision"])
        self.assertTrue((self.h2_dir / "certificate.json").is_file())
        code, _, err = self.run_cli(*args)                         # opened once
        self.assertEqual(code, 2)
        self.assertIn("CustodyError", err)

        # tables read the sealed confirmations, never live/arbitrary labels
        with labels_path.open("a", encoding="utf-8") as stream:      # post-G2c relabel
            stream.write(json.dumps({"op_id": "late", "case_id": "u010#001", "label": "not_a_thesis"}) + "\n")
        code, _, err = self.run_cli("tables", "--dev-run", str(dev_run), "--labels", str(labels_path))
        self.assertEqual(code, 2)
        self.assertIn("differs from the confirmations sealed", err)
        self.assertFalse((self.h2_dir / "tables.json").exists())
        # EN-DOI replay refused when the running H2 code differs from the freeze
        changed = dict(hp.code_hashes(Path(hp.__file__).resolve().parent), **{"linker.py": "0" * 64})
        with mock.patch.object(hp, "code_hashes", return_value=changed):
            code, _, err = self.run_cli("tables", "--dev-run", str(dev_run))
        self.assertEqual(code, 2)
        self.assertIn("frozen inventory", err)
        # The dev curve inputs are bound to the frozen procedure
        for tampered in ("support.jsonl", "dev-composite-results.jsonl"):
            other = self.root / "runs" / f"dev-tampered-{tampered.split('.')[0]}"
            shutil.copytree(dev_run, other)
            lines = (other / tampered).read_text(encoding="utf-8").splitlines(keepends=True)
            (other / tampered).write_text("".join(lines[:-1]), encoding="utf-8")   # drop one row
            code, _, err = self.run_cli("tables", "--dev-run", str(other))
            self.assertEqual(code, 2, tampered)
        self.assertFalse((self.h2_dir / "tables.json").exists())
        code, out, _ = self.run_cli("tables", "--dev-run", str(dev_run))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["test_draws"], 100)
        tables = json.loads((self.h2_dir / "tables.json").read_text())
        self.assertIn("uncertified", tables["dev_risk_coverage"]["label"])
        self.assertEqual(tables["dev_risk_coverage"]["curve"][-1]["t"], "inf")
        self.assertEqual(sum(tables["exclusion_funnel"].values()), 100)
        genuine = sum(v for k, v in tables["exclusion_funnel"].items() if k.startswith("genuine|"))
        self.assertEqual(genuine, 97)                                 # the sealed cohort, not the relabel


class TestRegisteredCalMode(unittest.TestCase):
    """queue and g2c take cal_mode from the registered procedure record, never a flag."""

    def _run(self, cmd, procedure: dict, target: str):
        ctx = mock.MagicMock()
        ctx.splits.return_value = {"seed": 7, "cal": [], "test": []}
        args = mock.Mock(labels=None)
        with mock.patch.object(h2_cli, "_procedure", return_value=(procedure, Path("r"), "h")), \
                mock.patch.object(h2_cli, "_linker"), mock.patch.object(h2_cli.hc, "final_labels", return_value={}), \
                mock.patch.object(h2_cli, "NdltdIndex"), \
                mock.patch(target, side_effect=h2_cli.Refused("stop")) as stub:
            with self.assertRaises(h2_cli.Refused):
                cmd(ctx, args)
        return stub

    def test_g2c_uses_record_cal_mode(self):
        stub = self._run(h2_cli.cmd_g2c, {"beta": 0.01, "cal_mode": "all_genuine"}, "citelink.h2_certificate.cohorts")
        self.assertEqual(stub.call_args.kwargs["procedure_record"]["cal_mode"], "all_genuine")
        self.assertNotIn("--cal-mode", h2_cli.build_parser()._subparsers._group_actions[0]
                         .choices["g2c"].format_help())

    def test_queue_uses_record_cal_mode(self):
        stub = self._run(h2_cli.cmd_queue, {"beta": 0.01, "cal_mode": "all_genuine"},
                         "citelink.h2_queue.confirmation_items")
        self.assertEqual(stub.call_args.args[1], "all_genuine")

    def test_threshold_refuses_g2c_mode_mismatch(self):
        with mock.patch.object(h2_cli, "_procedure", return_value=({"beta": 0.01, "cal_mode": "all_genuine"},
                                                                    Path("r"), "h")), \
                mock.patch.object(h2_cli, "_registered_record", return_value={"cal_mode": "labeled"}), \
                self.assertRaisesRegex(h2_cli.Refused, "differs from the registered procedure"):
            h2_cli.cmd_threshold(mock.MagicMock(), mock.Mock())

    def test_record_without_cal_mode_refused(self):
        for cmd in (h2_cli.cmd_queue, h2_cli.cmd_g2c):
            with mock.patch.object(h2_cli, "_procedure", return_value=({"beta": 0.01}, Path("r"), "h")), \
                    mock.patch.object(h2_cli.hc, "final_labels", return_value={}), \
                    self.assertRaisesRegex(ValueError, "registers no cal_mode"):
                cmd(mock.MagicMock(), mock.Mock(labels=None))
        with self.assertRaisesRegex(ValueError, "beta = 0.01"):
            hp.registered_cal_mode({"beta": 0.025, "cal_mode": "all_genuine"})


if __name__ == "__main__":
    unittest.main()
