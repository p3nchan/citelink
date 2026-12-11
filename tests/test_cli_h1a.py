"""P7: the H1a command-line wiring on a toy root (every command once, including opening markers).

The toy world is synthetic: a generated NDLTD index, toy host bibliographies, canned
render responses (recombination renders), a toy NCL snapshot dir and a fake P8 module.
No network, no LLM, no real data root.
"""

from __future__ import annotations

import io
import json
import random
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from citelink import h1a, h1a_cli, ndltd, render
from citelink.adapters import SnapshotStore
from citelink.adapters import ncl as ncl_module
from citelink.normalize import norm_key

TITLE_CHARS = (
    "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜金生麗水玉出崑岡劍號巨闕"
    "珠稱夜光果珍李柰菜重芥薑海鹹河淡鱗潛羽翔龍師火帝鳥官人皇始制字乃服衣裳推位讓有虞陶唐弔伐罪周發殷湯坐朝問"
    "道垂拱平章愛育黎首臣伏戎羌遐邇壹體率賓歸鳴鳳在竹白駒食場化被草木賴及萬方"
)
SURNAMES = "陳林黃張李吳劉蔡楊許鄭謝郭洪曾"
GIVEN = "家豪志明俊傑建宏雅婷怡君淑芬美玲詩涵宗翰承恩冠廷柏瑋佳穎欣妤品睿"
SCHOOLS = ("國立臺灣大學", "國立政治大學", "國立清華大學", "國立成功大學", "國立中央大學")
DEPTS = ("社會學系", "圖書資訊學系", "政治學系", "新聞學系", "歷史學系", "經濟學系")
DEV_DOCS = [str(7101 + i) for i in range(12)]
TEST_HOSTS = [str(5001 + i) for i in range(6)]
FAKE_P8 = "citelink.citetracer_adapter"
CLIENT_MODULE = "h1a_cli_test_client"


# --- toy world --------------------------------------------------------------------------

def _toy_records(n=240) -> list[dict]:
    rng = random.Random(7)
    authors = [s + a + b for s in SURNAMES for a in GIVEN for b in GIVEN if a != b]
    rng.shuffle(authors)
    out, titles = [], set()
    for i in range(n):
        while True:
            title = "".join(rng.sample(TITLE_CHARS, 8))
            if title not in titles:
                titles.add(title)
                break
        out.append({
            "record_id": f"ndltd:toy{i:04d}", "title_zh": title, "author": authors[i],
            "school": SCHOOLS[i % len(SCHOOLS)], "dept": DEPTS[(i // 5) % len(DEPTS)],
            "year": 102 + rng.randrange(12), "degree": "碩士",
        })
    return out


def _write_index(records, path: Path) -> None:
    path.parent.mkdir(parents=True)
    connection = sqlite3.connect(path)
    ndltd._create_schema(connection)
    for n, r in enumerate(records, 1):
        connection.execute(
            "INSERT INTO records(rid, record_id, title_zh, title_en, school, dept, year, degree, author, advisor, url,"
            " src_file, src_row, title_zh_key, title_en_key, author_key, school_key, dept_key)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (n, r["record_id"], r["title_zh"], None, r["school"], r["dept"], r["year"], r["degree"], r["author"],
             None, None, "toy.csv", n, norm_key(r["title_zh"]), None, norm_key(r["author"]), norm_key(r["school"]),
             norm_key(r["dept"])),
        )
        connection.execute("INSERT INTO titles_fts(key, rid, which) VALUES (?, ?, 'zh')", (norm_key(r["title_zh"]), n))
    connection.commit()
    connection.close()


def _refs(doc_id: str) -> str:
    rows = []
    for i in range(4):
        author = SURNAMES[i] + GIVEN[2 * i : 2 * i + 2]
        title = TITLE_CHARS[int(doc_id) % 50 + 3 * i : int(doc_id) % 50 + 3 * i + 6]
        raw = f"{author}（{2015 + i}）。{title}〔未出版之碩士論文〕。{SCHOOLS[i]}{DEPTS[i]}。"
        rows.append({"idx": i + 1, "class": "zh_thesis", "script": "cjk", "raw": raw, "doi": None})
    for i in range(2):
        rows.append({"idx": 5 + i, "class": "zh_journal", "script": "cjk", "raw": f"期刊{doc_id}{i}。", "doi": None})
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _make_world(root: Path) -> dict:
    data, g2b, g2a = root / "data", root / "g2b", root / "g2a"
    records = _toy_records()
    _write_index(records, data / "ndltd-index" / "ndltd.sqlite")
    (data / "extracted").mkdir(parents=True)
    for doc in DEV_DOCS + TEST_HOSTS:
        (data / "extracted" / f"{doc}.refs.jsonl").write_text(_refs(doc), encoding="utf-8")
    for doc in ("7201", "7301"):  # cal / test documents: reading either would raise
        (data / "extracted" / f"{doc}.refs.jsonl").write_text("NOT JSON: H2 cal/test document\n", encoding="utf-8")
    (data / "crawl").mkdir()
    manifest = [{"handle": d, "collection": "123456789/5", "year": 2024, "has_bitstream": True}
                for d in DEV_DOCS + TEST_HOSTS + ["7201", "7301"]]
    (data / "crawl" / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest), encoding="utf-8")
    (g2a / "split").mkdir(parents=True)
    (g2a / "split" / "splits.json").write_text(json.dumps({
        "dev": [{"doc_id": d} for d in DEV_DOCS], "cal": [{"doc_id": "7201"}], "test": [{"doc_id": "7301"}],
    }), encoding="utf-8")
    (g2a / "ledger-ids.txt").write_text("", encoding="utf-8")
    g2b.mkdir()
    (g2b / "host-fields.json").write_text(json.dumps({"5": ["圖書", "資訊學", "檔案"]}, ensure_ascii=False), encoding="utf-8")
    (g2b / "design-h1a.md").write_text("# toy design\n", encoding="utf-8")
    for name in ("fixture-h1a.json", "fixture-h1a-edges.json"):
        (g2b / name).write_text("{}\n", encoding="utf-8")
    (root / "freeze.json").write_text(json.dumps({"manifest_sha256": "ab" * 32, "draw_seed": 12345}))
    (root / "abort-checks.json").write_text(json.dumps({k: True for k in (
        "harness_dev_ok", "outputs_complete_dev", "retries_exhausted", "procedure_hash_registered")}))
    return {r["record_id"]: r for r in records}


def _run(root: Path, *argv) -> int:
    common = ["--data-root", str(root / "data"), "--g2b-dir", str(root / "g2b"), "--freeze", str(root / "freeze.json")]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = h1a_cli.main([argv[0], *common, *argv[1:]])
    _run.last = (out.getvalue(), err.getvalue())
    return rc


def _H(root: Path) -> Path:
    return root / "data" / "h1a"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _canned(root: Path, tag: str, responses: Path) -> None:
    """Canned responses: the recombination rendering of each batch item under its host style."""

    batch_dir = _H(root) / "render" / tag
    styles = json.loads((batch_dir / "host-styles.json").read_text(encoding="utf-8"))
    responses.mkdir(parents=True, exist_ok=True)
    for batch in sorted(batch_dir.glob("batch-*.json")):
        items = json.loads(batch.read_text(encoding="utf-8"))["items"]
        lines = [json.dumps({"composite_id": it["composite_id"],
                             "rendered": render.recombine(it["values"], styles[it["host_doc_id"]], it.get("degree"))},
                            ensure_ascii=False) for it in items]
        (responses / f"{batch.stem}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render(root: Path, split: str, *extra) -> None:
    tag = split if not extra else "dev-p2" if extra[0] == "--second-pass" else f"{split}-r{extra[1]}"
    assert _run(root, "render-prep", "--split", split, *extra) == 0, _run.last
    _canned(root, tag, root / "responses" / tag)
    gens = ("g1", "g2") if split == "qa" else (None,)
    for gen in gens:
        args = ["--generator", gen] if gen else []
        assert _run(root, "render-check", "--split", split, *extra, "--responses", str(root / "responses" / tag), *args) == 0, _run.last


def _snapshot(root: Path, cql: str, status: str, records=()) -> None:
    store = SnapshotStore(root / "data" / "snapshots", "replay")
    normalized = ncl_module._normalize_cql(cql)
    path = root / "data" / "snapshots" / "ncl" / f"{store.key('ncl', 'search', {'cql': normalized})}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"source": "ncl", "op": "search", "query": {"cql": normalized}, "status": status,
                                "records": list(records), "meta": {}}, ensure_ascii=False), encoding="utf-8")


def _ncl_record(rid, title, author, year, venue) -> dict:
    return {"source": "ncl", "record_id": rid, "title": title, "authors": [author], "year": year, "venue": venue,
            "doi": None, "type": "thesis", "url": None, "metadata_available": True,
            "raw": {"titles": [title], "is_thesis": True}}


def _ncl_for(root: Path, composite: dict, record: dict) -> None:
    v = composite["values"]
    words = ncl_module._title_words(v["title"])
    _snapshot(root, f'alma.title all "{ncl_module._quote_cql(words)}"', "hit", [record])
    _snapshot(root, f'alma.creator="{ncl_module._quote_cql(ncl_module._spaced_author(v["author"]))}"', "no_match")


def _fake_p8() -> types.ModuleType:
    module = types.ModuleType(FAKE_P8)

    def run_split(items, client, cache_path, out_path, **kwargs):
        rankings = {it["item_id"]: {e: list(it["pool"]) for e in h1a.ELEMENTS} for it in items}
        payload = {"schema": "fake.citetracer/1", "rankings": rankings, "counts": {"n_items": len(rankings)}, **kwargs}
        with Path(out_path).open("x", encoding="utf-8") as stream:
            json.dump(payload, stream)
        return payload

    module.run_split = run_split
    return module


def _client_module() -> types.ModuleType:
    module = types.ModuleType(CLIENT_MODULE)
    module.factory = lambda: object()
    return module


def _with_p8():
    return mock.patch.dict(sys.modules, {FAKE_P8: _fake_p8(), CLIENT_MODULE: _client_module()})


def _runs(root: Path, split: str, *extra) -> None:
    with _with_p8():
        for cmd in ("method", "baseline"):
            assert _run(root, cmd, "--split", split, *extra) == 0, _run.last
        assert _run(root, "comparators", "--split", split, "--p8-client", f"{CLIENT_MODULE}:factory", *extra) == 0, _run.last


# --- the sequence up to the seal (built once, observations recorded) ----------------------

def _build(root: Path) -> dict:
    obs: dict = {}
    rows = _make_world(root)
    H = _H(root)
    assert _run(root, "hosts", "--n-primary", "4", "--n-reserve", "2") == 0, _run.last
    assert _run(root, "works") == 0, _run.last
    for split in ("dev", "qa", "test"):
        assert _run(root, "select", "--split", split) == 0, _run.last
    obs["second_select"] = (_run(root, "select", "--split", "dev"), _run.last[1])
    for split in ("dev", "qa", "test"):
        _render(root, split)

    # toy NCL snapshots for three test composites: attach, single-error control, accidental-real drop
    test_comps = _read_jsonl(H / "composites-test.jsonl")
    c_attach, c_control, c_drop = test_comps[:3]
    A = rows[c_attach["donors"]["title"]]
    _ncl_for(root, c_attach, _ncl_record("ncl:attach", A["title_zh"], A["author"], A["year"] + 1912, A["school"] + A["dept"]))
    v = c_control["values"]
    _ncl_for(root, c_control, _ncl_record("ncl:control", v["title"], "龘龘龘", v["year"], v["school"] + v["dept"]))
    v = c_drop["values"]
    _ncl_for(root, c_drop, _ncl_record("ncl:drop", v["title"], v["author"], v["year"], v["school"] + v["dept"]))
    obs["ncl_ids"] = (c_attach["composite_id"], c_control["composite_id"], c_drop["composite_id"], A["record_id"])
    for split in ("dev", "test"):
        assert _run(root, "ncl-acquire", "--split", split) == 0, _run.last
        assert _run(root, "ncl-filter", "--split", split) == 0, _run.last
    obs["ncl_filter_test"] = json.loads((H / "ncl-filter-test.json").read_text(encoding="utf-8"))
    assert _run(root, "attach") == 0, _run.last
    obs["attach"] = json.loads((H / "ncl-attach.json").read_text(encoding="utf-8"))
    obs["render_check_after_acquire"] = _run(root, "render-check", "--split", "test", "--responses", str(root / "responses" / "test"))

    # remap after an ID change (a resolver repair), then a change that breaks dev-test disjointness
    works_path = H / "works.json"
    works = json.loads(works_path.read_text(encoding="utf-8"))
    dev_sel = _read_jsonl(H / "selections-dev.jsonl")[0]
    test_sel = _read_jsonl(H / "selections-test.jsonl")[0]
    works["work_of"][dev_sel["donors"]["title"]] = "work:repaired000000a"
    works_path.write_text(json.dumps(works), encoding="utf-8")
    obs["remap_ok"] = _run(root, "remap")
    obs["remap_report_ok"] = json.loads((H / "remap-report.json").read_text(encoding="utf-8"))
    obs["dev_works_after_remap"] = _read_jsonl(H / "selections-dev.jsonl")[0]["works"]
    obs["used_after_remap"] = json.loads((H / "used-works.json").read_text(encoding="utf-8"))["works"]
    obs["old_dev_work"] = dev_sel["works"]["title"]
    bad = json.loads(works_path.read_text(encoding="utf-8"))
    bad["work_of"][test_sel["donors"]["author"]] = "work:repaired000000a"
    works_path.write_text(json.dumps(bad), encoding="utf-8")
    obs["remap_bad"] = _run(root, "remap")
    obs["remap_report_bad"] = json.loads((H / "remap-report.json").read_text(encoding="utf-8"))
    works_path.write_text(json.dumps(works), encoding="utf-8")
    assert _run(root, "remap") == 0, _run.last

    # backfill from the reserve, one round, then the reserve is exhausted
    assert _run(root, "backfill") == 0, _run.last
    obs["backfill_1"] = json.loads((H / "backfill-1.json").read_text(encoding="utf-8"))
    assert _run(root, "select", "--split", "test", "--reserve-round", "1") == 0, _run.last
    _render(root, "test", "--reserve-round", "1")
    for cmd in ("ncl-acquire", "ncl-filter"):
        assert _run(root, cmd, "--split", "test", "--reserve-round", "1") == 0, _run.last
    assert _run(root, "backfill") == 0, _run.last
    obs["backfill_2_exists"] = (H / "backfill-2.json").exists()

    # second dev pass: fewer than 100 dev composites survive the first pass
    assert _run(root, "select", "--split", "dev", "--second-pass") == 0, _run.last
    _render(root, "dev", "--second-pass")
    for cmd in ("ncl-acquire", "ncl-filter"):
        assert _run(root, cmd, "--split", "dev", "--second-pass") == 0, _run.last
    obs["second_pass_again"] = _run(root, "select", "--split", "dev", "--second-pass")
    obs["second_pass_tests"] = _run(root, "select", "--split", "test", "--second-pass")

    assert _run(root, "audit") == 0, _run.last
    obs["preseal_audit_pending"] = (_run(root, "preseal"), _run.last[0])
    work_of = json.loads((H / "works.json").read_text(encoding="utf-8"))["work_of"]
    lines = (H / "er-audit.csv").read_text(encoding="utf-8").splitlines()
    filled = [lines[0]] + [f"{w},{r},{'y' if work_of.get(r) == w else 'n'}"
                           for w, r, _ in (line.split(",") for line in lines[1:] if line.strip())]
    (H / "er-audit.csv").write_text("\n".join(filled) + "\n", encoding="utf-8")
    for split in ("dev", "test"):
        assert _run(root, "pools", "--split", split) == 0, _run.last
        assert _run(root, "contract", "--split", split) == 0, _run.last
        obs[f"contract_stdout_{split}"] = _run.last[0]
    obs["control_downstream"] = {
        "composites": [c["composite_id"] for c in _read_jsonl(H / "test" / "composites-test.jsonl")],
        "pools": sorted(json.loads((H / "test" / "pools.json").read_text(encoding="utf-8"))),
        "item_map": sorted(json.loads((H / "test" / "item-map.json").read_text(encoding="utf-8")).values()),
    }
    assert _run(root, "freeze-dev") == 0, _run.last
    assert _run(root, "leakage") == 0, _run.last
    obs["test_run_before_open"] = [_run(root, cmd, "--split", "test") for cmd in ("method", "baseline", "comparators")]

    # dev runs: first without P8 (comparator 1 only, p8_missing recorded), then the adapter alone
    with mock.patch.dict(sys.modules, {FAKE_P8: None}):
        assert _run(root, "comparators", "--split", "dev") == 0, _run.last
    obs["p8_missing_run"] = json.loads((H / "outputs" / "dev" / "comparators-run.json").read_text(encoding="utf-8"))
    obs["p8_missing_files"] = sorted(p.name for p in (H / "outputs" / "dev").glob("*.json"))
    with _with_p8():
        for cmd in ("method", "baseline"):
            assert _run(root, cmd, "--split", "dev") == 0, _run.last
        assert _run(root, "comparators", "--split", "dev", "--only", "citetracer",
                    "--p8-client", f"{CLIENT_MODULE}:factory") == 0, _run.last

    # Deviation C: its own output and cache (seeded from the frozen cache); frozen files never written
    out_dev = H / "outputs" / "dev"
    (out_dev / "citetracer-cache.json").write_text('{"seed": 1}\n', encoding="utf-8")
    frozen_names = ("citetracer.json", "citetracer-cache.json")
    frozen = {n: (out_dev / n).read_bytes() for n in frozen_names}
    with _with_p8():
        obs["unicode_without_only"] = _run(root, "comparators", "--split", "dev", "--p8-normalizer", "unicode",
                                           "--p8-client", f"{CLIENT_MODULE}:factory")
        assert _run(root, "comparators", "--split", "dev", "--only", "citetracer", "--p8-normalizer", "unicode",
                    "--p8-client", f"{CLIENT_MODULE}:factory") == 0, _run.last
    obs["unicode_frozen_unchanged"] = {n: (out_dev / n).read_bytes() == frozen[n] for n in frozen_names}
    obs["unicode_output"] = json.loads((out_dev / "citetracer-unicode.json").read_text(encoding="utf-8"))
    obs["unicode_cache"] = (out_dev / "citetracer-unicode-cache.json").read_text(encoding="utf-8")
    obs["unicode_run"] = json.loads((out_dev / "comparators-run.json").read_text(encoding="utf-8"))

    # evaluate before validate refuses; duplicate ID refused by validate, accepted after regeneration
    obs["evaluate_dev_before_validate"] = _run(root, "evaluate", "--split", "dev")
    method_path = H / "outputs" / "dev" / "method.json"
    payload = json.loads(method_path.read_text(encoding="utf-8"))
    iid = sorted(payload["rankings"])[0]
    first = payload["rankings"][iid]["title"][0]
    payload["rankings"][iid]["title"] = [first, first]
    method_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    hidden = root / "hidden"
    hidden.mkdir()
    for name in ("gold.json", "mask.json", "components.json"):  # validate must not need them
        shutil.move(str(H / "dev" / name), hidden / name)
    obs["validate_dup"] = (_run(root, "validate", "--split", "dev"), _run.last[0])
    obs["dup_marker"] = (H / "markers" / "validated-dev-method.json").exists()
    obs["rerun_without_regenerate"] = _run(root, "method", "--split", "dev")
    assert _run(root, "method", "--split", "dev", "--regenerate") == 0, _run.last
    obs["validate_after_regen"] = _run(root, "validate", "--split", "dev")
    for name in ("gold.json", "mask.json", "components.json"):
        shutil.move(str(hidden / name), H / "dev" / name)
    assert _run(root, "evaluate", "--split", "dev") == 0, _run.last
    obs["dev_eval"] = json.loads((H / "eval" / "dev" / "evaluation.json").read_text(encoding="utf-8"))
    assert _run(root, "power", "--cells", "2", "--datasets", "5", "--boot", "50") == 0, _run.last

    assert _run(root, "remap") == 0, _run.last  # a current recheck over every committed selection
    # pre-seal failures, each restored
    obs["preseal_clean"] = _run(root, "preseal")
    fpath = H / "ncl-filter-test.json"
    original = fpath.read_text(encoding="utf-8")
    f = json.loads(original)
    f["snapshot_keys"].append("f" * 32)
    fpath.write_text(json.dumps(f), encoding="utf-8")
    obs["preseal_outside_key"] = (_run(root, "preseal"), _run.last[0])
    fpath.write_text(original, encoding="utf-8")
    marker = H / "markers" / "outputs_complete_dev-citetracer.json"
    kept = marker.read_text(encoding="utf-8")
    marker.unlink()
    obs["preseal_no_marker"] = (_run(root, "preseal"), _run.last[0])
    obs["seal_no_marker"] = _run(root, "seal")
    marker.write_text(kept, encoding="utf-8")
    planted = H / "outputs" / "test" / "method.json"
    planted.parent.mkdir(parents=True)
    planted.write_text("{}", encoding="utf-8")
    obs["preseal_test_output"] = (_run(root, "preseal"), _run.last[0])
    shutil.rmtree(planted.parent)
    assert _run(root, "preseal") == 0, _run.last
    assert _run(root, "seal") == 0, _run.last
    obs["second_seal"] = _run(root, "seal")
    return obs


_BUILT: dict = {}


def _built() -> tuple[Path, dict]:
    if not _BUILT:
        tmp = tempfile.TemporaryDirectory()
        _BUILT["tmp"] = tmp
        root = Path(tmp.name) / "world"
        root.mkdir()
        _BUILT["root"] = root
        _BUILT["obs"] = _build(root)
    return _BUILT["root"], _BUILT["obs"]


def _copy(test: unittest.TestCase) -> Path:
    template, _ = _built()
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    root = Path(tmp.name) / "world"
    shutil.copytree(template, root)
    return root


def _open_and_run_test(root: Path) -> None:
    assert _run(root, "open", "--abort-checks", str(root / "abort-checks.json")) == 0, _run.last
    _runs(root, "test")


class SequenceTest(unittest.TestCase):
    """The toy run of the full sequence up to the seal."""

    def test_files_exist(self) -> None:
        root, _ = _built()
        H, g2b = _H(root), root / "g2b"
        for path in (g2b / "hosts.json", g2b / "host-order.json", H / "works.json", H / "used-works.json",
                     H / "selections-dev.jsonl", H / "selections-qa.jsonl", H / "selections-test.jsonl",
                     H / "selections-test-r1.jsonl", H / "controls-dev.jsonl", H / "selections-dev-p2.jsonl", H / "select-tallies.json",
                     H / "render" / "test" / "batch-001.json", H / "composites-test.jsonl", H / "render-log-test.jsonl",
                     H / "loss-report-test.json", H / "composites-qa-g1.jsonl", H / "composites-qa-g2.jsonl",
                     H / "evidence-manifest.json", H / "ncl-attach.json", H / "remap-report.json",
                     H / "er-audit.md", H / "er-audit.csv", H / "test" / "items-test.jsonl", H / "test" / "item-map.json",
                     H / "dev" / "items-dev.jsonl", g2b / "dev-composites.json", g2b / "dev-composites.json.sha256",
                     g2b / "genqa.json", g2b / "genqa.json.sha256", g2b / "leakage.json", g2b / "power.json",
                     H / "eval" / "dev" / "evaluation.json", H / "package" / "h1a.tar", g2b / "h1a-seal.json"):
            self.assertTrue(path.exists(), path)
        self.assertEqual(json.loads((H / "used-works.json").read_text())["splits"], ["dev", "qa", "test", "test-r1", "dev-p2"])

    def test_cal_test_documents_never_opened(self) -> None:
        root, _ = _built()  # 7201/7301 hold non-JSON text; the run above would have raised on reading them
        hosts = json.loads((root / "g2b" / "hosts.json").read_text())
        self.assertNotIn("7301", {d["doc_id"] for d in hosts["docs"]})

    def test_second_select_refuses(self) -> None:
        _, obs = _built()
        rc, err = obs["second_select"]
        self.assertEqual(rc, 2)
        self.assertIn("twice", err)

    def test_render_frozen_after_acquisition(self) -> None:
        _, obs = _built()
        self.assertEqual(obs["render_check_after_acquire"], 2)

    def test_ncl_stage_drop_control_attach(self) -> None:
        _, obs = _built()
        c_attach, c_control, c_drop, donor = obs["ncl_ids"]
        f = obs["ncl_filter_test"]
        self.assertEqual(f["dropped"], {c_drop: "accidental_real_ncl:ncl:drop",
                                        c_control: "single_work_error_ncl:ncl:control"})
        self.assertEqual([c["composite_id"] for c in f["controls"]], [c_control])
        self.assertNotIn(c_attach, f["ncl_incomplete"])
        self.assertTrue(f["ncl_incomplete"])  # composites without toy snapshots
        self.assertEqual(obs["attach"]["attached"]["ncl:attach"], json.loads(
            (_H(_built()[0]) / "works.json").read_text())["work_of"][donor])
        self.assertIsNone(obs["attach"]["attached"]["ncl:control"])

    def test_ncl_single_error_controls_leave_the_denominator(self) -> None:
        #: "moved to the single-work-error controls, never the composite denominator"
        _, obs = _built()
        _, c_control, c_drop, _ = obs["ncl_ids"]
        for where, ids in obs["control_downstream"].items():
            self.assertNotIn(c_control, ids, where)
            self.assertNotIn(c_drop, ids, where)
        self.assertTrue(obs["control_downstream"]["composites"])

    def test_remap_rebuilds_used_works(self) -> None:
        _, obs = _built()
        self.assertIn("work:repaired000000a", obs["used_after_remap"])
        self.assertNotIn(obs["old_dev_work"], obs["used_after_remap"])

    def test_second_dev_pass(self) -> None:
        root, obs = _built()
        H = _H(root)
        sel = _read_jsonl(H / "selections-dev-p2.jsonl")
        self.assertTrue(sel)
        self.assertEqual({s["slot"] for s in sel}, {5, 6})
        first = {s["host_doc_id"] for s in _read_jsonl(H / "selections-dev.jsonl")}
        self.assertEqual({s["host_doc_id"] for s in sel}, first)
        self.assertEqual(obs["second_pass_again"], 2)
        self.assertEqual(obs["second_pass_tests"], 2)
        dev_list = json.loads((root / "g2b" / "dev-composites.json").read_text())
        self.assertTrue(dev_list["second_pass"])
        tags = [c["tag"] for c in dev_list["composites"]]
        self.assertEqual(tags, sorted(tags, key=lambda t: t == "dev-p2"))  # first pass, then second pass
        self.assertFalse(dev_list["complete"])  # toy: still < 100, denominator stays 100
        self.assertEqual(dev_list["denominator"], 100)

    def test_remap_rechecks_all_three_pairs(self) -> None:
        _, obs = _built()
        self.assertEqual(obs["remap_ok"], 0)
        report = obs["remap_report_ok"]
        self.assertEqual(report["pairs_checked"], ["dev-qa", "dev-test", "qa-test"])
        self.assertTrue(report["ok"])
        self.assertIn("selections-dev.jsonl", report["files_rewritten"])
        self.assertIn("work:repaired000000a", obs["dev_works_after_remap"].values())
        self.assertEqual(obs["remap_bad"], 1)
        bad = obs["remap_report_bad"]
        self.assertFalse(bad["pairs"]["dev-test"]["ok"])
        self.assertEqual(bad["pairs"]["dev-test"]["overlap"], ["work:repaired000000a"])
        self.assertTrue(bad["pairs"]["dev-qa"]["ok"] and bad["pairs"]["qa-test"]["ok"])
        self.assertFalse(bad["zero_reuse"]["ok"])

    def test_backfill_rounds(self) -> None:
        _, obs = _built()
        self.assertEqual(obs["backfill_1"]["round"], 1)
        self.assertEqual(len(obs["backfill_1"]["hosts"]), 2)  # the whole toy reserve
        self.assertFalse(obs["backfill_2_exists"])  # reserve exhausted

    def test_gate_report_exploratory_with_both_gates(self) -> None:
        _, obs = _built()
        out = obs["contract_stdout_test"]
        self.assertIn("gate_300=False", out)
        self.assertIn("gate_150=False", out)
        self.assertIn("exploratory", out)

    def test_contract_test_has_no_comparator_difficulty(self) -> None:
        root, _ = _built()
        d = _H(root) / "test"
        for path in d.iterdir():
            self.assertNotIn("difficulty", path.read_text(encoding="utf-8"), path.name)
        self.assertFalse((_H(root) / "outputs" / "test").exists())

    def test_items_carry_no_evaluator_fields(self) -> None:
        root, _ = _built()
        for item in _read_jsonl(_H(root) / "test" / "items-test.jsonl"):
            self.assertEqual(sorted(item), ["item_id", "pool", "records", "rendered"])
            self.assertTrue(all("學年" in r and "year" not in r for r in item["records"]))

    def test_test_runs_refuse_before_open(self) -> None:
        _, obs = _built()
        self.assertEqual(obs["test_run_before_open"], [2, 2, 2])

    def test_p8_missing_writes_comparator1_only(self) -> None:
        _, obs = _built()
        self.assertEqual(obs["p8_missing_run"]["citetracer"]["status"], "p8_missing")
        self.assertEqual(obs["p8_missing_files"], ["comparator1.json", "comparators-run.json"])

    def test_evaluate_before_validate_refuses(self) -> None:
        _, obs = _built()
        self.assertEqual(obs["evaluate_dev_before_validate"], 2)

    def test_duplicate_id_refused_then_regenerated(self) -> None:
        _, obs = _built()
        rc, out = obs["validate_dup"]
        self.assertEqual(rc, 1)
        self.assertIn("duplicate ID", out)
        self.assertFalse(obs["dup_marker"])
        self.assertEqual(obs["rerun_without_regenerate"], 2)
        self.assertEqual(obs["validate_after_regen"], 0)  # also: gold/mask/components were absent

    def test_p8_unicode_run_is_separate(self) -> None:
        _, obs = _built()
        self.assertEqual(obs["unicode_without_only"], 2)
        self.assertEqual(obs["unicode_frozen_unchanged"], {"citetracer.json": True, "citetracer-cache.json": True})
        self.assertEqual(obs["unicode_output"]["normalizer"], "unicode")
        self.assertEqual(obs["unicode_cache"], '{"seed": 1}\n')
        run = obs["unicode_run"]
        self.assertIn("citetracer", run)  # the frozen run record is kept
        self.assertEqual(run["citetracer-unicode"]["normalizer"], "unicode")
        self.assertTrue(run["citetracer-unicode"]["cache_seeded_from_frozen"])
        self.assertIn("not preregistered", run["citetracer-unicode"]["label"])

    def test_dev_evaluation_labels_sensitivity_row(self) -> None:
        _, obs = _built()
        ev = obs["dev_eval"]
        row = ev["sensitivity"]["citetracer-unicode"]
        self.assertIn("Deviation C, not preregistered", row["label"])
        self.assertFalse(row["used_in_decision"])
        self.assertNotIn("superior", row)
        self.assertIn("delta", row)
        self.assertEqual(sorted(ev["comparators"]), ["citetracer", "comparator1"])
        self.assertNotIn("citetracer-unicode", ev["decision"]["rule"])

    def test_dev_evaluation_and_markers(self) -> None:
        root, obs = _built()
        ev = obs["dev_eval"]
        self.assertEqual(ev["label"], "dev")
        self.assertEqual(sorted(ev["difficulty"]), ["citetracer", "comparator1"])
        for name in h1a_cli.OUTPUT_NAMES:
            self.assertTrue((_H(root) / "markers" / f"outputs_complete_dev-{name}.json").exists())

    def test_preseal_failures(self) -> None:
        _, obs = _built()
        rc, out = obs["preseal_audit_pending"]
        self.assertEqual(rc, 1)
        self.assertIn("ER audit incomplete", out)
        self.assertEqual(obs["preseal_clean"], 0)
        rc, out = obs["preseal_outside_key"]
        self.assertEqual(rc, 1)
        self.assertIn("snapshot key outside the manifest", out)
        rc, out = obs["preseal_no_marker"]
        self.assertEqual(rc, 1)
        self.assertIn("outputs_complete_dev-citetracer", out)
        self.assertEqual(obs["seal_no_marker"], 2)
        rc, out = obs["preseal_test_output"]
        self.assertEqual(rc, 1)
        self.assertIn("test-split output exists", out)

    def test_seal_package_lists_every_file(self) -> None:
        root, obs = _built()
        with tarfile.open(_H(root) / "package" / "h1a.tar") as archive:
            manifest = json.loads(archive.extractfile("PACKAGE.json").read())
        names = {Path(f).name for f in manifest["files"]}
        self.assertEqual(manifest["package_id"], "h1a")
        self.assertTrue(set(h1a.PACKAGE_FILES) <= names, set(h1a.PACKAGE_FILES) - names)
        self.assertIn("input-hashes.json", names)
        hashes = json.loads((_H(root) / "input-hashes.json").read_text())
        for key in ("ndltd.sqlite", "pool-index.sqlite", "g2b/host-fields.json", "g2b/design-h1a.md",
                    "g2b/fixture-h1a.json", "g2b/fixture-h1a-edges.json"):
            self.assertIn(key, hashes)
        self.assertTrue(any(k.startswith("snapshots/ncl/") for k in hashes))
        self.assertEqual(obs["second_seal"], 2)
        self.assertIn("eligibility.json", names)
        self.assertIn("gates.json", names)
        seal = json.loads((root / "g2b" / "h1a-seal.json").read_text())
        self.assertFalse(seal["eligible_for_confirmatory"])
        self.assertIn("gate_300 failed", seal["eligibility_reasons"])


class OpeningTest(unittest.TestCase):
    """G3 on a copy of the sealed toy world."""

    def test_open_validate_evaluate_once(self) -> None:
        root = _copy(self)
        H = _H(root)
        _open_and_run_test(root)
        # exploratory scoring or reruns before the confirmatory attempt are refused (no scored marker)
        self.assertEqual(_run(root, "evaluate", "--split", "test", "--exploratory"), 2)
        self.assertIn("scored marker", _run.last[1])
        self.assertEqual(_run(root, "method", "--split", "test", "--exploratory"), 2)
        self.assertFalse((H / "eval" / "test").exists() or (H / "eval" / "test-exploratory").exists())
        self.assertEqual(_run(root, "evaluate", "--split", "test"), 2)  # before validate
        self.assertFalse((H / "markers" / "scored.json").exists())
        self.assertEqual(_run(root, "validate", "--split", "test"), 0, _run.last)
        self.assertEqual(_run(root, "evaluate", "--split", "test"), 0, _run.last)
        result = json.loads((H / "eval" / "test" / "evaluation.json").read_text())
        # toy: gates and the surface/format screens fail -> never labeled confirmatory
        self.assertEqual(result["label"], "exploratory_ineligible")
        self.assertFalse(result["decision"]["confirmatory"])
        self.assertIn("gate_150 failed", result["eligibility"]["reasons"])
        self.assertTrue(any(r.startswith("leakage screen") for r in result["eligibility"]["reasons"]))
        self.assertIn("supported", result["decision"])
        self.assertEqual(_run(root, "evaluate", "--split", "test"), 2)
        self.assertIn("scored", _run.last[1])
        # after the reservation a test rerun is exploratory only, in its own labeled directory
        self.assertEqual(_run(root, "method", "--split", "test", "--regenerate"), 2)
        self.assertEqual(_run(root, "method", "--split", "test", "--exploratory"), 0, _run.last)
        self.assertEqual(_run(root, "evaluate", "--split", "test", "--exploratory"), 0, _run.last)
        rerun = json.loads((H / "eval" / "test-exploratory" / "run-001" / "evaluation.json").read_text())
        self.assertEqual(rerun["label"], "exploratory")
        self.assertEqual(_run(root, "open", "--abort-checks", str(root / "abort-checks.json")), 2)  # opened once

    def test_interrupted_evaluate_keeps_the_marker(self) -> None:
        root = _copy(self)
        _open_and_run_test(root)
        self.assertEqual(_run(root, "validate", "--split", "test"), 0, _run.last)

        def boom(d):
            raise RuntimeError("injected failure on loading gold")

        with mock.patch.object(h1a_cli, "_load_eval_inputs", boom):
            with self.assertRaises(RuntimeError):
                _run(root, "evaluate", "--split", "test")
        self.assertTrue((_H(root) / "markers" / "scored.json").exists())
        self.assertFalse((_H(root) / "eval" / "test").exists())
        self.assertEqual(_run(root, "evaluate", "--split", "test"), 2)


    def test_corrupt_sensitivity_file_keeps_registered_evaluation(self) -> None:
        root = _copy(self)
        H = _H(root)
        _open_and_run_test(root)
        self.assertEqual(_run(root, "validate", "--split", "test"), 0, _run.last)
        (H / "outputs" / "test" / "citetracer-unicode.json").write_text("{", encoding="utf-8")
        self.assertEqual(_run(root, "evaluate", "--split", "test"), 0, _run.last)
        result = json.loads((H / "eval" / "test" / "evaluation.json").read_text())
        row = result["sensitivity"]["citetracer-unicode"]
        self.assertTrue(row["status"].startswith("invalid: JSONDecodeError"), row)
        self.assertIn("Deviation C, not preregistered", row["label"])
        self.assertEqual(sorted(result["comparators"]), ["citetracer", "comparator1"])
        self.assertIn("supported", result["decision"])


class UnicodeSeedTest(unittest.TestCase):
    def test_interrupted_seed_then_retry(self) -> None:
        root = _copy(self)
        out = _H(root) / "outputs" / "dev"
        for name in ("citetracer-unicode.json", "citetracer-unicode-cache.json"):
            (out / name).unlink()
        frozen = (out / "citetracer-cache.json").read_bytes()
        argv = ("comparators", "--split", "dev", "--only", "citetracer", "--p8-normalizer", "unicode",
                "--p8-client", f"{CLIENT_MODULE}:factory")

        def interrupted(src, dst, *args):
            dst.write(src.read(1))
            raise OSError("injected interruption")

        with _with_p8(), mock.patch.object(h1a_cli.shutil, "copyfileobj", interrupted):
            with self.assertRaises(OSError):
                _run(root, *argv)
        self.assertFalse((out / "citetracer-unicode-cache.json").exists())
        self.assertEqual([p.name for p in out.iterdir() if p.name.endswith(".tmp")], [])
        with _with_p8():
            self.assertEqual(_run(root, *argv), 0, _run.last)
        self.assertEqual((out / "citetracer-unicode-cache.json").read_bytes(), frozen)
        self.assertEqual((out / "citetracer-cache.json").read_bytes(), frozen)


class EligibilityTest(unittest.TestCase):
    PASS_GATES = {"gate_300": True, "gate_150": True}
    PASS_LEAK = {"surface": {"status": "passed"}, "format": {"status": "passed"}, "generator_id": {"status": "diagnostic"}}

    def test_all_pass_is_eligible(self) -> None:
        audit = h1a_cli.er_audit_result("work_id,row_id,verdict\nw1,r1,y\nw1,r9,n\n", {"r1": "w1"})
        self.assertTrue(audit["passed"])
        rec = h1a_cli.eligibility_record(self.PASS_GATES, self.PASS_LEAK, audit, {"ok": True, "current": True})
        self.assertEqual((rec["eligible"], rec["reasons"]), (True, []))

    def test_any_failure_blocks_confirmatory(self) -> None:
        ok_audit = h1a_cli.er_audit_result("work_id,row_id,verdict\nw1,r1,y\n", {"r1": "w1"})
        bad_audit = h1a_cli.er_audit_result("work_id,row_id,verdict\nw1,r1,n\nw2,r2,y\n", {"r1": "w1", "r2": "w2"})
        self.assertEqual(bad_audit["rate"], 0.5)
        cases = [
            ({"gate_300": True, "gate_150": False}, self.PASS_LEAK, ok_audit, None),
            (self.PASS_GATES, {**self.PASS_LEAK, "format": {"status": "failed"}}, ok_audit, None),
            (self.PASS_GATES, {**self.PASS_LEAK, "surface": {"status": "not_passed"}}, ok_audit, None),
            (self.PASS_GATES, self.PASS_LEAK, bad_audit, None),
            (self.PASS_GATES, self.PASS_LEAK, None, None),
            (self.PASS_GATES, self.PASS_LEAK, ok_audit, {"ok": False}),
            (None, self.PASS_LEAK, ok_audit, None),
        ]
        for gates, leak, audit, remap in cases:
            self.assertFalse(h1a_cli.eligibility_record(gates, leak, audit, remap)["eligible"])


def _ctx_for(root: Path):
    import argparse
    return h1a_cli._ctx(argparse.Namespace(data_root=root / "data", g2b_dir=root / "g2b", freeze=root / "freeze.json",
                                           g2a_dir=None, index=None, snapshot_root=None))


class EvidenceCompletenessTest(unittest.TestCase):
    """Closure A: the full prescribed ER sample, every row answered; a current successful remap recheck."""

    def test_audit_needs_every_prescribed_work(self) -> None:
        csv = "work_id,row_id,verdict\nw1,r1,y\n"
        partial = h1a_cli.er_audit_result(csv, {"r1": "w1"}, [("w1", "r1"), ("w2", "r2")])
        self.assertFalse(partial["complete"] or partial["passed"])
        self.assertEqual(partial["missing_works"], ["w2"])
        self.assertTrue(h1a_cli.er_audit_result(csv, {"r1": "w1"}, [("w1", "r1")])["passed"])
        self.assertFalse(h1a_cli.er_audit_result("work_id,row_id,verdict\nw1,r1,\n", {"r1": "w1"}, [("w1", "r1")])["complete"])

    def test_audit_needs_every_row_of_every_work(self) -> None:
        # One correct member row per work is not enough; member and neighbour rows all count
        expected = [("w1", "r1"), ("w1", "r2"), ("w1", "n9")]
        work_of = {"r1": "w1", "r2": "w1", "n9": "w7"}
        one_row = h1a_cli.er_audit_result("work_id,row_id,verdict\nw1,r1,y\n", work_of, expected)
        self.assertFalse(one_row["complete"] or one_row["passed"])
        self.assertEqual(one_row["missing_rows"], [("w1", "n9"), ("w1", "r2")])
        full = "work_id,row_id,verdict\nw1,r1,y\nw1,r2,y\nw1,n9,n\n"
        self.assertTrue(h1a_cli.er_audit_result(full, work_of, expected)["passed"])
        dup = full + "w1,r1,y\n"
        self.assertEqual(h1a_cli.er_audit_result(dup, work_of, expected)["duplicate_rows"], [("w1", "r1")])
        self.assertFalse(h1a_cli.er_audit_result(dup, work_of, expected)["complete"])

    def test_remap_missing_or_stale_blocks(self) -> None:
        gates = {"gate_300": True, "gate_150": True}
        leak = {"surface": {"status": "passed"}, "format": {"status": "passed"}}
        audit = h1a_cli.er_audit_result("work_id,row_id,verdict\nw1,r1,y\n", {"r1": "w1"}, [("w1", "r1")])
        self.assertIn("remap recheck missing", h1a_cli.eligibility_record(gates, leak, audit, None)["reasons"])
        stale = h1a_cli.eligibility_record(gates, leak, audit, {"ok": True, "current": False})
        self.assertTrue(any("stale" in r for r in stale["reasons"]))
        self.assertTrue(h1a_cli.eligibility_record(gates, leak, audit, {"ok": True, "current": True})["eligible"])

    def test_sealed_world_and_mutations(self) -> None:
        root, _ = _built()
        seal = json.loads((root / "g2b" / "h1a-seal.json").read_text())
        self.assertFalse(any("audit" in r or "remap" in r for r in seal["eligibility_reasons"]), seal["eligibility_reasons"])
        root = _copy(self)
        H = _H(root)
        works = json.loads((H / "works.json").read_text())
        works["work_of"]["ndltd:extra"] = "work:extra"
        (H / "works.json").write_text(json.dumps(works))
        self.assertTrue(any("stale" in r for r in h1a_cli._eligibility(_ctx_for(root))["reasons"]))
        lines = (H / "er-audit.csv").read_text().splitlines()
        # dropping one non-first row of a sampled work (members or neighbours) already fails pre-seal
        works = [l.split(",")[0] for l in lines[1:]]
        idx = next(i for i in range(2, len(lines)) if works[i - 1] == works[i - 2])
        (H / "er-audit.csv").write_text("\n".join(lines[:idx] + lines[idx + 1 :]) + "\n")
        self.assertEqual(_run(root, "preseal"), 1)
        self.assertIn("ER audit incomplete", _run.last[0])
        (H / "er-audit.csv").write_text("\n".join(lines) + "\n")
        self.assertEqual(_run(root, "preseal"), 0, _run.last)
        dropped_work = lines[1].split(",")[0]
        (H / "er-audit.csv").write_text("\n".join(l for l in lines if not l.startswith(dropped_work + ",")) + "\n")
        self.assertEqual(_run(root, "preseal"), 1)
        self.assertIn("ER audit incomplete", _run.last[0])


class SecondPassGuardTest(unittest.TestCase):
    """Closure B: no dev pools or dev freeze while a required second pass has not finished its filters."""

    def test_pools_and_freeze_wait_for_second_pass(self) -> None:
        root = _copy(self)
        H, g2b = _H(root), root / "g2b"
        for name in ("dev-composites.json", "dev-composites.json.sha256", "genqa.json", "genqa.json.sha256"):
            (g2b / name).unlink()
        filt = H / "ncl-filter-dev-p2.json"
        kept = filt.read_text()
        filt.unlink()
        self.assertEqual(_run(root, "freeze-dev"), 2)
        self.assertIn("second dev pass", _run.last[1])
        shutil.move(str(H / "dev"), root / "dev-aside")
        self.assertEqual(_run(root, "pools", "--split", "dev"), 2)
        self.assertIn("second dev pass", _run.last[1])
        filt.write_text(kept)
        shutil.move(str(root / "dev-aside"), H / "dev")
        # dev pools that predate the second-pass composites are refused at freeze
        comps = H / "dev" / "composites-dev.jsonl"
        comps.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in _read_jsonl(comps) if c["tag"] != "dev-p2"))
        self.assertEqual(_run(root, "freeze-dev"), 2)
        self.assertIn("predate", _run.last[1])

    def test_select_second_pass_still_required_message(self) -> None:
        root = _copy(self)
        H = _H(root)
        for p in H.glob("*dev-p2*"):
            p.unlink() if p.is_file() else shutil.rmtree(p)
        self.assertIn("--second-pass", h1a_cli._second_pass_pending(_ctx_for(root)))


class RenderCompletionTest(unittest.TestCase):
    """Closure 2 B: acquisition, pools and freezing need a terminal rendering outcome for every selection."""

    def _expect_refusals(self, root: Path, word: str) -> None:
        H = _H(root)
        shutil.move(str(H / "dev"), root / "dev-aside")
        for g in ("dev-composites.json", "dev-composites.json.sha256"):
            (root / "g2b" / g).unlink(missing_ok=True)
        (H / "ncl-acquire-dev-p2.json").unlink()
        for argv in (("ncl-acquire", "--split", "dev", "--second-pass"), ("pools", "--split", "dev"), ("freeze-dev",)):
            self.assertEqual(_run(root, *argv), 2, argv)
            self.assertIn(word, _run.last[1], argv)

    def test_pending_batch_refuses(self) -> None:
        root = _copy(self)
        batch_dir = _H(root) / "render" / "dev-p2"
        shutil.copy(batch_dir / "batch-001.json", batch_dir / "batch-099.json")  # never answered
        self._expect_refusals(root, "pending")

    def test_outstanding_rerender_refuses(self) -> None:
        root = _copy(self)
        path = _H(root) / "render-records-dev-p2.jsonl"
        records = _read_jsonl(path)
        records[0].update({"ok": False, "reason": "residual"})
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        self._expect_refusals(root, "re-render")


class InterruptedSelectTest(unittest.TestCase):
    def test_ledger_recovered_from_committed_selections(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "world"
        root.mkdir()
        _make_world(root)
        self.assertEqual(_run(root, "hosts", "--n-primary", "4", "--n-reserve", "2"), 0)
        self.assertEqual(_run(root, "works"), 0)
        self.assertEqual(_run(root, "select", "--split", "dev"), 0)
        real, calls = h1a_cli._rebuild_used_works, []

        def flaky(ctx):
            calls.append(1)
            if len(calls) == 2:  # after the selections file is committed
                raise KeyboardInterrupt("interrupted before the ledger write")
            return real(ctx)

        with mock.patch.object(h1a_cli, "_rebuild_used_works", flaky):
            with self.assertRaises(KeyboardInterrupt):
                _run(root, "select", "--split", "qa")
        H = _H(root)
        self.assertTrue((H / "selections-qa.jsonl").exists())
        self.assertEqual(json.loads((H / "used-works.json").read_text())["splits"], ["dev"])  # stale ledger
        self.assertIn("qa", json.loads((H / "select-tallies.json").read_text()))
        qa_before = (H / "selections-qa.jsonl").read_text()
        self.assertEqual(_run(root, "select", "--split", "qa"), 2)  # never redrawn
        self.assertEqual((H / "selections-qa.jsonl").read_text(), qa_before)
        self.assertEqual(_run(root, "select", "--split", "test"), 0, _run.last)
        used = json.loads((H / "used-works.json").read_text())
        self.assertEqual(used["splits"], ["dev", "qa", "test"])
        qa_works = {w for s in _read_jsonl(H / "selections-qa.jsonl") for w in s["works"].values()}
        test_works = {w for s in _read_jsonl(H / "selections-test.jsonl") for w in s["works"].values()}
        self.assertFalse(qa_works & test_works)
        self.assertTrue(qa_works <= set(used["works"]))


class HelpTest(unittest.TestCase):
    def test_help_lists_every_command(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit):
            h1a_cli.build_parser().parse_args(["--help"])
        for name, _, _ in h1a_cli.COMMANDS:
            self.assertIn(name, out.getvalue())


class ReadJsonlTest(unittest.TestCase):
    def test_raw_line_separator_inside_a_row(self) -> None:
        rows = [{"title": "上半\u2028下半"}, {"title": "second"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            self.assertIn("\u2028", path.read_text(encoding="utf-8"))
            self.assertEqual(h1a_cli._read_jsonl(path), rows)


if __name__ == "__main__":
    unittest.main()
