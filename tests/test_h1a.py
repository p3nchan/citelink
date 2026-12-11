from __future__ import annotations

import json
import random
import tempfile
import time
import unittest
from pathlib import Path

from citelink import h1a
from citelink.h1a import ELEMENTS


FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST_SHA = "d7c44acba7caae005a52fb57aaad62ebe93feae5ff57e1904b57326e1fecf20a"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _pairs(totals):
    return [[tuple(x) for x in comp] for comp in totals]


class FixtureContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _load("fixture-h1a.json")
        self.exp = self.fx["expected"]
        self.comps_list = self.fx["composites"]
        self.pools = self.exp["pools"]
        self.gold = h1a.gold_sets(self.comps_list, self.fx["work_of"], self.fx["members"])
        self.mask = h1a.element_mask(self.pools, self.gold)
        self.comps = h1a.components(self.comps_list, self.mask)
        self.records = {r["record_id"]: r for r in self.fx["records_ndltd"]}

    def test_gold(self) -> None:
        self.assertEqual(h1a.nested(self.gold), self.exp["gold_pool"])
        native = h1a.gold_sets(self.comps_list, self.fx["work_of"], self.fx["members"], native=True)
        self.assertEqual(h1a.nested(native), self.exp["gold_native"])

    def test_mask_and_primary_set(self) -> None:
        self.assertEqual([list(k) for k in self.mask], self.exp["primary_mask"])
        self.assertEqual(len(self.mask), 20)
        self.assertEqual(h1a.primary_set(self.mask), self.exp["composite_exact"]["primary_set"])

    def test_components(self) -> None:
        want = self.exp["components"]
        self.assertEqual(self.comps["component_of_composite"], want["component_of_composite"])
        self.assertEqual(self.comps["members"], want["members"])
        self.assertEqual(self.comps["primary_counts"], want["primary_counts"])
        self.assertEqual(self.comps["primary_composites"], {"h:4001": 2, "h:4002": 2, "h:4003": 1})
        self.assertEqual(self.comps["components_with_primary"], 3)
        self.assertEqual(self.comps["reuse_counts"], dict(sorted(want["reuse_counts"].items())))
        self.assertEqual(list(self.comps["members"]), self.exp["component_order"])

    def test_value_ambiguity(self) -> None:
        got = h1a.value_ambiguity(self.pools, self.gold, self.mask, self.records, self.fx["work_of"], self.comps_list)
        self.assertEqual(got, self.exp["value_ambiguity"])
        summary = h1a.ambiguity_summary(got)
        self.assertEqual({e: summary[e]["with_sharing"] for e in ELEMENTS}, {"title": 1, "author": 4, "year": 3, "venue": 2})

    def test_pool_recall(self) -> None:
        got = h1a.pool_recall(self.pools, self.gold, self.comps_list)
        self.assertEqual(got["per_type"], self.exp["pool_recall_by_type"])
        self.assertEqual(got["first_gold_rank"]["cmp:4001:1"], {"title": 1, "author": 2, "year": 1, "venue": 2})

    def test_composite_indicators(self) -> None:
        primary = h1a.primary_set(self.mask)
        ce = self.exp["composite_exact"]
        self.assertEqual(h1a.composite_indicators(self.exp["rankings"]["method"], self.gold, primary), ce["indicator"]["method"])
        self.assertEqual(h1a.composite_indicators(self.exp["rankings"]["comparator"], self.gold, primary), ce["indicator"]["comparator"])
        p9 = h1a.composite_indicators(self.exp["method_p9"]["rankings"], self.gold, primary)
        self.assertEqual(p9, self.exp["method_p9"]["composite_exact"]["indicator"])
        self.assertTrue(all(v == 1 for v in p9.values()))
        empty = {cid: {e: [] for e in ELEMENTS} for cid in primary}
        self.assertEqual(set(h1a.composite_indicators(empty, self.gold, primary).values()), {0})

    def test_paired_totals(self) -> None:
        m, c = self.exp["rankings"]["method"], self.exp["rankings"]["comparator"]
        order, totals = h1a.paired_component_totals(m, c, self.gold, self.mask, self.comps, unit="composite")
        self.assertEqual(_pairs(totals), _pairs(self.exp["composite_exact"]["paired_totals_composite_unit"]))
        order, totals = h1a.paired_component_totals(m, c, self.gold, self.mask, self.comps, unit="element", k=5)
        self.assertEqual(order, self.exp["component_order"])
        self.assertEqual(_pairs(totals), _pairs(self.exp["paired_totals"]))
        order, totals = h1a.paired_component_totals(self.exp["method_p9"]["rankings"], c, self.gold, self.mask, self.comps)
        self.assertEqual(_pairs(totals), _pairs(self.exp["method_p9"]["composite_exact"]["paired_totals_composite_unit"]))

    def _evaluate(self, method, seed, baseline=None):
        c = self.exp["rankings"]["comparator"]
        return h1a.evaluate(method, {"comparator_1": c, "comparator_2": c}, baseline, self.gold, self.mask, self.comps, seed, pools=self.pools)

    def test_decision_on_fixture_fails_for_every_seed(self) -> None:
        for seed in (0, 1, 7, 12345, 2**40 + 3):
            with self.subTest(seed=seed):
                r = self._evaluate(self.exp["rankings"]["method"], seed)
                for row in r["comparators"].values():
                    self.assertAlmostEqual(row["delta"], 0.20)
                    self.assertEqual(row["lb_one_sided"], 0.0)
                    self.assertTrue(row["delta_ge_010"])
                    self.assertFalse(row["superior"])
                self.assertFalse(r["decision"]["supported"])
                self.assertEqual(r["primary"], "composite_exact")

    def test_p9_rankings_supported(self) -> None:
        for seed in (0, 99):
            r = self._evaluate(self.exp["method_p9"]["rankings"], seed)
            for row in r["comparators"].values():
                self.assertAlmostEqual(row["delta"], 0.60)
                self.assertGreater(row["lb_one_sided"], 0)
                self.assertAlmostEqual(row["ceiling_1_minus_C"], 0.6)
            self.assertTrue(r["decision"]["supported"])
            self.assertEqual(r["method"]["composite_exact"], {"num": 5, "den": 5, "value": 1.0})

    def test_secondary_rows_and_baseline(self) -> None:
        ej = self.exp["equality_join"]
        baseline = {"rankings": ej["rankings"], "fallback": ej["fallback"]}
        r = self._evaluate(self.exp["rankings"]["method"], 0, baseline=baseline)
        sec = r["secondaries"]
        frac = lambda f: f"{f['num']}/{f['den']}"
        self.assertEqual(frac(sec["method"]["k5"]["micro"]), "18/20")
        self.assertEqual(frac(sec["comparator_1"]["k5"]["micro"]), "20/20")
        for e in ELEMENTS:
            self.assertEqual(frac(sec["method"]["k5"][e]), self.exp["per_type_primary"][e]["method"])
            self.assertEqual(frac(sec["comparator_1"]["k5"][e]), self.exp["per_type_primary"][e]["comparator"])
        # k = 1 per type, hand-derived from expected.rankings.comparator: record-ID ties put p01 first for
        # cmp:4002:2/author and cmp:4001:2/venue, p03 first for cmp:4003:1/author and /year
        self.assertEqual({e: frac(sec["method"]["k1"][e]) for e in ELEMENTS}, {"title": "4/5", "author": "4/5", "year": "5/5", "venue": "5/5"})
        self.assertEqual({e: frac(sec["comparator_1"]["k1"][e]) for e in ELEMENTS}, {"title": "5/5", "author": "3/5", "year": "4/5", "venue": "4/5"})
        self.assertEqual(frac(sec["method"]["k5"]["title_author"]), self.exp["title_author_primary"]["method"])
        self.assertEqual(frac(sec["comparator_1"]["k5"]["title_author"]), self.exp["title_author_primary"]["comparator"])
        self.assertEqual((frac(sec["method"]["k5"]["all_elements"]), frac(sec["comparator_1"]["k5"]["all_elements"])), ("18/20", "20/20"))
        self.assertEqual((frac(sec["all_composite_accuracy"]["method"]), frac(sec["all_composite_accuracy"]["comparator_1"])), ("3/5", "2/5"))
        self.assertEqual(frac(sec["retired_top5_element_micro"]["method"]), "18/20")
        b = r["baseline"]
        self.assertEqual(frac(b["composite_exact"]), "5/5")
        self.assertEqual(frac(b["fallback_all"]), "0/5")
        self.assertAlmostEqual(b["delta_method_minus_baseline"], -0.4)
        self.assertNotIn("lb_one_sided", b)
        diff = r["difficulty"]["comparator_1"]
        self.assertEqual({e: diff[e]["mean_ahead"] for e in ELEMENTS}, {"title": 0.0, "author": 0.6, "year": 0.2, "venue": 0.4})
        self.assertEqual({e: diff[e]["share_ge5"] for e in ELEMENTS}, {e: 0.0 for e in ELEMENTS})

    def test_evaluate_requires_validation(self) -> None:
        c = self.exp["rankings"]["comparator"]
        with self.assertRaises(RuntimeError):
            h1a.evaluate(self.exp["rankings"]["method"], {"a": c, "b": c}, None, self.gold, self.mask, self.comps, 0)
        broken = json.loads(json.dumps(self.exp["rankings"]["method"]))
        broken["cmp:4001:1"]["title"] = ["ndltd:p99"]
        with self.assertRaises(ValueError):
            h1a.evaluate(broken, {"a": c, "b": c}, None, self.gold, self.mask, self.comps, 0, pools=self.pools)

    def test_validate_rankings(self) -> None:
        keys = h1a.all_keys(self.pools)
        good = self.exp["method_p9"]["rankings"]
        h1a.validate_rankings(good, self.pools, keys)
        h1a.validate_rankings(self.exp["rankings"]["method"], self.pools, keys)  # an empty list is an abstention, valid
        cases = {
            "outside": ("cmp:4002:1", "title", ["ndltd:p09", "ndltd:p01"], "outside the pool"),
            "duplicate": ("cmp:4002:1", "title", ["ndltd:p09", "ndltd:p09"], "duplicate"),
        }
        for name, (cid, e, ranked, message) in cases.items():
            bad = json.loads(json.dumps(good))
            bad[cid][e] = ranked
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, message) as ctx:
                h1a.validate_rankings(bad, self.pools, keys)
            self.assertIn(cid, str(ctx.exception))
        bad = json.loads(json.dumps(good))
        del bad["cmp:4003:1"]["venue"]
        with self.assertRaisesRegex(ValueError, r"missing key \(cmp:4003:1, venue\)"):
            h1a.validate_rankings(bad, self.pools, keys)
        imap = h1a.item_map(self.comps_list, MANIFEST_SHA)
        self.assertTrue(all(len(i) == 17 for i in imap))
        inverse = {cid: iid for iid, cid in imap.items()}
        keyed = {inverse[cid]: per for cid, per in good.items()}
        h1a.validate_rankings(keyed, self.pools, keys, item_map=imap)
        with self.assertRaisesRegex(ValueError, "missing key"):
            h1a.validate_rankings(keyed, self.pools, keys)  # item-keyed without the map
        keyed_bad = dict(keyed)
        keyed_bad["item:000000000000"] = good["cmp:4001:1"]
        with self.assertRaisesRegex(ValueError, "unknown item_id"):
            h1a.validate_rankings(keyed_bad, self.pools, keys, item_map=imap)

    def test_evaluate_with_item_keyed_inputs(self) -> None:
        imap = h1a.item_map(self.comps_list, MANIFEST_SHA)
        inverse = {cid: iid for iid, cid in imap.items()}
        key = lambda rankings: {inverse[cid]: per for cid, per in rankings.items()}
        c = key(self.exp["rankings"]["comparator"])
        r = h1a.evaluate(key(self.exp["method_p9"]["rankings"]), {"a": c, "b": c}, None, self.gold, self.mask, self.comps, 0,
                         item_map=imap, pools=self.pools)
        self.assertTrue(r["decision"]["supported"])


class EdgeContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = _load("fixture-h1a-edges.json")
        self.exp = self.fx["expected"]
        self.by_id = {c["composite_id"]: c for c in self.fx["composites"]}
        self.gold = h1a.flat(self.exp["gold_pool"])

    def test_components_input(self) -> None:
        want = self.exp["components"]
        base = [self.by_id[c] for c in want["input"]]
        mask = [k for k in h1a.element_mask(self.exp["pools"], self.gold) if k[0] in want["input"]]
        got = h1a.components(base, mask)
        self.assertEqual(got["component_of_composite"], want["component_of_composite"])
        self.assertEqual(got["members"], want["members"])
        self.assertEqual(got["reuse_counts"], dict(sorted(want["reuse_counts"].items())))
        self.assertEqual(got["primary_counts"], want["primary_counts"])
        self.assertEqual(got["primary_composites"], want["primary_composites"])

    def test_reuse_raises_naming_the_work(self) -> None:
        rc = self.fx["reuse_check"]
        base = [self.by_id[c] for c in rc["base"]]
        extra = {"edge:5002:1": self.by_id["edge:5002:1"], "edge:5004:1": rc["extra_composite"]}
        for cid in rc["adding_any_one_of"]:
            with self.subTest(add=cid), self.assertRaisesRegex(ValueError, "work:0628b8a5c0eba191"):
                h1a.components(base + [extra[cid]])

    def test_mask_edges(self) -> None:
        mask = h1a.element_mask(self.exp["pools"], self.gold)
        self.assertEqual([list(k) for k in mask], self.exp["primary_mask"])
        self.assertFalse([k for k in mask if k[0] == "edge:5003:2"])  # empty pool: nothing primary
        self.assertEqual([k[1] for k in mask if k[0] == "edge:5003:1"], ["author", "year"])  # k = 2 seam
        self.assertEqual(h1a.primary_set(mask), ["edge:5001:1", "edge:5002:1"])

    def test_gold_from_members_after_attachment(self) -> None:
        er = self.fx["entity_resolution"]
        members = er["members_after_attachment"]
        work_of = {r: w for w, rs in members.items() for r in rs}
        comps = [self.by_id[c] for c in ("edge:5001:1", "edge:5003:2")]
        pool_gold = h1a.nested(h1a.gold_sets(comps, work_of, members))
        self.assertEqual(pool_gold["edge:5001:1"], self.exp["gold_pool"]["edge:5001:1"])
        self.assertEqual(pool_gold["edge:5003:2"], self.exp["gold_pool"]["edge:5003:2"])
        native = h1a.nested(h1a.gold_sets(comps, work_of, members, native=True))
        self.assertEqual(native["edge:5001:1"]["title"], ["ncl:n01", "ncl:n04", "ndltd:e01", "ndltd:e02"])


class PowerTest(unittest.TestCase):
    SIZES = [2] * 60 + [1] * 40

    def test_infeasible_cell(self) -> None:
        row = h1a.power_cell(self.SIZES, {"p1": 0.16, "p2": 0.90, "delta": 0.15, "rho": 0.0, "kappa": 1.0}, 1)
        self.assertTrue(row["infeasible"])
        self.assertEqual(sum(1 for c in h1a.DEFAULT_GRID if c["p2"] + c["delta"] > 1 + 1e-12), 8)
        self.assertEqual(len(h1a.DEFAULT_GRID), 96)

    def test_size_at_delta_zero(self) -> None:
        for kappa in (0.5, 1.0):
            row = h1a.power_cell(self.SIZES, {"p1": 0.84, "p2": 0.84, "delta": 0.0, "rho": 0.3, "kappa": kappa}, 5, datasets=200, B=200)
            with self.subTest(kappa=kappa):
                self.assertLessEqual(row["P_lb1"], 0.05)
                self.assertLessEqual(row["P_lb2"], 0.05)
                self.assertLessEqual(row["P_both"], min(row["P_lb1"], row["P_lb2"]))

    def test_host_dependence_one(self) -> None:
        rng = random.Random(3)
        data = h1a.simulate_indicators([3] * 200, 0.3, 0.6, 0.7, 1.0, 1.0, rng)
        for comp in data:
            self.assertEqual(len(set(comp)), 1)

    def test_nesting_under_kappa_one(self) -> None:
        rng = random.Random(4)
        for p1, p2, q in ((0.16, 0.84, 0.94), (0.5, 0.5, 0.5), (0.2, 0.7, 0.7)):
            for comp in h1a.simulate_indicators([2] * 500, p1, p2, q, 0.3, 1.0, rng):
                for b1, b2, m in comp:
                    self.assertTrue(m >= b2 >= b1)

    def test_marginal_of_method(self) -> None:
        rng = random.Random(5)
        for q, kappa in ((0.94, 0.5), (0.5, 1.0)):
            data = h1a.simulate_indicators([1] * 10000, 0.16, 0.84, q, 0.3, kappa, rng)
            mean = sum(m for comp in data for _, _, m in comp) / 10000
            self.assertLess(abs(mean - q), 0.02)

    def test_reduced_table_deterministic_and_bounded(self) -> None:
        grid = [
            {"p1": 0.16, "p2": 0.84, "delta": 0.10, "rho": 0.3, "kappa": 1.0},
            {"p1": 0.84, "p2": 0.84, "delta": 0.10, "rho": 0.0, "kappa": 0.5},
            {"p1": 0.16, "p2": 0.90, "delta": 0.15, "rho": 0.0, "kappa": 1.0},
        ]
        a = h1a.power_table({"primary_composites": {"h:1": 2, "h:2": 1, "h:3": 0, **{f"h:x{i}": 2 for i in range(40)}}}, 11, grid=grid, datasets=30, B=100)
        b = h1a.power_table({"primary_composites": {"h:1": 2, "h:2": 1, "h:3": 0, **{f"h:x{i}": 2 for i in range(40)}}}, 11, grid=grid, datasets=30, B=100)
        self.assertEqual(a, b)
        self.assertEqual(a["n_components"], 42)
        for row in a["cells"]:
            if row["infeasible"]:
                continue
            self.assertLessEqual(row["P_both"], min(row["P_lb1"], row["P_lb2"]))
        self.assertTrue(a["cells"][2]["infeasible"])
        self.assertGreater(a["cells"][0]["P_lb1"], 0.9)  # comparator 1 at 0.16 is never binding


class PackageTest(unittest.TestCase):
    def test_manifest_and_seal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "pkg"
            base.mkdir()
            paths = []
            for name in h1a.PACKAGE_FILES:
                p = base / name
                p.write_text(name + "\n", encoding="utf-8")
                paths.append(p)
            m = h1a.package_manifest(paths, base)
            self.assertEqual(m["missing_required"], [])
            self.assertEqual(len(m["files"]), len(h1a.PACKAGE_FILES))
            with self.assertRaises(ValueError):
                h1a.seal_package(paths[1:], base, Path(tmp) / "h1a.tar")
            digest = h1a.seal_package(paths, base, Path(tmp) / "h1a.tar")
            self.assertEqual(len(digest), 64)


class FloorNativeTest(unittest.TestCase):
    def test_floor_and_native(self) -> None:
        fx = _load("fixture-h1a.json")
        exp = fx["expected"]
        gold = h1a.gold_sets(fx["composites"], fx["work_of"], fx["members"])
        mask = h1a.element_mask(exp["pools"], gold)
        native = h1a.gold_sets(fx["composites"], fx["work_of"], fx["members"], native=True)
        t = h1a.floor_and_native_tables({"p9": exp["method_p9"]["rankings"]}, {"p9": exp["rankings"]["comparator"]}, gold, mask,
                                        native_rankings={"p9": exp["method_p9"]["rankings"]}, gold_native=native)
        self.assertEqual(t["floor"]["p9"]["composite_exact_floor"]["num"], 2)
        self.assertAlmostEqual(t["floor"]["p9"]["llm_minus_floor"], 0.6)
        self.assertEqual(t["native"]["p9"]["title"]["num"], 5)


if __name__ == "__main__":
    unittest.main()
