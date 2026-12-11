import itertools
import json
import math
import random
import unittest
from dataclasses import replace
from pathlib import Path

from citelink.h2_score import (
    BETAS,
    ELEMENTS,
    H2_LINKER_CONFIG,
    best1,
    distinct_works,
    passed,
    score,
    search_succeeded,
    split_sets,
    supports,
    threshold,
    verdict,
    verdict_class,
)
from citelink.linker import LinkerConfig

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "fixture-h2.json").read_text(encoding="utf-8"))


def _t(value):
    return math.inf if value == "inf" else float(value)


def f0_deficit(sup):
    """Rejected alternative F0: best two-record union minus best1."""
    best_union = max(
        (len(set(a) | set(b)) for a, b in itertools.combinations(sup.values(), 2)),
        default=best1(sup),
    )
    return max(best_union, best1(sup)) - best1(sup)


def _cal_scores(spec):
    return [0.0] * spec["zeros"] + list(spec["others"])


def _table_map(case):
    """A support map realizing a table case's injected booleans."""
    channel = "hit" if case["search_succeeded"] else "error"
    if case["passed"]:
        elems = {"title": ["r1"], "author": ["r1"], "year": ["r1"]}
    elif case["split_disjoint"]:
        elems = {"title": ["r1"], "author": ["r2"]}
    else:  # one record supports title and author: a single distinct record
        elems = {"title": ["r1"], "author": ["r1"]}
    return {
        "channels": {"ndltd": channel, "ncl": channel},
        "elements": {
            e: {"records": [{"record_id": r, "source": "ndltd", "score": 1.0} for r in elems.get(e, [])]}
            for e in ELEMENTS
        },
    }


class ConfigTests(unittest.TestCase):
    def test_only_top_k_deviates(self):
        self.assertEqual(H2_LINKER_CONFIG, replace(LinkerConfig(), top_k=1_000_000))
        cfg = FIXTURE["linker_config"]
        for key, value in cfg.items():
            self.assertEqual(getattr(H2_LINKER_CONFIG, key), value, key)
        self.assertEqual(BETAS, (0.01, 0.025))

    def test_verdict_classes_match_fixture(self):
        for v, cls in FIXTURE["verdict_classes"].items():
            self.assertEqual(verdict_class(v), cls)


class ScoreCaseTests(unittest.TestCase):
    def test_score_cases(self):
        for case in FIXTURE["score_cases"]:
            with self.subTest(case=case["id"]):
                sm, exp, t = case["support_map"], case["expected"], _t(case["t"])
                sup = supports(sm)
                if case["parse_ok"]:
                    s = score(sm)
                    title_ids, author_ids = split_sets(sup)
                    split = bool(title_ids) and bool(author_ids) and not (title_ids & author_ids)
                    self.assertEqual(passed(sup), exp["passed"])
                    self.assertEqual(best1(sup), exp["best1"])
                    self.assertEqual(split, exp["split"])
                    self.assertEqual(s, exp["s"])
                else:
                    s = 0.0
                self.assertEqual(verdict(case["parse_ok"], sm, s, t), exp["verdict"])
                self.assertEqual(verdict_class(exp["verdict"]), exp["class"])
                if "s_deficit_F0" in exp:
                    self.assertEqual(f0_deficit(sup), exp["s_deficit_F0"])
                if "search_succeeded" in exp:
                    self.assertEqual(search_succeeded(sm), exp["search_succeeded"])
                if "verdict_at_t_alt" in exp:
                    self.assertEqual(verdict(True, sm, s, _t(case["t_alt"])), exp["verdict_at_t_alt"])
                if "distinct_works" in exp:
                    self.assertEqual(distinct_works(sup), exp["distinct_works"])
                if "venue_supported" in exp:
                    self.assertEqual(bool(sm["elements"]["venue"]["records"]), exp["venue_supported"])

    def test_s16_parse_failure_ignores_support_map(self):
        case = next(c for c in FIXTURE["score_cases"] if c["id"].startswith("S16"))
        self.assertEqual(verdict(False, case["support_map"], 99.0, 0.0), "Warning – unparsed")

    def test_unparsed_with_none(self):
        self.assertEqual(verdict(False, None, 0, 0), "Warning – unparsed")

    def test_none_map_rejected_when_parsed(self):
        with self.assertRaises(ValueError):
            verdict(True, None, 0, 0)

    def test_full_tuple_never_read(self):
        case = next(c for c in FIXTURE["score_cases"] if c["id"].startswith("S17"))
        sm = dict(case["support_map"])
        sm.pop("full_tuple", None)
        self.assertEqual(verdict(True, sm, score(sm), 0.0), "Passed")

    def test_invariant_to_record_and_element_order(self):
        rng = random.Random(7)
        for case in FIXTURE["score_cases"]:
            sm = case["support_map"]
            expected = score(sm)
            for _ in range(20):
                items = list(sm["elements"].items())
                rng.shuffle(items)
                elements = {}
                for name, body in items:
                    records = list(body["records"])
                    rng.shuffle(records)
                    elements[name] = {**body, "records": records}
                with self.subTest(case=case["id"]):
                    self.assertEqual(score({**sm, "elements": elements}), expected)


class TableCaseTests(unittest.TestCase):
    def test_table_cases(self):
        for case in FIXTURE["table_cases"]:
            with self.subTest(case=case["id"]):
                sm = _table_map(case)
                self.assertEqual(search_succeeded(sm), case["search_succeeded"])
                self.assertEqual(passed(supports(sm)), case["passed"])
                v = verdict(case["parse_ok"], sm, case["s"], _t(case["t"]))
                self.assertEqual(v, case["expected_verdict"])
                self.assertEqual(verdict_class(v), case["expected_class"])


class ThresholdCaseTests(unittest.TestCase):
    def test_threshold_cases(self):
        for case in FIXTURE["threshold_cases"]:
            with self.subTest(case=case["id"]):
                scores = _cal_scores(case["cal_scores_spec"])
                if "expected_error" in case:
                    with self.assertRaises(ValueError) as ctx:
                        threshold(scores, case["beta"])
                    self.assertIn(case["expected_error"], str(ctx.exception))
                    continue
                m = len(scores)
                k = math.ceil(round((m + 1) * (1 - case["beta"]), 9))
                self.assertEqual(k, case["expected_k"])
                self.assertEqual(threshold(scores, case["beta"]), _t(case["expected_t"]))


# Scores at or above each element's support threshold (title/venue 0.85, author/year 0.5).
SUPPORT_SCORES = {"title": [0.85, 0.9, 0.95, 1.0], "author": [0.5, 0.75, 1.0],
                  "year": [0.5, 1.0], "venue": [0.85, 0.9, 1.0]}


class PropertyTests(unittest.TestCase):
    def test_random_support_maps(self):
        rng = random.Random(20261021)
        positives = 0
        for _ in range(500):
            n_rec = rng.randint(0, 6)
            ids = [f"ndltd:p{i}" for i in range(n_rec)]
            elements = {}
            for e in ELEMENTS:
                chosen = [r for r in ids if rng.random() < 0.35]
                elements[e] = {"records": [
                    {"record_id": r, "source": "ndltd", "score": rng.choice(SUPPORT_SCORES[e])}
                    for r in chosen
                ]}
            sm = {"channels": {"ndltd": "hit", "ncl": "hit"}, "elements": elements}
            sup = supports(sm)
            s = score(sm)
            if s > 0:
                positives += 1
                self.assertGreaterEqual(distinct_works(sup), 2)
                self.assertTrue(1.5 < s <= 4.0)
                self.assertEqual(verdict(True, sm, s, 0.0), "Suspected composite")
            if passed(sup):
                self.assertEqual(s, 0.0)
        self.assertGreater(positives, 0)

    def test_rounding_four_decimals(self):
        sm = {"channels": {"ndltd": "hit", "ncl": "hit"}, "elements": {
            "title": {"records": [{"record_id": "a", "score": 0.86}]},
            "author": {"records": [{"record_id": "b", "score": 1.0}]},
            "year": {"records": [{"record_id": "a", "score": 1.0}]},
            "venue": {"records": []},
        }}
        self.assertEqual(score(sm), round(2 + (0.86 + 2) / 3, 4))


if __name__ == "__main__":
    unittest.main()
