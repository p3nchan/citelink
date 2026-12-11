from __future__ import annotations

import unittest

from citelink.leakage import (
    _assign_component_folds,
    _fit_format_cut_points,
    _format_feature_counts,
    _seed,
    longest_common_substring,
    mann_whitney_auc,
    run_screen,
)


MANIFEST = "a" * 64


def _paired_items(*, marker: bool = False, components: int = 10) -> list[dict]:
    items: list[dict] = []
    for number in range(components):
        component = f"component-{number:02d}"
        base = f"作者{number}（2020）。相同題名{number}。學校。"
        items.append(
            {
                "item_id": f"genuine-{number}",
                "component_id": component,
                "label": 0,
                "text": base,
            }
        )
        items.append(
            {
                "item_id": f"composite-{number}",
                "component_id": component,
                "label": 1,
                "text": base + (" §§§MARKER§§§" if marker else ""),
            }
        )
    return items


class LeakageScreenTests(unittest.TestCase):
    def test_trivial_surface_marker_fails(self) -> None:
        result = run_screen(_paired_items(marker=True), "surface", MANIFEST)
        self.assertEqual(result["status"], "failed")
        self.assertAlmostEqual(result["auc"], 1.0)
        self.assertIn("conditional uncertainty", result["reason"])

    def test_identical_surface_distributions_pass(self) -> None:
        result = run_screen(_paired_items(), "surface", MANIFEST)
        self.assertEqual(result["status"], "passed")
        self.assertAlmostEqual(result["auc"], 0.5)

    def test_four_components_are_not_passed(self) -> None:
        result = run_screen(
            _paired_items(marker=True, components=4), "surface", MANIFEST
        )
        self.assertEqual(result["status"], "not_passed")
        self.assertIn("fewer than 5", result["reason"])

    def test_one_class_training_fold_is_not_passed(self) -> None:
        items = [
            {
                "item_id": f"negative-{number}",
                "component_id": f"component-{number}",
                "label": 0,
                "text": f"negative {number}",
            }
            for number in range(5)
        ]
        items.append(
            {
                "item_id": "only-positive",
                "component_id": "component-0",
                "label": 1,
                "text": "positive",
            }
        )
        result = run_screen(items, "surface", MANIFEST)
        self.assertEqual(result["status"], "not_passed")
        self.assertIn("only one class", result["reason"])

    def test_components_never_cross_fold_boundaries(self) -> None:
        component_ids = ["c", "a", "b", "a", "c", "d", "e", "f"]
        assignments = _assign_component_folds(component_ids, _seed(MANIFEST))
        self.assertEqual(set(assignments), set(component_ids))
        self.assertEqual(len(assignments), len(set(component_ids)))
        self.assertTrue(all(0 <= fold < 5 for fold in assignments.values()))

    def test_same_seed_gives_identical_result_record(self) -> None:
        items = _paired_items(marker=True)
        self.assertEqual(
            run_screen(items, "surface", MANIFEST),
            run_screen(items, "surface", MANIFEST),
        )

    def test_mann_whitney_auc_counts_ties_as_half(self) -> None:
        self.assertEqual(mann_whitney_auc([3.0, 2.0], [2.0, 1.0]), 0.875)
        self.assertEqual(mann_whitney_auc([1.0], [1.0]), 0.5)

    def test_format_deciles_are_fit_without_held_out_texts(self) -> None:
        training = ["x", "xx", "xxx", "xxxx"]
        held_out = ["xxx"] + ["x" * 100] * 5
        train_cuts = _fit_format_cut_points(training)
        leaked_cuts = _fit_format_cut_points(training + held_out)
        train_features = _format_feature_counts("xxx", *train_cuts)
        leaked_features = _format_feature_counts("xxx", *leaked_cuts)
        self.assertIn("length_decile=6", train_features)
        self.assertIn("length_decile=3", leaked_features)
        self.assertNotEqual(train_features, leaked_features)

    def test_lcs_examples_include_cjk_and_empty_strings(self) -> None:
        self.assertEqual(longest_common_substring("abcXYZ", "00XYZ11"), 3)
        self.assertEqual(longest_common_substring("研究方法", "新研究成果"), 2)
        self.assertEqual(longest_common_substring("", "研究"), 0)
        self.assertEqual(longest_common_substring("abc", "DEF"), 0)


if __name__ == "__main__":
    unittest.main()
