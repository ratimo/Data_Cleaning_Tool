import unittest

import pandas as pd

from ml_model_advisor import assess_dataset_suitability, infer_problem_type, recommend_algorithms


class MLModelAdvisorTests(unittest.TestCase):
    def test_target_type_suggestion_distinguishes_numeric_categories_from_continuous_values(self):
        discrete = infer_problem_type(pd.Series([0, 1, 0, 1], name="flag"))
        continuous = infer_problem_type(pd.Series([0.2, 1.7, 2.4, 4.1], name="amount"))
        labels = infer_problem_type(pd.Series(["a", "b", "a", "c"], name="class"))

        self.assertEqual(discrete["suggested"], "classification")
        self.assertEqual(continuous["suggested"], "regression")
        self.assertEqual(labels["suggested"], "classification")
        self.assertTrue(discrete["override_allowed"])

    def test_advisor_returns_multiple_candidates_with_dataset_specific_tradeoffs(self):
        frame = pd.DataFrame({
            "linear": range(30),
            "category": ["a", "b", "c"] * 10,
            "target": [0, 1] * 15,
        })
        recommendations = recommend_algorithms(
            frame,
            ["linear", "category"],
            "classification",
            interpretability="high",
            training_speed="fast",
            nonlinear_relationships=False,
        )

        self.assertGreaterEqual(len(recommendations), 2)
        self.assertTrue(all(item["name"] and item["advantages"] and item["limitations"] for item in recommendations))
        self.assertTrue(any("skaala" in item["tradeoffs"].casefold() for item in recommendations))

    def test_suitability_reports_evidence_without_claiming_dataset_is_fit(self):
        frame = pd.DataFrame({
            "customer_id": [1, 2, 3, 4, 5, 6],
            "constant": [1] * 6,
            "segment": ["A", "A", "A", "A", "A", "B"],
            "after_outcome": [0, 1, 0, 1, 0, 1],
            "target": [0, 0, 0, 0, 0, 1],
        })
        report = assess_dataset_suitability(frame, "target", ["customer_id", "constant", "segment", "after_outcome"])

        self.assertEqual(report["rows"], 6)
        self.assertEqual(report["features"], 4)
        self.assertIn("customer_id", report["potential_identifiers"])
        self.assertIn("constant", report["constant_features"])
        self.assertEqual(report["duplicate_rows"], 0)
        self.assertTrue(report["warnings"])
        self.assertEqual(report["suitability_conclusion"], "not_assessed")
        self.assertIn("vuoto", " ".join(report["limitations"]).casefold())

    def test_regression_suitability_summarizes_numeric_target_distribution(self):
        frame = pd.DataFrame({"feature": [1, 2, 3, 4], "target": [10.0, 20.0, 20.0, 50.0]})
        report = assess_dataset_suitability(frame, "target", ["feature"], task="regression")

        self.assertEqual(report["target_summary"]["count"], 4)
        self.assertEqual(report["target_summary"]["median"], 20.0)
        self.assertEqual(report["target_summary"]["minimum"], 10.0)

    def test_unknown_target_or_duplicate_feature_names_fail_clearly(self):
        frame = pd.DataFrame({"x": [1, 2]})
        with self.assertRaisesRegex(ValueError, "target"):
            assess_dataset_suitability(frame, "missing", ["x"])


if __name__ == "__main__":
    unittest.main()
