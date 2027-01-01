import unittest

import numpy as np
import pandas as pd

from ml_readiness import analyze_ml_readiness, compare_dataset_schemas


def checks_by_key(result):
    return {item["key"]: item for item in result["checks"]}


class MLReadinessTests(unittest.TestCase):
    def test_model_family_changes_scaling_guidance_without_claiming_performance(self):
        frame = pd.DataFrame({"income": [10.0, 20.0, 40.0], "target": [0, 1, 0]})
        linear = checks_by_key(analyze_ml_readiness(frame, target="target", task_type="classification", model_family="linear"))
        trees = checks_by_key(analyze_ml_readiness(frame, target="target", task_type="classification", model_family="tree"))

        self.assertEqual(linear["feature_scaling"]["status"], "review")
        self.assertEqual(trees["feature_scaling"]["status"], "informational")
        self.assertIn("takaa", linear["limitations"].get("evidence", "").casefold())

    def test_missing_target_constants_cardinality_and_imbalance_are_data_derived(self):
        frame = pd.DataFrame({
            "target": pd.Series(["yes"] * 18 + ["no", None], dtype="string"),
            "constant": [1] * 20,
            "category": [f"c{i}" for i in range(20)],
            "sparse": [1.0, np.nan] + [2.0] * 18,
        })
        checks = checks_by_key(analyze_ml_readiness(
            frame,
            target="target",
            task_type="classification",
            model_family="distance",
            cardinality_threshold=10,
            minority_share_threshold=0.15,
        ))
        self.assertEqual(checks["target_missing"]["status"], "potential_issue")
        self.assertEqual(checks["class_imbalance"]["status"], "review")
        self.assertEqual(checks["constant_features"]["status"], "potential_issue")
        self.assertEqual(checks["high_cardinality"]["status"], "review")
        self.assertEqual(checks["feature_missing"]["status"], "review")

    def test_correlation_and_identifier_candidates_use_configured_thresholds(self):
        frame = pd.DataFrame({
            "record_id": list(range(1, 11)),
            "x": np.arange(10, dtype=float),
            "x_copy": np.arange(10, dtype=float) * 2,
            "category": ["a", "b"] * 5,
        })
        result = analyze_ml_readiness(frame, model_family="other", correlation_threshold=0.99)
        checks = checks_by_key(result)
        self.assertEqual(checks["correlated_features"]["status"], "review")
        self.assertIn("record_id", checks["identifier_candidates"]["columns"])
        self.assertIn(("x", "x_copy"), checks["correlated_features"]["pairs"])

    def test_leakage_warnings_are_heuristic_and_do_not_assert_causality(self):
        frame = pd.DataFrame({"customer_id": ["a", "b", "c"], "outcome_after": [1, 0, 1], "target": [1, 0, 1]})
        result = analyze_ml_readiness(frame, target="target", task_type="classification")
        checks = checks_by_key(result)
        self.assertEqual(checks["leakage_risks"]["status"], "review")
        self.assertIn("outcome_after", checks["leakage_risks"]["columns"])
        self.assertIn("heur", checks["leakage_risks"]["evidence"].casefold())
        self.assertEqual(checks["train_test_consistency"]["status"], "review")

    def test_empty_all_null_and_unselected_target_cases_are_safe(self):
        empty_result = analyze_ml_readiness(pd.DataFrame())
        self.assertEqual(empty_result["rows"], 0)
        self.assertEqual(checks_by_key(empty_result)["target"]["status"], "informational")

        all_null = pd.DataFrame({"target": [None, None], "feature": [np.nan, np.nan]})
        result = analyze_ml_readiness(all_null, target="target", task_type="classification")
        self.assertEqual(checks_by_key(result)["target_missing"]["status"], "potential_issue")
        with self.assertRaisesRegex(ValueError, "target"):
            analyze_ml_readiness(all_null, target="absent")

    def test_train_test_schema_comparison_reports_missing_extra_and_type_changes(self):
        training = pd.DataFrame({"amount": pd.Series([1.0, 2.0], dtype="float64"), "kind": ["a", "b"]})
        holdout = pd.DataFrame({"amount": ["1", "2"], "new_feature": [True, False]})
        comparison = compare_dataset_schemas(training, holdout)
        self.assertEqual(comparison["missing_columns"], ["kind"])
        self.assertEqual(comparison["unexpected_columns"], ["new_feature"])
        self.assertEqual(comparison["dtype_mismatches"][0]["column"], "amount")

    def test_invalid_review_thresholds_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "correlation_threshold"):
            analyze_ml_readiness(pd.DataFrame({"x": [1, 2]}), correlation_threshold=1.1)


    def test_correlation_review_uses_a_bounded_explicit_column_set(self):
        frame = pd.DataFrame({f"n{index}": np.arange(10) for index in range(80)})
        selected = ["n0", "n1", "n2"]
        result = analyze_ml_readiness(frame, correlation_columns=selected)
        check = checks_by_key(result)["correlated_features"]
        self.assertEqual(check["columns_checked"], selected)
        self.assertIn("3 / 80", check["evidence"])
        with self.assertRaisesRegex(ValueError, "at most 50"):
            analyze_ml_readiness(frame, correlation_columns=[f"n{index}" for index in range(51)])

    def test_non_numeric_correlation_selection_is_rejected(self):
        frame = pd.DataFrame({"x": [1, 2], "label": ["a", "b"]})
        with self.assertRaisesRegex(ValueError, "numeric"):
            analyze_ml_readiness(frame, correlation_columns=["label"])

    def test_identifier_uniqueness_heuristic_threshold_is_configurable(self):
        frame = pd.DataFrame({"value": [1, 2, 3, 4, 5, 6, 7, 7, 7, 7]})
        baseline = checks_by_key(analyze_ml_readiness(frame))
        self.assertEqual(baseline["identifier_candidates"]["columns"], [])
        review = checks_by_key(analyze_ml_readiness(
            frame, identifier_unique_ratio_threshold=0.7, identifier_min_rows=5
        ))
        self.assertEqual(review["identifier_candidates"]["columns"], ["value"])
        report = analyze_ml_readiness(frame, identifier_unique_ratio_threshold=0.7, identifier_min_rows=5)
        self.assertEqual(report["thresholds"]["identifier_unique_ratio_threshold"], 0.7)
        self.assertEqual(report["thresholds"]["identifier_min_rows"], 5)

    def test_identifier_heuristic_threshold_arguments_are_validated(self):
        with self.assertRaisesRegex(ValueError, "identifier_unique_ratio_threshold"):
            analyze_ml_readiness(pd.DataFrame({"x": [1]}), identifier_unique_ratio_threshold=1.1)


if __name__ == "__main__":
    unittest.main()
