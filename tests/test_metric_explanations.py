import unittest

from metric_explanations import (
    METRIC_EXPLANATIONS,
    explain_metric,
    interpret_metric,
)


class MetricExplanationTests(unittest.TestCase):
    def test_user_visible_statistics_and_review_scores_have_explanations(self):
        required = {
            "outlier_percent", "iqr_rule", "zscore_threshold", "frequency",
            "similarity_score", "schema_consistency", "type_inference",
            "infinite_count", "unique_percent",
        }
        self.assertTrue(required.issubset(METRIC_EXPLANATIONS))

    def test_fuzzy_scores_and_outlier_rates_need_contextual_thresholds(self):
        self.assertEqual(interpret_metric("similarity_score", 94)["status"], "informational")
        fuzzy_review = interpret_metric("similarity_score", 94, {"review_threshold": 88})
        self.assertEqual(fuzzy_review["status"], "review")
        self.assertIn("todennäköisyys", fuzzy_review["reason"].casefold())
        self.assertEqual(interpret_metric("outlier_percent", 8)["status"], "informational")
        outlier_review = interpret_metric("outlier_percent", 8, {"review_threshold": 5})
        self.assertEqual(outlier_review["status"], "review")

    def test_infinities_and_unique_percent_have_contextual_statuses(self):
        self.assertEqual(interpret_metric("infinite_count", 0)["status"], "informational")
        self.assertEqual(interpret_metric("infinite_count", 2)["status"], "review")
        self.assertEqual(interpret_metric("unique_percent", 99)["status"], "informational")
        self.assertEqual(interpret_metric("unique_percent", 99, {"review_threshold": 95})["status"], "review")

    def test_each_metric_has_required_explanation_fields(self):
        required = {
            "name",
            "definition",
            "calculation",
            "interpretation",
            "potential_concerns",
            "ml_relevance",
            "suggested_actions",
        }
        self.assertGreaterEqual(len(METRIC_EXPLANATIONS), 20)
        for key, explanation in METRIC_EXPLANATIONS.items():
            with self.subTest(metric=key):
                self.assertEqual(set(explanation), required)
                self.assertTrue(all(explanation[field] for field in required))

    def test_missingness_status_uses_evidence_and_modeling_context(self):
        self.assertEqual(interpret_metric("missing_percent", 0)["status"], "informational")
        partial = interpret_metric("missing_percent", 12.5, {"role": "feature"})
        self.assertEqual(partial["status"], "review")
        all_missing = interpret_metric("missing_percent", 100, {"role": "feature"})
        self.assertEqual(all_missing["status"], "potential_issue")
        target_missing = interpret_metric("missing_percent", 100, {"role": "target"})
        self.assertEqual(target_missing["status"], "potential_issue")

    def test_skewness_and_correlation_require_explicit_review_thresholds(self):
        self.assertEqual(interpret_metric("skewness", 3.2)["status"], "informational")
        skewed = interpret_metric("skewness", 3.2, {"review_threshold": 2.0})
        self.assertEqual(skewed["status"], "review")
        self.assertEqual(interpret_metric("pearson", 0.99)["status"], "informational")
        correlated = interpret_metric("pearson", 0.99, {"review_threshold": 0.9})
        self.assertEqual(correlated["status"], "review")

    def test_quality_score_is_never_judged_as_universally_good_or_bad(self):
        explanation = explain_metric("quality_score")
        status = interpret_metric("quality_score", 100)
        self.assertEqual(status["status"], "informational")
        self.assertIn("mallin", status["reason"].casefold())
        self.assertIn("70%", explanation["calculation"])
        self.assertIn("30%", explanation["calculation"])

    def test_unavailable_metric_values_are_reported_without_numeric_casts(self):
        status = interpret_metric("quality_score", None)
        self.assertEqual(status["status"], "informational")
        self.assertIn("ei voi laskea", status["reason"].casefold())

    def test_duplicate_and_constant_statuses_are_review_hints_not_quality_verdicts(self):
        self.assertEqual(interpret_metric("duplicate_rows", 0)["status"], "informational")
        self.assertEqual(interpret_metric("duplicate_rows", 3)["status"], "review")
        self.assertEqual(interpret_metric("constant_feature", True, {"role": "feature"})["status"], "potential_issue")
        self.assertEqual(interpret_metric("constant_feature", True, {"role": "identifier"})["status"], "review")

    def test_unknown_metric_is_rejected(self):
        with self.assertRaises(KeyError):
            explain_metric("not_a_metric")


if __name__ == "__main__":
    unittest.main()
