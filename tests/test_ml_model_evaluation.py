import unittest

import numpy as np
import pandas as pd

from ml_model_evaluation import (
    analyze_generalization,
    compute_metrics,
    cross_validated_predictions,
    evaluate_final_test,
    learning_curve_data,
    permutation_feature_importance,
)
from metric_explanations import explain_metric
from ml_model_training import train_candidates


class MLModelEvaluationTests(unittest.TestCase):
    def test_all_supported_model_metrics_are_registered_in_the_shared_explanation_system(self):
        metric_keys = [
            "accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc",
            "pr_auc", "log_loss", "mae", "mse", "rmse", "r2", "median_absolute_error", "mape",
        ]
        for key in metric_keys:
            with self.subTest(metric=key):
                explanation = explain_metric(key)
                self.assertTrue(explanation["definition"])
                self.assertTrue(explanation["calculation"])
                self.assertTrue(explanation["potential_concerns"])
                self.assertTrue(explanation["ml_relevance"])
                self.assertTrue(explanation["suggested_actions"])

    def test_imbalanced_classification_metrics_show_accuracy_can_hide_zero_recall(self):
        y_true = np.array([0] * 95 + [1] * 5)
        y_pred = np.zeros(100, dtype=int)
        probabilities = np.column_stack([np.full(100, 0.95), np.full(100, 0.05)])
        metrics = compute_metrics(y_true, y_pred, "classification", y_proba=probabilities, classes=[0, 1], positive_label=1)

        self.assertAlmostEqual(metrics["accuracy"], 0.95)
        self.assertEqual(metrics["recall_macro"], 0.5)
        self.assertEqual(metrics["per_class_metrics"][1]["recall"], 0.0)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["majority_accuracy_baseline"], 0.95)
        self.assertIsNotNone(metrics["roc_auc"])

    def test_regression_metrics_have_expected_units_and_negative_r2_is_possible(self):
        metrics = compute_metrics([1, 2, 3], [1, 3, 2], "regression")
        poor = compute_metrics([1, 2, 3], [10, 10, 10], "regression")

        self.assertAlmostEqual(metrics["mae"], 2 / 3)
        self.assertAlmostEqual(metrics["mse"], 2 / 3)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2 / 3))
        self.assertAlmostEqual(metrics["median_absolute_error"], 1.0)
        self.assertLess(poor["r2"], 0)

    def test_classification_ranking_metrics_accept_decision_scores_without_probabilities(self):
        metrics = compute_metrics(
            [0, 0, 1, 1], [0, 0, 1, 0], "classification",
            y_score=[-1.0, -0.5, 0.6, -0.6], classes=[0, 1], positive_label=1,
        )

        self.assertAlmostEqual(metrics["roc_auc"], 0.75)
        self.assertGreater(metrics["pr_auc"], 0.5)
        self.assertIsNone(metrics["log_loss"])
        self.assertIn("todennäköisyydet", " ".join(metrics["metric_notes"]))

    def test_mape_is_unavailable_when_target_contains_zero(self):
        metrics = compute_metrics([0, 2, 3], [1, 2, 4], "regression")
        self.assertIsNone(metrics["mape"])
        self.assertIn("nollan", " ".join(metrics["metric_notes"]).casefold())

    def test_generalization_does_not_apply_a_universal_gap_threshold(self):
        report = analyze_generalization(0.9, 0.72, 0.7, higher_is_better=True)
        flagged = analyze_generalization(0.9, 0.72, 0.7, higher_is_better=True, gap_tolerance=0.1)

        self.assertEqual(report["status"], "no_threshold")
        self.assertEqual(flagged["status"], "possible_overfitting")
        self.assertIn("ei takaa", report["interpretation"])

    def test_cv_validation_predictions_and_learning_curves_use_development_rows(self):
        frame = pd.DataFrame({"x": np.tile(np.arange(15), 4), "target": [0, 1] * 30})
        experiment = train_candidates(
            frame, target="target", feature_columns=["x"], task="classification",
            model_keys=["decision_tree_classifier"], strategy="stratified", cv_folds=3,
            primary_metric="f1_weighted", random_state=5,
        )
        validation = cross_validated_predictions(experiment, "decision_tree_classifier")
        curve = learning_curve_data(experiment, "decision_tree_classifier", points=3)

        self.assertGreater(len(validation["y_true"]), 0)
        self.assertTrue(set(validation["row_positions"]).isdisjoint(set(experiment["_split_data"].test_positions)))
        self.assertEqual(len(curve), 3)
        self.assertIn("train_score_mean", curve.columns)
        self.assertIn("validation_score_mean", curve.columns)

    def test_svm_uses_decision_scores_for_roc_auc_without_deprecated_probabilities(self):
        values = np.linspace(-3.0, 3.0, 90)
        frame = pd.DataFrame({"x": values, "target": (values > 0).astype(int)})
        experiment = train_candidates(
            frame, target="target", feature_columns=["x"], task="classification",
            model_keys=["support_vector_classifier"], strategy="stratified", cv_folds=3,
            primary_metric="roc_auc", random_state=9,
        )
        validation = cross_validated_predictions(experiment, "support_vector_classifier")

        self.assertIsNone(validation["y_proba"])
        self.assertIsNotNone(validation["y_score"])
        self.assertGreaterEqual(validation["metrics"]["roc_auc"], 0.9)
        self.assertIsNone(validation["metrics"]["log_loss"])

    def test_multiclass_svm_calibrates_probabilities_for_ovr_metrics(self):
        values = np.linspace(-3.0, 3.0, 90)
        frame = pd.DataFrame({"x": values, "target": np.tile(["a", "b", "c"], 30)})
        experiment = train_candidates(
            frame, target="target", feature_columns=["x"], task="classification",
            model_keys=["support_vector_classifier"], strategy="stratified", cv_folds=3,
            primary_metric="roc_auc", random_state=10,
        )
        validation = cross_validated_predictions(experiment, "support_vector_classifier")

        self.assertIsNotNone(validation["y_proba"])
        self.assertEqual(validation["y_proba"].shape[1], 3)
        self.assertIsNotNone(validation["metrics"]["roc_auc"])
        self.assertIsNotNone(validation["metrics"]["log_loss"])

    def test_final_holdout_evaluation_is_explicit_and_allows_one_locked_model(self):
        frame = pd.DataFrame({"x": np.arange(60), "target": [0, 1] * 30})
        experiment = train_candidates(
            frame, target="target", feature_columns=["x"], task="classification",
            model_keys=["logistic_regression", "decision_tree_classifier"],
            strategy="stratified", cv_folds=3, primary_metric="balanced_accuracy", random_state=3,
        )
        evaluation = evaluate_final_test(experiment, "logistic_regression")

        self.assertTrue(evaluation["final_test"])
        self.assertIn("accuracy", evaluation["metrics"])
        with self.assertRaisesRegex(ValueError, "already evaluated"):
            evaluate_final_test(experiment, "decision_tree_classifier")
        with self.assertRaisesRegex(ValueError, "final test"):
            permutation_feature_importance(experiment, "decision_tree_classifier")

    def test_permutation_importance_requires_final_evaluation_and_returns_caveat(self):
        rng = np.random.default_rng(4)
        frame = pd.DataFrame({"signal": rng.normal(size=120), "noise": rng.normal(size=120)})
        frame["target"] = (frame["signal"] > 0).astype(int)
        experiment = train_candidates(
            frame, target="target", feature_columns=["signal", "noise"], task="classification",
            model_keys=["random_forest_classifier"], strategy="stratified", cv_folds=3,
            primary_metric="balanced_accuracy", random_state=4,
        )
        evaluate_final_test(experiment, "random_forest_classifier")
        importance = permutation_feature_importance(experiment, "random_forest_classifier", n_repeats=3)

        self.assertGreater(importance.iloc[0]["importance_mean"], importance.iloc[-1]["importance_mean"])
        self.assertIn("korreloituneet", importance.attrs["limitations"].casefold())


if __name__ == "__main__":
    unittest.main()
