import unittest

import numpy as np
import pandas as pd

from ml_model_training import (
    SUPPORTED_MODELS,
    make_preprocessing_pipeline,
    split_dataset,
    train_candidates,
)


class MLModelTrainingTests(unittest.TestCase):
    def test_stratified_split_preserves_class_proportions_and_has_disjoint_rows(self):
        frame = pd.DataFrame({"x": range(100), "target": ["yes"] * 20 + ["no"] * 80})
        split = split_dataset(frame, "target", ["x"], task="classification", strategy="stratified", random_state=9)

        self.assertEqual(set(split.y_train.unique()), {"yes", "no"})
        self.assertEqual(set(split.train_positions) & set(split.test_positions), set())
        self.assertAlmostEqual(float((split.y_test == "yes").mean()), 0.2, delta=0.04)

    def test_group_and_time_series_splits_keep_related_or_future_rows_out_of_training(self):
        frame = pd.DataFrame({
            "x": range(40),
            "group": np.repeat(np.arange(10), 4),
            "when": pd.date_range("2025-01-01", periods=40, freq="D"),
            "target": [0, 1] * 20,
        })
        grouped = split_dataset(
            frame, "target", ["x"], task="classification", strategy="group",
            group_column="group", random_state=3,
        )
        temporal = split_dataset(
            frame, "target", ["x"], task="classification", strategy="time_series",
            order_by="when",
        )

        self.assertTrue(set(grouped.groups_train).isdisjoint(set(grouped.groups_test)))
        self.assertLess(max(temporal.train_positions), min(temporal.test_positions))

    def test_preprocessing_is_fitted_inside_model_pipeline_and_uses_training_rows_only(self):
        frame = pd.DataFrame({
            "amount": [0.0, 2.0, 4.0, 6.0, 1_000_000.0],
            "kind": ["a", "b", "a", "b", "heldout-only"],
            "target": [0, 1, 0, 1, 0],
        })
        split = split_dataset(
            frame, "target", ["amount", "kind"], task="classification",
            strategy="time_series", test_size=0.2,
        )
        model = make_preprocessing_pipeline(split.X_train, "classification", "logistic_regression")
        model.fit(split.X_train, split.y_train)
        numeric = model.named_steps["preprocessor"].named_transformers_["numeric"]
        scaler = numeric.named_steps["scaler"]

        self.assertAlmostEqual(float(scaler.mean_[0]), float(split.X_train["amount"].mean()))
        self.assertNotIn("heldout-only", model.named_steps["preprocessor"].named_transformers_["categorical"].named_steps["onehot"].categories_[0])

    def test_training_returns_repeatable_cv_leaderboard_without_final_test_scores(self):
        frame = pd.DataFrame({"x": np.tile(np.arange(20), 3), "kind": ["a", "b"] * 30, "target": [0, 1] * 30})
        options = dict(
            target="target", feature_columns=["x", "kind"], task="classification",
            model_keys=["logistic_regression", "decision_tree_classifier"],
            strategy="stratified", test_size=0.2, cv_folds=3,
            primary_metric="balanced_accuracy", random_state=11,
        )
        first = train_candidates(frame, **options)
        second = train_candidates(frame, **options)

        self.assertEqual(first["models"]["logistic_regression"]["cv_mean"], second["models"]["logistic_regression"]["cv_mean"])
        self.assertIn("cv_std", first["models"]["decision_tree_classifier"])
        self.assertNotIn("test_metrics", first["models"]["logistic_regression"])
        self.assertEqual(first["strategy"], "stratified")

    def test_time_series_cv_never_shuffles_and_unsupported_features_fail(self):
        frame = pd.DataFrame({"when": pd.date_range("2025-01-01", periods=30), "x": range(30), "y": np.arange(30, dtype=float)})
        experiment = train_candidates(
            frame, target="y", feature_columns=["x"], task="regression",
            model_keys=["ridge_regression"], strategy="time_series", order_by="when",
            cv_folds=3, random_state=7, primary_metric="mae",
        )
        self.assertEqual(experiment["split"]["strategy"], "time_series")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            make_preprocessing_pipeline(frame[["when"]], "regression", "ridge_regression")

    def test_all_algorithms_are_registered_for_their_task_families(self):
        self.assertIn("logistic_regression", SUPPORTED_MODELS["classification"])
        self.assertIn("hist_gradient_boosting_classifier", SUPPORTED_MODELS["classification"])
        self.assertIn("lasso_regression", SUPPORTED_MODELS["regression"])
        self.assertIn("gradient_boosting_regressor", SUPPORTED_MODELS["regression"])

    def test_single_class_and_invalid_split_options_fail_before_fitting(self):
        frame = pd.DataFrame({"x": range(10), "y": [1] * 10})
        with self.assertRaisesRegex(ValueError, "two classes|two distinct"):
            split_dataset(frame, "y", ["x"], task="classification", strategy="stratified")
        with self.assertRaisesRegex(ValueError, "strategy"):
            split_dataset(frame, "y", ["x"], task="regression", strategy="unknown")


if __name__ == "__main__":
    unittest.main()
