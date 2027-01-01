import unittest

import numpy as np
import pandas as pd

from ml_model_training import model_leaderboard, train_candidates, tune_model


class MLModelTuningTests(unittest.TestCase):
    def setUp(self):
        values = np.arange(90)
        self.frame = pd.DataFrame({"signal": values, "noise": values % 7})
        self.frame["target"] = (values > 45).astype(int)
        self.experiment = train_candidates(
            self.frame,
            target="target",
            feature_columns=["signal", "noise"],
            task="classification",
            model_keys=["decision_tree_classifier", "logistic_regression"],
            strategy="stratified",
            cv_folds=3,
            primary_metric="balanced_accuracy",
            random_state=17,
        )

    def test_grid_search_uses_development_cv_and_leaves_untouched_test_split_alone(self):
        test_positions = self.experiment["_split_data"].test_positions.copy()
        result = tune_model(
            self.experiment,
            "decision_tree_classifier",
            {"model__max_depth": [1, 2, 3], "model__min_samples_leaf": [1, 3]},
            method="grid",
            budget=6,
        )

        np.testing.assert_array_equal(self.experiment["_split_data"].test_positions, test_positions)
        self.assertIn(result["best_parameters"]["model__max_depth"], [1, 2, 3])
        self.assertEqual(self.experiment["final_test_evaluated_model"], None)
        self.assertEqual(self.experiment["models"]["decision_tree_classifier"]["search"]["method"], "grid")

    def test_randomized_search_is_reproducible_and_parameter_names_are_safe(self):
        options = {"model__C": [0.1, 1.0, 10.0]}
        first = tune_model(self.experiment, "logistic_regression", options, method="randomized", budget=2, random_state=23)
        second = tune_model(self.experiment, "logistic_regression", options, method="randomized", budget=2, random_state=23)

        self.assertEqual(first["best_parameters"], second["best_parameters"])
        self.assertEqual(first["best_parameters"]["model__C"], second["best_parameters"]["model__C"])
        with self.assertRaisesRegex(ValueError, "only model hyperparameters"):
            tune_model(self.experiment, "logistic_regression", {"preprocessor__transformers": [object()]}, method="grid", budget=1)

    def test_grid_size_and_search_budget_are_bounded(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            tune_model(self.experiment, "decision_tree_classifier", {"model__max_depth": list(range(60))}, method="grid", budget=5)
        with self.assertRaisesRegex(ValueError, "between"):
            tune_model(self.experiment, "decision_tree_classifier", {"model__max_depth": [1, 2]}, method="randomized", budget=0)

    def test_leaderboard_sorts_validation_metric_and_exposes_direction(self):
        table = model_leaderboard(self.experiment)
        self.assertIn("CV-keskiarvo", table.columns)
        self.assertIn("CV-hajonta", table.columns)
        self.assertIn("Yleistämisero", table.columns)
        self.assertIn("Parempi", table.columns)
        self.assertEqual(table.iloc[0]["CV-keskiarvo"], max(item["cv_mean"] for item in self.experiment["models"].values()))

    def test_multiclass_svm_search_maps_public_parameters_to_wrapped_estimator(self):
        values = np.linspace(-3.0, 3.0, 90)
        frame = pd.DataFrame({"signal": values, "target": np.tile(["a", "b", "c"], 30)})
        experiment = train_candidates(
            frame, target="target", feature_columns=["signal"], task="classification",
            model_keys=["support_vector_classifier"], strategy="stratified", cv_folds=3,
            primary_metric="roc_auc", random_state=17,
        )

        result = tune_model(
            experiment, "support_vector_classifier", {"model__C": [0.1, 1.0]},
            method="grid", budget=2, random_state=17,
        )

        self.assertIn(result["best_parameters"]["model__C"], [0.1, 1.0])
        self.assertEqual(experiment["final_test_evaluated_model"], None)


if __name__ == "__main__":
    unittest.main()
