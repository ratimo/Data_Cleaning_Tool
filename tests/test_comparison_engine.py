import unittest

import numpy as np
import pandas as pd

from comparison_engine import (
    append_transformation,
    apply_transformation_to_state,
    correlation_comparison,
    detect_outliers,
    initialize_dataset_state,
    replay_transformations,
    reset_transformations_in_state,
    undo_last_transformation,
    undo_transformation_in_state,
)


class ComparisonEngineTests(unittest.TestCase):
    def test_scaler_preserves_missing_and_infinite_values_for_constant_columns(self):
        original = pd.DataFrame({"constant": [5.0, 5.0, np.nan, np.inf]})
        transformed, _ = append_transformation(original, [], "scale", ["constant"], {"method": "standard"})
        self.assertEqual(transformed.loc[0, "constant"], 0.0)
        self.assertEqual(transformed.loc[1, "constant"], 0.0)
        self.assertTrue(np.isnan(transformed.loc[2, "constant"]))
        self.assertTrue(np.isinf(transformed.loc[3, "constant"]))

    def test_selected_history_reset_rejects_shifted_outlier_positions(self):
        original = pd.DataFrame({"value": [1.0, 2.0, 3.0, 100.0, 5.0]})
        _, history = append_transformation(original, [], "outlier_remove_positions", ["value"], {"positions": [0]})
        _, history = append_transformation(original, history, "outlier_remove_positions", ["value"], {"positions": [2]})
        with self.assertRaisesRegex(ValueError, "row positions"):
            reset_transformations_in_state(
                {"original_df": original, "transformation_history": history}, [1]
            )

    def test_removing_a_selected_history_step_replays_remaining_steps(self):
        state = {}
        initialize_dataset_state(state, pd.DataFrame({"value": [1.0, np.nan, 3.0], "text": [" a ", "b", "c"]}))
        apply_transformation_to_state(state, "fill_median", ["value"], {})
        apply_transformation_to_state(state, "drop_rows_missing", ["value"], {})

        reset_transformations_in_state(state, [1])

        self.assertEqual(len(state["transformation_history"]), 1)
        self.assertEqual(len(state["df"]), 2)
        self.assertEqual(state["transformation_history"][0]["affected_rows"], 1)

    def test_reset_all_keeps_working_dataset_separate_from_original(self):
        original = pd.DataFrame({"value": [1.0, np.nan]})
        state = {}
        initialize_dataset_state(state, original)
        apply_transformation_to_state(state, "fill_mean", ["value"], {})
        reset_transformations_in_state(state)
        self.assertIsNot(state["df"], state["original_df"])
        self.assertTrue(state["df"]["value"].isna().any())

    def test_session_state_keeps_original_immutable_and_undoes_applied_operations(self):
        original = pd.DataFrame({"score": [2.0, np.nan, 6.0]})
        state = {}
        initialize_dataset_state(state, original, "sample.csv")
        self.assertIsNot(state["df"], state["original_df"])
        apply_transformation_to_state(state, "fill_median", ["score"], {})
        displayed = state["df"].copy(deep=True)

        # Ordinary Streamlit reruns only read the working reference; they do not replay a new action.
        self.assertEqual(len(state["transformation_history"]), 1)
        pd.testing.assert_frame_equal(state["df"], displayed)
        self.assertIs(state["original_df"], state["source_df"])
        self.assertIsNot(state["df"], state["original_df"])
        self.assertTrue(state["original_df"]["score"].isna().any())
        restored = undo_transformation_in_state(state)

        pd.testing.assert_frame_equal(restored, original)
        self.assertEqual(state["transformation_history"], [])
        self.assertFalse(state["data_modified"])

    def test_history_replays_deterministically_and_undo_restores_previous_state(self):
        original = pd.DataFrame({"amount": [1.0, np.nan, 3.0], "kind": [" a ", "b", "a"]})
        history = []
        working, history = append_transformation(
            original, history, "fill_median", ["amount"], {}
        )
        working, history = append_transformation(
            original, history, "strip_whitespace", ["kind"], {}
        )

        replayed = replay_transformations(original, history)
        restored, shortened_history = undo_last_transformation(original, history)

        pd.testing.assert_frame_equal(replayed, working)
        pd.testing.assert_frame_equal(restored, pd.DataFrame({"amount": [1.0, 2.0, 3.0], "kind": [" a ", "b", "a"]}))
        self.assertEqual([item["order"] for item in history], [1, 2])
        self.assertEqual(len(shortened_history), 1)
        pd.testing.assert_frame_equal(original, pd.DataFrame({"amount": [1.0, np.nan, 3.0], "kind": [" a ", "b", "a"]}))

    def test_scaling_methods_store_parameters_and_handle_constant_and_infinite_values(self):
        original = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.inf], "constant": [5.0, 5.0, 5.0, 5.0]})
        working, history = append_transformation(
            original, [], "scale", ["x", "constant"],
            {"method": "minmax", "range": [0.0, 1.0]},
        )

        self.assertEqual(working["x"].iloc[:3].tolist(), [0.0, 0.5, 1.0])
        self.assertTrue(np.isinf(working["x"].iloc[3]))
        self.assertEqual(working["constant"].tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertIn("scale_parameters", history[0]["parameters"])
        self.assertEqual(replay_transformations(original, history)["x"].iloc[1], 0.5)

    def test_standard_robust_and_maxabs_scalers_match_documented_formulas(self):
        original = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0]})
        standard, _ = append_transformation(original, [], "scale", ["value"], {"method": "standard"})
        robust, _ = append_transformation(original, [], "scale", ["value"], {"method": "robust"})
        maxabs, _ = append_transformation(original, [], "scale", ["value"], {"method": "maxabs"})
        self.assertAlmostEqual(float(standard["value"].mean()), 0.0)
        self.assertAlmostEqual(float(standard["value"].std(ddof=0)), 1.0)
        self.assertAlmostEqual(float(robust["value"].median()), 0.0)
        self.assertAlmostEqual(float(maxabs["value"].max()), 1.0)

    def test_zscore_outlier_detection_and_explicit_row_removal(self):
        original = pd.DataFrame({"value": [0.0, 1.0, 2.0, 3.0, 100.0, np.inf]})
        found = detect_outliers(original["value"], method="zscore", threshold=1.5)
        self.assertEqual(found["count"], 1)
        cleaned, history = append_transformation(
            original, [], "outlier_remove_positions", ["value"], {"positions": found["positions"]}
        )
        self.assertEqual(len(cleaned), len(original) - 1)
        self.assertEqual(history[0]["affected_rows"], 1)
        self.assertTrue(np.isinf(original["value"].iloc[-1]))

    def test_reset_selected_columns_replays_as_a_deterministic_history_step(self):
        original = pd.DataFrame({"amount": [1.0, 2.0, np.nan, 4.0], "label": ["a", "b", "c", "d"]})
        transformed, history = append_transformation(original, [], "scale", ["amount"], {"method": "minmax"})
        transformed, history = append_transformation(original, history, "fill_custom", ["amount"], {"value": 9.0})
        reset, reset_history = append_transformation(original, history, "reset_columns", ["amount"], {})
        pd.testing.assert_series_equal(reset["amount"], original["amount"])
        self.assertEqual(reset["label"].tolist(), transformed["label"].tolist())
        pd.testing.assert_frame_equal(reset, replay_transformations(original, reset_history))
        self.assertEqual(reset_history[-1]["type"], "reset_columns")

    def test_reset_selected_columns_can_restore_a_previously_dropped_column(self):
        original = pd.DataFrame({"number": [1.0, 2.0], "nullable": [1.0, np.nan]})
        dropped, history = append_transformation(original, [], "drop_columns_missing", ["nullable"], {})
        restored, history = append_transformation(original, history, "reset_columns", ["nullable"], {})
        self.assertEqual(restored.columns.tolist(), ["number", "nullable"])
        pd.testing.assert_series_equal(restored["nullable"], original["nullable"])
        pd.testing.assert_frame_equal(restored, replay_transformations(original, history))

    def test_outlier_capping_handles_duplicate_row_index_labels(self):
        original = pd.DataFrame({"value": [1.0, 2.0, 3.0, 100.0]}, index=[0, 0, 1, 1])
        capped, _ = append_transformation(original, [], "outlier_cap", ["value"], {"method": "iqr", "threshold": 1.5})
        self.assertEqual(len(capped), 4)
        self.assertLess(capped["value"].iloc[3], 100.0)

    def test_missing_operations_support_custom_fill_and_column_drop(self):
        original = pd.DataFrame({"number": [1.0, np.nan], "flag": ["yes", None]})
        filled, history = append_transformation(
            original, [], "fill_custom", ["number", "flag"], {"value": "unknown"}
        )
        self.assertEqual(filled["number"].tolist(), [1.0, "unknown"])
        self.assertEqual(filled["flag"].tolist(), ["yes", "unknown"])
        dropped, drop_history = append_transformation(original, [], "drop_columns_missing", ["flag"], {})
        self.assertEqual(dropped.columns.tolist(), ["number"])
        self.assertEqual(drop_history[0]["affected_columns"], 1)

    def test_outlier_detection_and_capping_are_explicit_and_reproducible(self):
        original = pd.DataFrame({"value": [1.0, 2.0, 3.0, 100.0, np.inf]})
        found = detect_outliers(original["value"], method="iqr", threshold=1.5)
        self.assertEqual(found["count"], 1)
        self.assertAlmostEqual(found["percent"], 25.0)
        capped, history = append_transformation(
            original, [], "outlier_cap", ["value"], {"method": "iqr", "threshold": 1.5}
        )
        self.assertAlmostEqual(capped.loc[3, "value"], 65.5)
        self.assertTrue(np.isinf(capped.loc[4, "value"]))
        pd.testing.assert_frame_equal(capped, replay_transformations(original, history))

    def test_correlation_comparison_uses_shared_order_and_difference(self):
        original = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1, 2, 3, 4], "z": [4, 1, 3, 2]})
        changed = original.assign(y=[4, 3, 2, 1])
        for method in ("pearson", "spearman", "kendall"):
            comparison = correlation_comparison(original, changed, ["z", "x", "y"], method=method)
            self.assertEqual(comparison["original"].columns.tolist(), ["z", "x", "y"])
            self.assertAlmostEqual(comparison["difference"].loc["x", "y"], -2.0)
        constant = original.assign(constant=1)
        constant_comparison = correlation_comparison(constant, constant, ["x", "constant"], method="pearson")
        self.assertTrue(np.isnan(constant_comparison["original"].loc["x", "constant"]))

    def test_duplicate_labels_and_empty_or_all_null_inputs_fail_or_work_clearly(self):
        duplicate_labels = pd.DataFrame([[1, 2], [3, 4]], columns=["value", "value"])
        with self.assertRaisesRegex(ValueError, "unique"):
            append_transformation(duplicate_labels, [], "scale", ["value"], {"method": "standard"})
        result = detect_outliers(pd.Series([np.nan, np.inf, -np.inf]), method="zscore", threshold=3)
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["percent"], 0.0)


if __name__ == "__main__":
    unittest.main()
