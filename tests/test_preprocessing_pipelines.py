import json
import unittest

import numpy as np
import pandas as pd

from preprocessing_pipelines import (
    PipelineExecutionError,
    PipelineValidationError,
    create_pipeline,
    export_pipeline_json,
    fit_pipeline,
    import_pipeline_json,
    pipeline_from_history,
    transform_pipeline,
    validate_input_schema,
    validate_pipeline_definition,
)


class PreprocessingPipelineTests(unittest.TestCase):
    def test_json_pipeline_save_load_is_versioned_validated_and_reproducible(self):
        config = create_pipeline("safe", [
            {"type": "impute_mean", "target_columns": ["amount"], "parameters": {}},
            {"type": "standardize", "target_columns": ["amount"], "parameters": {}},
        ])
        train = pd.DataFrame({"amount": [0.0, 2.0, np.nan], "segment": ["a", "b", "a"]})
        fitted = fit_pipeline(config, train)
        serialized = export_pipeline_json(fitted)
        restored = import_pipeline_json(serialized)
        self.assertEqual(restored["version"], 1)
        self.assertEqual(restored["fit_state"], "fitted")
        transformed, report = transform_pipeline(restored, train)
        pd.testing.assert_frame_equal(transformed, transform_pipeline(fitted, train)[0])
        self.assertEqual(report["operations_completed"], 2)
        self.assertIn("fit_schema", restored)

    def test_fit_uses_training_only_and_transform_never_refits_parameters(self):
        config = create_pipeline("train-only", [
            {"type": "impute_mean", "target_columns": ["x"], "parameters": {}},
            {"type": "standardize", "target_columns": ["x"], "parameters": {}},
        ])
        training = pd.DataFrame({"x": [0.0, 2.0, np.nan]})
        fitted = fit_pipeline(config, training)
        test_frame = pd.DataFrame({"x": [100.0, np.nan]})
        transformed, report = transform_pipeline(fitted, test_frame)

        self.assertEqual(fitted["operations"][0]["fitted_parameters"]["fill_values"]["x"], 1.0)
        self.assertAlmostEqual(fitted["operations"][1]["fitted_parameters"]["scalers"]["x"]["center"], 1.0)
        self.assertAlmostEqual(float(transformed["x"].iloc[0]), 99 / (2 / 3) ** 0.5, places=8)
        self.assertAlmostEqual(float(transformed["x"].iloc[1]), 0.0)
        self.assertEqual(report["fitted_on_transform_data"], False)
        pd.testing.assert_frame_equal(test_frame, pd.DataFrame({"x": [100.0, np.nan]}))

    def test_unfitted_pipelines_cannot_transform_or_reuse_test_data_for_fit(self):
        config = create_pipeline("unfitted", [{"type": "impute_median", "target_columns": ["x"], "parameters": {}}])
        with self.assertRaisesRegex(PipelineValidationError, "unfitted"):
            transform_pipeline(config, pd.DataFrame({"x": [1.0]}))
        fitted = fit_pipeline(config, pd.DataFrame({"x": [1.0, 3.0]}))
        with self.assertRaisesRegex(PipelineValidationError, "already fitted"):
            fit_pipeline(fitted, pd.DataFrame({"x": [100.0]}))

    def test_schema_validation_reports_missing_unexpected_and_incompatible_types(self):
        config = create_pipeline("schema", [{"type": "standardize", "target_columns": ["x"], "parameters": {}}])
        fitted = fit_pipeline(config, pd.DataFrame({"x": [1.0, 2.0], "kind": ["a", "b"]}))

        with self.assertRaisesRegex(PipelineValidationError, "missing required columns"):
            validate_input_schema(fitted, pd.DataFrame({"x": [1.0]}))
        with self.assertRaisesRegex(PipelineValidationError, "dtype"):
            validate_input_schema(fitted, pd.DataFrame({"x": ["bad", "value"], "kind": ["a", "b"]}))
        report = validate_input_schema(fitted, pd.DataFrame({"x": [3.0], "kind": ["c"], "extra": [1]}))
        self.assertEqual(report["unexpected_columns"], ["extra"])
        self.assertTrue(report["warnings"])
        strict_config = create_pipeline("strict", [{"type": "standardize", "target_columns": ["x"], "parameters": {}}], unexpected_columns="reject_unexpected")
        strict = fit_pipeline(strict_config, pd.DataFrame({"x": [1.0, 2.0]}))
        with self.assertRaisesRegex(PipelineValidationError, "unexpected columns"):
            validate_input_schema(strict, pd.DataFrame({"x": [3.0], "extra": [1]}))

    def test_all_null_imputation_and_empty_fitted_statistics_fail_clearly(self):
        for values in ([None, None], []):
            config = create_pipeline("no-statistics", [{"type": "impute_mean", "target_columns": ["x"], "parameters": {}}])
            with self.subTest(values=values), self.assertRaisesRegex(PipelineValidationError, "no finite training values"):
                fit_pipeline(config, pd.DataFrame({"x": values}, dtype=float))

    def test_constant_scaling_and_all_supported_numeric_scalers_are_deterministic(self):
        train = pd.DataFrame({"constant": [7.0, 7.0, 7.0]})
        for operation in ("standardize", "normalize", "robust_scale", "maxabs_scale"):
            config = create_pipeline(operation, [{"type": operation, "target_columns": ["constant"], "parameters": {}}])
            fitted = fit_pipeline(config, train)
            transformed, _ = transform_pipeline(fitted, train)
            expected = [1.0, 1.0, 1.0] if operation == "maxabs_scale" else [0.0, 0.0, 0.0]
            self.assertEqual(transformed["constant"].tolist(), expected)

    def test_outlier_bounds_are_fitted_once_and_reused_on_new_data(self):
        config = create_pipeline("cap", [{"type": "outlier_cap", "target_columns": ["x"], "parameters": {"method": "iqr", "threshold": 1.5}}])
        fitted = fit_pipeline(config, pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}))
        transformed, _ = transform_pipeline(fitted, pd.DataFrame({"x": [100.0]}))
        bounds = fitted["operations"][0]["fitted_parameters"]["bounds"]["x"]
        self.assertAlmostEqual(float(transformed["x"].iloc[0]), bounds["upper"])
        self.assertLess(float(transformed["x"].iloc[0]), 100.0)

    def test_unknown_one_hot_categories_are_explicit_error_or_reported_ignore(self):
        train = pd.DataFrame({"color": ["red", "blue", "red"]})
        strict = fit_pipeline(create_pipeline("strict-cats", [{"type": "one_hot", "target_columns": ["color"], "parameters": {"unknown_policy": "error"}}]), train)
        with self.assertRaisesRegex(PipelineExecutionError, "unknown categories"):
            transform_pipeline(strict, pd.DataFrame({"color": ["green"]}))

        ignore = fit_pipeline(create_pipeline("ignore-cats", [{"type": "one_hot", "target_columns": ["color"], "parameters": {"unknown_policy": "ignore"}}]), train)
        transformed, report = transform_pipeline(ignore, pd.DataFrame({"color": ["green"]}))
        self.assertEqual(transformed.shape, (1, 2))
        self.assertTrue(report["warnings"])
        self.assertTrue((transformed.iloc[0] == 0).all())

    def test_one_hot_fit_respects_user_configured_cardinality_limit(self):
        training = pd.DataFrame({"category": [f"c{index}" for index in range(5)]})
        limited = create_pipeline("limited-one-hot", [{
            "type": "one_hot",
            "target_columns": ["category"],
            "parameters": {"max_categories": 3},
        }])
        with self.assertRaisesRegex(PipelineValidationError, "max_categories=3"):
            fit_pipeline(limited, training)
        allowed = create_pipeline("allowed-one-hot", [{
            "type": "one_hot",
            "target_columns": ["category"],
            "parameters": {"max_categories": 5},
        }])
        fitted = fit_pipeline(allowed, training)
        transformed, _ = transform_pipeline(fitted, training)
        self.assertEqual(transformed.shape[1], 5)

    def test_harmonization_in_pipeline_applies_approved_rules_and_reports_unknowns(self):
        mapping = {"column": "maker", "original_value": "acme", "canonical_value": "Acme", "mapping_method": "manual", "approval_status": "approved"}
        config = create_pipeline("harmonize", [{"type": "harmonize", "target_columns": ["maker"], "parameters": {"mappings": [mapping], "unknown_policy": "preserve"}}])
        fitted = fit_pipeline(config, pd.DataFrame({"maker": ["acme", "other"]}))
        transformed, report = transform_pipeline(fitted, pd.DataFrame({"maker": ["acme", "new"]}))
        self.assertEqual(transformed["maker"].tolist(), ["Acme", "new"])
        self.assertTrue(report["warnings"])

        with self.assertRaisesRegex(PipelineValidationError, "approved"):
            create_pipeline("pending", [{"type": "harmonize", "target_columns": ["maker"], "parameters": {"mappings": [{**mapping, "approval_status": "pending"}]}}])

    def test_pipeline_operations_are_ordered_and_input_is_not_mutated(self):
        config = create_pipeline("ordered", [
            {"type": "text_format", "target_columns": ["label"], "parameters": {"mode": "collapse_whitespace"}},
            {"type": "cast", "target_columns": ["value"], "parameters": {"dtype": "float"}},
        ])
        training = pd.DataFrame({"label": [" A  B ", "C"], "value": ["1", "2"]})
        original = training.copy(deep=True)
        fitted = fit_pipeline(config, training)
        transformed, report = transform_pipeline(fitted, training)
        self.assertEqual(transformed["label"].tolist(), ["A B", "C"])
        self.assertTrue(pd.api.types.is_float_dtype(transformed["value"]))
        self.assertEqual([item["order"] for item in report["operations"]], [1, 2])
        pd.testing.assert_frame_equal(training, original)

    def test_invalid_configs_unsupported_conversions_and_untrusted_code_are_rejected(self):
        with self.assertRaisesRegex(PipelineValidationError, "unsupported operation"):
            create_pipeline("bad", [{"type": "python", "target_columns": ["x"], "parameters": {}}])
        with self.assertRaisesRegex(PipelineValidationError, "format/version"):
            validate_pipeline_definition({"format": "other", "version": 99})
        with self.assertRaisesRegex(PipelineValidationError, "unknown fields"):
            validate_pipeline_definition({"format": "streamlit-data-preprocessing-pipeline", "version": 1, "name": "x", "fit_state": "unfitted", "schema_policy": "preserve_unexpected", "fit_schema": [], "operations": [], "python_code": "print(1)"})
        config = create_pipeline("cast", [{"type": "cast", "target_columns": ["x"], "parameters": {"dtype": "integer"}}])
        fitted = fit_pipeline(config, pd.DataFrame({"x": ["1", "2"]}))
        with self.assertRaisesRegex(PipelineExecutionError, "integer conversion"):
            transform_pipeline(fitted, pd.DataFrame({"x": ["not-an-integer", "2"]}))

    def test_imported_fitted_parameters_are_validated_without_leaking_raw_errors(self):
        fitted = fit_pipeline(create_pipeline("standardize", [{"type": "standardize", "target_columns": ["x"], "parameters": {}}]), pd.DataFrame({"x": [1.0, 2.0]}))
        corrupted = json.loads(export_pipeline_json(fitted))
        corrupted["operations"][0]["fitted_parameters"]["scalers"]["x"]["center"] = "not-numeric"
        with self.assertRaisesRegex(PipelineValidationError, "scaler parameters"):
            validate_pipeline_definition(corrupted)

        normalized = fit_pipeline(create_pipeline("normalize", [{"type": "normalize", "target_columns": ["x"], "parameters": {}}]), pd.DataFrame({"x": [1.0, 2.0]}))
        normalized["operations"][0]["fitted_parameters"]["scalers"]["x"].pop("lower")
        with self.assertRaisesRegex(PipelineValidationError, "lower/upper"):
            validate_pipeline_definition(normalized)

    def test_history_conversion_refits_parameters_and_rejects_row_positions(self):
        history = [
            {"order": 1, "type": "fill_mean", "target_columns": ["x"], "parameters": {}},
            {"order": 2, "type": "scale", "target_columns": ["x"], "parameters": {"method": "standard", "range": [0, 1], "scale_parameters": {"x": {"center": 100, "scale": 50}}}},
        ]
        config = pipeline_from_history(history, name="from-history")
        self.assertEqual(config["fit_state"], "unfitted")
        fitted = fit_pipeline(config, pd.DataFrame({"x": [0.0, 2.0, np.nan]}))
        self.assertNotEqual(fitted["operations"][1]["fitted_parameters"]["scalers"]["x"]["center"], 100)
        with self.assertRaisesRegex(PipelineValidationError, "row-position"):
            pipeline_from_history([{"order": 1, "type": "outlier_remove_positions", "target_columns": ["x"], "parameters": {"positions": [0]}}], name="unsafe")


if __name__ == "__main__":
    unittest.main()
