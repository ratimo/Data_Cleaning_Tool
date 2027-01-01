from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from harmonization import (
    FORMAT_MODES,
    apply_approved_mappings,
    validate_mapping_dictionary,
)

PIPELINE_FORMAT = "streamlit-data-preprocessing-pipeline"
PIPELINE_VERSION = 1
SCHEMA_POLICIES = {"preserve_unexpected", "reject_unexpected"}
MAX_PIPELINE_OPERATIONS = 100
MAX_ONE_HOT_OUTPUT_COLUMNS = 10_000
OPERATION_TYPES = {
    "impute_mean", "impute_median", "impute_mode", "fill_constant",
    "forward_fill", "backward_fill", "drop_rows_missing", "drop_columns_missing",
    "drop_duplicates", "text_format", "harmonize", "standardize", "normalize",
    "robust_scale", "maxabs_scale", "outlier_cap", "cast", "one_hot",
}


class PipelineValidationError(ValueError):
    """Raised when a pipeline or input schema cannot be safely validated."""


class PipelineExecutionError(ValueError):
    """Raised when a validated pipeline step fails on its input data."""


def _dtype_family(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"
    return "other"


def _ensure_json_value(value: Any, label: str) -> None:
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise PipelineValidationError(f"{label} must contain only JSON-safe finite values: {error}") from error


def _known_parameter_names(operation: str) -> set[str]:
    return {
        "fill_constant": {"value"},
        "text_format": {"mode"},
        "harmonize": {"mappings", "unknown_policy"},
        "normalize": {"range"},
        "outlier_cap": {"method", "threshold"},
        "cast": {"dtype"},
        "one_hot": {"unknown_policy", "drop_original", "max_categories"},
        "drop_duplicates": {"keep"},
    }.get(operation, set())


def _normalize_operation(operation: Any, index: int) -> dict[str, Any]:
    if not isinstance(operation, dict):
        raise PipelineValidationError(f"operation {index} must be an object")
    allowed_keys = {"type", "target_columns", "parameters", "fitted_parameters"}
    unknown = set(operation) - allowed_keys
    if unknown:
        raise PipelineValidationError(f"operation {index} has unknown fields: {sorted(unknown)}")
    operation_type = operation.get("type")
    if operation_type not in OPERATION_TYPES:
        raise PipelineValidationError(f"unsupported operation at index {index}: {operation_type!r}")
    targets = operation.get("target_columns", [])
    if not isinstance(targets, list) or any(not isinstance(column, str) or not column for column in targets):
        raise PipelineValidationError(f"operation {index} target_columns must be a list of non-empty strings")
    if len(targets) != len(set(targets)):
        raise PipelineValidationError(f"operation {index} contains duplicate target columns")
    if operation_type != "drop_duplicates" and not targets:
        raise PipelineValidationError(f"operation {index} requires at least one target column")
    parameters = operation.get("parameters", {})
    fitted_parameters = operation.get("fitted_parameters", {})
    if not isinstance(parameters, dict) or not isinstance(fitted_parameters, dict):
        raise PipelineValidationError(f"operation {index} parameters and fitted_parameters must be objects")
    unknown_parameters = set(parameters) - _known_parameter_names(operation_type)
    if unknown_parameters:
        raise PipelineValidationError(f"operation {index} has unknown parameters: {sorted(unknown_parameters)}")
    _ensure_json_value(parameters, f"operation {index} parameters")
    _ensure_json_value(fitted_parameters, f"operation {index} fitted_parameters")

    if operation_type == "fill_constant" and ("value" not in parameters or parameters["value"] is None):
        raise PipelineValidationError(f"operation {index} fill_constant requires a value")
    if operation_type == "text_format" and parameters.get("mode") not in FORMAT_MODES:
        raise PipelineValidationError(f"operation {index} text_format mode is invalid")
    if operation_type == "harmonize":
        if parameters.get("unknown_policy", "preserve") not in {"preserve", "error"}:
            raise PipelineValidationError(f"operation {index} harmonize unknown_policy must be preserve or error")
        try:
            mapping_payload = validate_mapping_dictionary({"format_version": 1, "mappings": parameters.get("mappings")})
        except ValueError as error:
            raise PipelineValidationError(f"operation {index} harmonize mappings are invalid: {error}") from error
        if not mapping_payload["mappings"] or any(item["approval_status"] != "approved" for item in mapping_payload["mappings"]):
            raise PipelineValidationError(f"operation {index} harmonize requires explicitly approved mappings")
        invalid_columns = sorted({item["column"] for item in mapping_payload["mappings"]} - set(targets))
        if invalid_columns:
            raise PipelineValidationError(f"operation {index} mappings refer to unselected columns: {invalid_columns}")
        parameters = {**parameters, "mappings": mapping_payload["mappings"], "unknown_policy": parameters.get("unknown_policy", "preserve")}
    if operation_type == "normalize":
        value_range = parameters.get("range", [0.0, 1.0])
        if not isinstance(value_range, list) or len(value_range) != 2:
            raise PipelineValidationError(f"operation {index} normalize range must contain two numbers")
        try:
            lower, upper = float(value_range[0]), float(value_range[1])
        except (TypeError, ValueError) as error:
            raise PipelineValidationError(f"operation {index} normalize range must contain two numbers") from error
        if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
            raise PipelineValidationError(f"operation {index} normalize range must be finite and increasing")
        parameters = {"range": [lower, upper]}
    if operation_type == "outlier_cap":
        method = parameters.get("method", "iqr")
        threshold = parameters.get("threshold", 1.5)
        if method not in {"iqr", "zscore"}:
            raise PipelineValidationError(f"operation {index} outlier_cap method must be iqr or zscore")
        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as error:
            raise PipelineValidationError(f"operation {index} outlier_cap threshold must be positive") from error
        if not np.isfinite(threshold) or threshold <= 0:
            raise PipelineValidationError(f"operation {index} outlier_cap threshold must be positive")
        parameters = {"method": method, "threshold": threshold}
    if operation_type == "cast" and parameters.get("dtype") not in {"string", "integer", "float", "boolean", "datetime"}:
        raise PipelineValidationError(f"operation {index} cast dtype is unsupported")
    if operation_type == "one_hot":
        unknown_policy = parameters.get("unknown_policy", "error")
        drop_original = parameters.get("drop_original", True)
        max_categories = parameters.get("max_categories", 200)
        if (
            unknown_policy not in {"error", "ignore"}
            or not isinstance(drop_original, bool)
            or isinstance(max_categories, bool)
            or not isinstance(max_categories, int)
            or not 1 <= max_categories <= MAX_ONE_HOT_OUTPUT_COLUMNS
        ):
            raise PipelineValidationError(f"operation {index} one_hot parameters are invalid")
        parameters = {"unknown_policy": unknown_policy, "drop_original": drop_original, "max_categories": max_categories}
    if operation_type == "drop_duplicates":
        keep = parameters.get("keep", "first")
        if keep not in {"first", "last", False}:
            raise PipelineValidationError(f"operation {index} drop_duplicates keep must be first, last, or false")
        parameters = {"keep": keep}
    return {
        "type": operation_type,
        "target_columns": list(targets),
        "parameters": parameters,
        "fitted_parameters": deepcopy(fitted_parameters),
    }


def create_pipeline(
    name: str,
    operations: list[dict[str, Any]],
    *,
    unexpected_columns: str = "preserve_unexpected",
) -> dict[str, Any]:
    if not isinstance(name, str) or not name.strip():
        raise PipelineValidationError("pipeline name must be a non-empty string")
    if unexpected_columns not in SCHEMA_POLICIES:
        raise PipelineValidationError(f"unexpected_columns must be one of {sorted(SCHEMA_POLICIES)}")
    if not isinstance(operations, list):
        raise PipelineValidationError("operations must be a list")
    if len(operations) > MAX_PIPELINE_OPERATIONS:
        raise PipelineValidationError(f"pipelines can contain at most {MAX_PIPELINE_OPERATIONS} operations")
    normalized = []
    for index, operation in enumerate(operations, start=1):
        normalized.append(_normalize_operation(operation, index))
    return {
        "format": PIPELINE_FORMAT,
        "version": PIPELINE_VERSION,
        "name": name.strip(),
        "fit_state": "unfitted",
        "schema_policy": unexpected_columns,
        "fit_schema": [],
        "operations": normalized,
    }


def _validate_fit_parameters(operation: dict[str, Any], index: int) -> None:
    fitted = operation["fitted_parameters"]
    operation_type = operation["type"]
    expected = {
        "impute_mean": "fill_values",
        "impute_median": "fill_values",
        "impute_mode": "fill_values",
        "standardize": "scalers",
        "normalize": "scalers",
        "robust_scale": "scalers",
        "maxabs_scale": "scalers",
        "outlier_cap": "bounds",
        "one_hot": "categories",
        "drop_columns_missing": "columns_to_drop",
    }.get(operation_type)
    if expected is not None and expected not in fitted:
        raise PipelineValidationError(f"fitted operation {index} lacks learned {expected}")
    if operation_type in {"impute_mean", "impute_median", "impute_mode"}:
        values = fitted.get("fill_values", {})
        if not isinstance(values, dict) or any(column not in values or values[column] is None for column in operation["target_columns"]):
            raise PipelineValidationError(f"fitted operation {index} has incomplete fill values")
    if operation_type in {"standardize", "normalize", "robust_scale", "maxabs_scale"}:
        scalers = fitted.get("scalers", {})
        if not isinstance(scalers, dict):
            raise PipelineValidationError(f"fitted operation {index} scalers must be an object")
        for column in operation["target_columns"]:
            item = scalers.get(column)
            if not isinstance(item, dict) or not {"center", "scale"}.issubset(item):
                raise PipelineValidationError(f"fitted operation {index} is missing scaler parameters for {column!r}")
            if operation_type == "normalize" and not {"lower", "upper"}.issubset(item):
                raise PipelineValidationError(f"fitted operation {index} is missing normalize lower/upper bounds for {column!r}")
            try:
                center, scale = float(item["center"]), float(item["scale"])
                lower = float(item["lower"]) if operation_type == "normalize" else 0.0
                upper = float(item["upper"]) if operation_type == "normalize" else 1.0
            except (TypeError, ValueError) as error:
                raise PipelineValidationError(f"fitted operation {index} has invalid scaler parameters for {column!r}") from error
            if not np.isfinite(center) or not np.isfinite(scale) or scale < 0 or not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
                raise PipelineValidationError(f"fitted operation {index} has invalid scaler parameters for {column!r}")
    if operation_type == "outlier_cap":
        bounds = fitted.get("bounds", {})
        if not isinstance(bounds, dict):
            raise PipelineValidationError(f"fitted operation {index} bounds must be an object")
        for column in operation["target_columns"]:
            item = bounds.get(column)
            if not isinstance(item, dict) or not {"lower", "upper"}.issubset(item):
                raise PipelineValidationError(f"fitted operation {index} is missing bounds for {column!r}")
            try:
                lower, upper = float(item["lower"]), float(item["upper"])
            except (TypeError, ValueError) as error:
                raise PipelineValidationError(f"fitted operation {index} has invalid bounds for {column!r}") from error
            if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
                raise PipelineValidationError(f"fitted operation {index} has invalid bounds for {column!r}")
    if operation_type == "one_hot":
        categories = fitted.get("categories", {})
        output_columns = fitted.get("output_columns", {})
        if not isinstance(categories, dict) or not isinstance(output_columns, dict):
            raise PipelineValidationError(f"fitted operation {index} one_hot categories must be objects")
        for column in operation["target_columns"]:
            if (
                column not in categories or column not in output_columns
                or not isinstance(categories[column], list)
                or not isinstance(output_columns[column], list)
                or len(categories[column]) != len(output_columns[column])
                or any(not isinstance(item, dict) or set(item) != {"kind", "value"} for item in categories[column])
                or any(not isinstance(name, str) for name in output_columns[column])
            ):
                raise PipelineValidationError(f"fitted operation {index} one_hot schema is incomplete for {column!r}")
    if operation_type == "drop_columns_missing":
        columns_to_drop = fitted.get("columns_to_drop")
        if not isinstance(columns_to_drop, list) or any(not isinstance(column, str) for column in columns_to_drop):
            raise PipelineValidationError(f"fitted operation {index} columns_to_drop must be a list of column names")
        if not set(columns_to_drop).issubset(operation["target_columns"]):
            raise PipelineValidationError(f"fitted operation {index} columns_to_drop are outside its configured targets")
    _ensure_json_value(fitted, f"operation {index} fitted_parameters")


def validate_pipeline_definition(pipeline: Any) -> dict[str, Any]:
    if not isinstance(pipeline, dict):
        raise PipelineValidationError("pipeline must be a JSON object")
    required = {"format", "version", "name", "fit_state", "schema_policy", "fit_schema", "operations"}
    unknown = set(pipeline) - required
    if unknown:
        raise PipelineValidationError(f"pipeline has unknown fields: {sorted(unknown)}")
    if pipeline.get("format") != PIPELINE_FORMAT or pipeline.get("version") != PIPELINE_VERSION:
        raise PipelineValidationError(f"format/version must be {PIPELINE_FORMAT!r} version {PIPELINE_VERSION}")
    name = pipeline.get("name")
    fit_state = pipeline.get("fit_state")
    schema_policy = pipeline.get("schema_policy")
    raw_schema = pipeline.get("fit_schema")
    raw_operations = pipeline.get("operations")
    if not isinstance(name, str) or not name.strip():
        raise PipelineValidationError("pipeline name must be a non-empty string")
    if fit_state not in {"unfitted", "fitted"}:
        raise PipelineValidationError("fit_state must be fitted or unfitted")
    if schema_policy not in SCHEMA_POLICIES:
        raise PipelineValidationError(f"schema_policy must be one of {sorted(SCHEMA_POLICIES)}")
    if not isinstance(raw_schema, list) or not isinstance(raw_operations, list):
        raise PipelineValidationError("fit_schema and operations must be lists")
    if len(raw_operations) > MAX_PIPELINE_OPERATIONS:
        raise PipelineValidationError(f"pipelines can contain at most {MAX_PIPELINE_OPERATIONS} operations")
    operations = [_normalize_operation(operation, index) for index, operation in enumerate(raw_operations, start=1)]
    schema = []
    seen_columns = set()
    for index, item in enumerate(raw_schema, start=1):
        if not isinstance(item, dict) or set(item) != {"name", "dtype", "family"}:
            raise PipelineValidationError(f"fit_schema item {index} must contain name, dtype, and family")
        if not isinstance(item["name"], str) or item["name"] in seen_columns:
            raise PipelineValidationError("fit_schema requires unique string column names")
        if not all(isinstance(item[key], str) for key in ("dtype", "family")):
            raise PipelineValidationError(f"fit_schema item {index} dtype and family must be strings")
        seen_columns.add(item["name"])
        schema.append({"name": item["name"], "dtype": item["dtype"], "family": item["family"]})
    if fit_state == "unfitted":
        if schema:
            raise PipelineValidationError("unfitted pipelines cannot contain a fit_schema")
        if any(operation["fitted_parameters"] for operation in operations):
            raise PipelineValidationError("unfitted pipelines cannot contain fitted parameters")
    else:
        if not schema and operations:
            raise PipelineValidationError("fitted pipeline requires a fit_schema")
        for index, operation in enumerate(operations, start=1):
            _validate_fit_parameters(operation, index)
            missing_targets = set(operation["target_columns"]) - seen_columns
            if missing_targets:
                raise PipelineValidationError(f"fitted operation {index} targets columns missing from fit_schema: {sorted(missing_targets)}")
    normalized = {
        "format": PIPELINE_FORMAT,
        "version": PIPELINE_VERSION,
        "name": name.strip(),
        "fit_state": fit_state,
        "schema_policy": schema_policy,
        "fit_schema": schema,
        "operations": operations,
    }
    _ensure_json_value(normalized, "pipeline")
    return normalized


def export_pipeline_json(pipeline: dict[str, Any]) -> str:
    validated = validate_pipeline_definition(pipeline)
    return json.dumps(validated, ensure_ascii=False, indent=2, allow_nan=False)


def import_pipeline_json(contents: str | bytes) -> dict[str, Any]:
    try:
        payload = json.loads(contents)
    except (TypeError, json.JSONDecodeError) as error:
        raise PipelineValidationError(f"invalid pipeline JSON: {error}") from error
    return validate_pipeline_definition(payload)


def _schema(frame: pd.DataFrame) -> list[dict[str, str]]:
    if not frame.columns.is_unique:
        raise PipelineValidationError("pipeline input requires unique column names")
    if any(not isinstance(column, str) or not column for column in frame.columns):
        raise PipelineValidationError("pipeline input requires non-empty string column names")
    return [
        {"name": column, "dtype": str(frame[column].dtype), "family": _dtype_family(frame[column])}
        for column in frame.columns
    ]


def _numeric(series: pd.Series, column: str) -> pd.Series:
    try:
        numeric = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as error:
        raise PipelineExecutionError(f"column {column!r} is not numeric: {error}") from error
    return numeric.astype(float)


def _finite(series: pd.Series, column: str) -> pd.Series:
    numeric = _numeric(series, column)
    return numeric[np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))]


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not np.isfinite(value):
            raise PipelineValidationError("pipeline cannot store non-finite learned values")
        return value
    raise PipelineValidationError(f"unsupported fitted value type: {type(value).__name__}")


def _category_record(value: Any) -> dict[str, Any]:
    value = _json_scalar(value)
    if value is None:
        raise PipelineValidationError("one_hot categories cannot contain null values")
    return {"kind": type(value).__name__, "value": value}


def _category_key(value: Any) -> str:
    return json.dumps(_category_record(value), ensure_ascii=False, sort_keys=True, allow_nan=False)


def _learn_step(frame: pd.DataFrame, operation: dict[str, Any]) -> dict[str, Any]:
    operation_type = operation["type"]
    targets = operation["target_columns"]
    parameters = operation["parameters"]
    if operation_type in {"impute_mean", "impute_median"}:
        fill_values = {}
        for column in targets:
            finite = _finite(frame[column], column)
            if finite.empty:
                raise PipelineValidationError(f"no finite training values available to fit {operation_type} for {column!r}")
            value = float(finite.mean() if operation_type == "impute_mean" else finite.median())
            fill_values[column] = value
        return {"fill_values": fill_values}
    if operation_type == "impute_mode":
        fill_values = {}
        for column in targets:
            modes = frame[column].mode(dropna=True)
            if modes.empty:
                raise PipelineValidationError(f"no finite training values available to fit impute_mode for {column!r}")
            fill_values[column] = _json_scalar(modes.iloc[0])
        return {"fill_values": fill_values}
    if operation_type in {"standardize", "normalize", "robust_scale", "maxabs_scale"}:
        scalers = {}
        for column in targets:
            values = _finite(frame[column], column)
            if values.empty:
                raise PipelineValidationError(f"no finite training values available to fit {operation_type} for {column!r}")
            if operation_type == "standardize":
                center, scale = float(values.mean()), float(values.std(ddof=0))
            elif operation_type == "normalize":
                center, scale = float(values.min()), float(values.max() - values.min())
            elif operation_type == "robust_scale":
                center = float(values.median())
                scale = float(values.quantile(0.75) - values.quantile(0.25))
            else:
                center, scale = 0.0, float(values.abs().max())
            scalers[column] = {"center": center, "scale": scale}
        if operation_type == "normalize":
            lower, upper = parameters.get("range", [0.0, 1.0])
            for values in scalers.values():
                values["lower"], values["upper"] = float(lower), float(upper)
        return {"scalers": scalers}
    if operation_type == "outlier_cap":
        bounds = {}
        method = parameters.get("method", "iqr")
        threshold = float(parameters.get("threshold", 1.5))
        for column in targets:
            values = _finite(frame[column], column)
            if values.empty:
                raise PipelineValidationError(f"no finite training values available to fit outlier_cap for {column!r}")
            if method == "iqr":
                lower_quartile, upper_quartile = float(values.quantile(0.25)), float(values.quantile(0.75))
                spread = upper_quartile - lower_quartile
                lower, upper = lower_quartile - threshold * spread, upper_quartile + threshold * spread
            else:
                center, spread = float(values.mean()), float(values.std(ddof=0))
                lower, upper = center - threshold * spread, center + threshold * spread
            bounds[column] = {"lower": float(lower), "upper": float(upper)}
        return {"bounds": bounds}
    if operation_type == "one_hot":
        categories: dict[str, list[dict[str, Any]]] = {}
        output_columns: dict[str, list[str]] = {}
        for column in targets:
            try:
                raw_values = frame[column].dropna().unique().tolist()
                encoded = {_category_key(value): _category_record(value) for value in raw_values}
            except (TypeError, ValueError) as error:
                raise PipelineValidationError(f"one_hot cannot fit categories for {column!r}: {error}") from error
            ordered = [encoded[key] for key in sorted(encoded)]
            max_categories = parameters.get("max_categories", 200)
            if len(ordered) > max_categories:
                raise PipelineValidationError(
                    f"one_hot found {len(ordered)} categories in {column!r}, exceeding max_categories={max_categories}; "
                    "review cardinality and use a specialized encoder if appropriate"
                )
            categories[column] = ordered
            output_columns[column] = [f"{column}__onehot_{index}" for index in range(len(ordered))]
        total_outputs = sum(len(columns) for columns in output_columns.values())
        if total_outputs > MAX_ONE_HOT_OUTPUT_COLUMNS:
            raise PipelineValidationError(
                f"one_hot would create {total_outputs} columns; safe limit is {MAX_ONE_HOT_OUTPUT_COLUMNS}"
            )
        return {"categories": categories, "output_columns": output_columns}
    if operation_type == "drop_columns_missing":
        columns_to_drop = [column for column in targets if frame[column].isna().any()]
        return {"columns_to_drop": columns_to_drop}
    return {}


def _cast_series(series: pd.Series, dtype: str, column: str) -> pd.Series:
    try:
        if dtype == "string":
            return series.astype("string")
        if dtype == "float":
            return pd.to_numeric(series, errors="raise").astype("Float64")
        if dtype == "integer":
            numeric = pd.to_numeric(series, errors="raise")
            values = numeric.dropna().to_numpy(dtype=float)
            if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
                raise ValueError("values must be finite whole numbers")
            return numeric.astype("Int64")
        if dtype == "boolean":
            true_values = {True, 1, "true", "t", "yes", "y", "1"}
            false_values = {False, 0, "false", "f", "no", "n", "0"}
            result = []
            for value in series:
                if pd.isna(value):
                    result.append(pd.NA)
                    continue
                normalized = value.casefold().strip() if isinstance(value, str) else value
                if normalized in true_values:
                    result.append(True)
                elif normalized in false_values:
                    result.append(False)
                else:
                    raise ValueError(f"unrecognized boolean value {value!r}")
            return pd.Series(result, index=series.index, dtype="boolean")
        return pd.to_datetime(series, errors="raise")
    except (TypeError, ValueError, OverflowError) as error:
        if dtype == "integer":
            detail = "integer conversion"
        else:
            detail = f"{dtype} conversion"
        raise PipelineExecutionError(f"{detail} failed for {column!r}: {error}") from error


def _execute_step(frame: pd.DataFrame, operation: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    result = frame.copy(deep=True)
    operation_type = operation["type"]
    targets = operation["target_columns"]
    parameters = operation["parameters"]
    fitted = operation["fitted_parameters"]
    warnings: list[str] = []
    unknown = [column for column in targets if column not in result.columns]
    if unknown:
        raise PipelineExecutionError(f"required target columns are missing: {unknown}")

    if operation_type in {"impute_mean", "impute_median", "impute_mode", "fill_constant"}:
        values = parameters.get("value") if operation_type == "fill_constant" else fitted.get("fill_values", {})
        for column in targets:
            fill_value = values if operation_type == "fill_constant" else values[column]
            series = result[column]
            if isinstance(series.dtype, pd.CategoricalDtype):
                series = series.astype(object)
            if operation_type in {"impute_mean", "impute_median"}:
                try:
                    numeric = pd.to_numeric(series, errors="raise")
                except (TypeError, ValueError) as error:
                    raise PipelineExecutionError(f"numeric imputation requires numeric column {column!r}: {error}") from error
                result[column] = numeric.fillna(float(fill_value))
            else:
                result[column] = series.fillna(fill_value)
    elif operation_type in {"forward_fill", "backward_fill"}:
        method = "ffill" if operation_type == "forward_fill" else "bfill"
        for column in targets:
            result[column] = getattr(result[column], method)()
    elif operation_type == "drop_rows_missing":
        result = result.dropna(subset=targets)
    elif operation_type == "drop_columns_missing":
        result = result.drop(columns=fitted["columns_to_drop"])
    elif operation_type == "drop_duplicates":
        result = result.drop_duplicates(keep=parameters["keep"])
    elif operation_type == "text_format":
        from harmonization import apply_text_formatting
        for column in targets:
            result[column] = apply_text_formatting(result[column], parameters["mode"])
    elif operation_type == "harmonize":
        mappings = parameters["mappings"]
        for column in targets:
            column_mappings = [item for item in mappings if item["column"] == column]
            if not column_mappings:
                continue
            known = {item["original_value"] for item in column_mappings} | {item["canonical_value"] for item in column_mappings}
            unknown_values = [value for value in result[column].dropna().unique() if isinstance(value, str) and value not in known]
            if unknown_values:
                if parameters["unknown_policy"] == "error":
                    raise PipelineExecutionError(f"unknown categories for {column!r}: {unknown_values[:5]}")
                warnings.append(f"{column}: {len(unknown_values)} unknown category value(s) were preserved unchanged")
            result[column] = apply_approved_mappings(result[column], column_mappings)
    elif operation_type in {"standardize", "normalize", "robust_scale", "maxabs_scale"}:
        for column in targets:
            numeric = _numeric(result[column], column)
            scaler = fitted["scalers"][column]
            center, scale = float(scaler["center"]), float(scaler["scale"])
            finite = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
            if scale == 0:
                constant_value = float(scaler.get("lower", 0.0)) if operation_type == "normalize" else 0.0
                values = numeric.to_numpy(dtype=float, na_value=np.nan)
                transformed = pd.Series(np.where(finite, constant_value, values), index=result.index)
            elif operation_type == "normalize":
                lower, upper = float(scaler["lower"]), float(scaler["upper"])
                transformed = (numeric - center) / scale * (upper - lower) + lower
                finite_values = transformed[finite]
                if ((finite_values < lower) | (finite_values > upper)).any():
                    warnings.append(f"{column}: transformed values exceed the fitted MinMax range; values were not clipped")
            else:
                transformed = (numeric - center) / scale
            result[column] = transformed
    elif operation_type == "outlier_cap":
        for column in targets:
            numeric = _numeric(result[column], column)
            values = numeric.to_numpy(dtype=float, na_value=np.nan)
            finite = np.isfinite(values)
            bounds = fitted["bounds"][column]
            result.loc[finite, column] = numeric.loc[finite].clip(bounds["lower"], bounds["upper"])
    elif operation_type == "cast":
        for column in targets:
            result[column] = _cast_series(result[column], parameters["dtype"], column)
    elif operation_type == "one_hot":
        categories_by_column = fitted["categories"]
        output_by_column = fitted["output_columns"]
        columns_to_drop = []
        for column in targets:
            categories = categories_by_column[column]
            category_keys = {_category_key(item["value"]) for item in categories}
            raw_values = result[column]
            input_keys = raw_values.map(lambda value: None if pd.isna(value) else _category_key(value))
            unknown_keys = set(input_keys.dropna()) - category_keys
            if unknown_keys:
                unknown_values = raw_values[input_keys.isin(unknown_keys)].dropna().unique().tolist()
                if parameters["unknown_policy"] == "error":
                    raise PipelineExecutionError(f"unknown categories for {column!r}: {unknown_values[:5]}")
                warnings.append(f"{column}: {len(unknown_values)} unknown category value(s) produced all-zero encoded columns")
            generated_columns = output_by_column[column]
            collisions = [name for name in generated_columns if name in result.columns and name not in targets]
            if collisions:
                raise PipelineExecutionError(f"one_hot output columns already exist: {collisions}")
            for category, output_column in zip(categories, generated_columns):
                category_key = _category_key(category["value"])
                result[output_column] = input_keys.eq(category_key).astype("int8")
            if parameters["drop_original"]:
                columns_to_drop.append(column)
        if columns_to_drop:
            result = result.drop(columns=columns_to_drop)
    return result, warnings


def fit_pipeline(pipeline: dict[str, Any], training_frame: pd.DataFrame) -> dict[str, Any]:
    validated = validate_pipeline_definition(pipeline)
    if validated["fit_state"] != "unfitted":
        raise PipelineValidationError("pipeline is already fitted; create or import an unfitted configuration to fit again")
    if not isinstance(training_frame, pd.DataFrame):
        raise PipelineValidationError("training data must be a pandas DataFrame")
    raw_schema = _schema(training_frame)
    columns = {item["name"] for item in raw_schema}
    for index, operation in enumerate(validated["operations"], start=1):
        missing = set(operation["target_columns"]) - columns
        if missing:
            raise PipelineValidationError(f"fit operation {index} targets missing training columns: {sorted(missing)}")
    working = training_frame.copy(deep=True)
    fitted_operations = []
    for index, operation in enumerate(validated["operations"], start=1):
        try:
            learned = _learn_step(working, operation)
            fitted_operation = {**operation, "fitted_parameters": learned}
            working, _ = _execute_step(working, fitted_operation)
        except (KeyError, TypeError, ValueError) as error:
            if isinstance(error, PipelineValidationError):
                detail = str(error)
            else:
                detail = str(error)
            raise PipelineValidationError(f"fit operation {index} {operation['type']!r} failed: {detail}") from error
        fitted_operations.append(fitted_operation)
    fitted = {
        **validated,
        "fit_state": "fitted",
        "fit_schema": raw_schema,
        "operations": fitted_operations,
    }
    return validate_pipeline_definition(fitted)


def validate_input_schema(pipeline: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    validated = validate_pipeline_definition(pipeline)
    if validated["fit_state"] != "fitted":
        raise PipelineValidationError("pipeline is unfitted; fit it on training data before transform")
    if not isinstance(frame, pd.DataFrame):
        raise PipelineValidationError("transform input must be a pandas DataFrame")
    input_schema = _schema(frame)
    fit_by_name = {item["name"]: item for item in validated["fit_schema"]}
    input_by_name = {item["name"]: item for item in input_schema}
    missing = [name for name in fit_by_name if name not in input_by_name]
    unexpected = [name for name in input_by_name if name not in fit_by_name]
    dtype_mismatches = [
        {
            "column": name,
            "fitted_dtype": fit_by_name[name]["dtype"],
            "input_dtype": input_by_name[name]["dtype"],
            "fitted_family": fit_by_name[name]["family"],
            "input_family": input_by_name[name]["family"],
        }
        for name in fit_by_name.keys() & input_by_name.keys()
        if fit_by_name[name]["family"] != input_by_name[name]["family"]
    ]
    if missing:
        raise PipelineValidationError(f"input is missing required columns: {missing}")
    if dtype_mismatches:
        raise PipelineValidationError(f"input column dtype families differ from fitted schema: {dtype_mismatches}")
    if unexpected and validated["schema_policy"] == "reject_unexpected":
        raise PipelineValidationError(f"input has unexpected columns: {unexpected}")
    warnings = [f"unexpected columns preserved unchanged: {unexpected}"] if unexpected else []
    return {
        "missing_columns": missing,
        "unexpected_columns": unexpected,
        "dtype_mismatches": dtype_mismatches,
        "compatible": not missing and not dtype_mismatches,
        "warnings": warnings,
    }


def _changed_values(before: pd.DataFrame, after: pd.DataFrame) -> int:
    if len(before) != len(after):
        return 0
    common = [column for column in before.columns if column in after.columns]
    total = 0
    for column in common:
        left, right = before[column].reset_index(drop=True), after[column].reset_index(drop=True)
        try:
            equal = left.eq(right) | (left.isna() & right.isna())
            total += int((~equal.fillna(False)).sum())
        except (TypeError, ValueError):
            total += int(sum(repr(a) != repr(b) for a, b in zip(left, right)))
    return total


def transform_pipeline(pipeline: dict[str, Any], frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    validated = validate_pipeline_definition(pipeline)
    schema_report = validate_input_schema(validated, frame)
    working = frame.copy(deep=True)
    operation_reports = []
    warnings = list(schema_report["warnings"])
    for index, operation in enumerate(validated["operations"], start=1):
        before = working
        try:
            working, step_warnings = _execute_step(working, operation)
        except (KeyError, TypeError, ValueError) as error:
            if isinstance(error, PipelineExecutionError):
                detail = str(error)
            else:
                detail = str(error)
            raise PipelineExecutionError(f"transform operation {index} {operation['type']!r} failed: {detail}") from error
        row_delta = len(before) - len(working)
        column_delta = len(working.columns) - len(before.columns)
        item = {
            "order": index,
            "type": operation["type"],
            "status": "succeeded",
            "rows_before": int(len(before)),
            "rows_after": int(len(working)),
            "affected_rows": int(abs(row_delta)),
            "affected_columns": int(abs(column_delta)),
            "affected_values": _changed_values(before, working),
            "warnings": step_warnings,
        }
        operation_reports.append(item)
        warnings.extend(step_warnings)
    return working, {
        "pipeline_name": validated["name"],
        "pipeline_version": validated["version"],
        "fit_state": validated["fit_state"],
        "fitted_on_transform_data": False,
        "input_rows": int(len(frame)),
        "output_rows": int(len(working)),
        "input_columns": int(frame.shape[1]),
        "output_columns": int(working.shape[1]),
        "schema": schema_report,
        "operations_completed": len(operation_reports),
        "operations": operation_reports,
        "warnings": warnings,
    }


def pipeline_from_history(history: list[dict[str, Any]], *, name: str, unexpected_columns: str = "preserve_unexpected") -> dict[str, Any]:
    """Convert portable cleaning history to an unfitted pipeline; learned values are refit on training data."""
    operation_specs = []
    for position, step in enumerate(history, start=1):
        step_type = step.get("type")
        targets = list(step.get("target_columns", []))
        parameters = dict(step.get("parameters", {}))
        if step_type in {"fill_mean", "fill_median", "fill_mode"}:
            operation_type = {"fill_mean": "impute_mean", "fill_median": "impute_median", "fill_mode": "impute_mode"}[step_type]
            operation_parameters = {}
        elif step_type == "fill_custom":
            operation_type, operation_parameters = "fill_constant", {"value": parameters.get("value")}
        elif step_type in {"forward_fill", "backward_fill", "drop_rows_missing", "drop_columns_missing", "drop_duplicates", "text_format", "harmonize", "outlier_cap"}:
            operation_type = step_type
            operation_parameters = {key: value for key, value in parameters.items() if key not in {"bounds"}}
            if step_type == "harmonize":
                operation_parameters["unknown_policy"] = operation_parameters.get("unknown_policy", "preserve")
        elif step_type == "strip_whitespace":
            operation_type, operation_parameters = "text_format", {"mode": "trim"}
        elif step_type in {"scale", "standardize", "normalize"}:
            method = parameters.get("method", "standard" if step_type == "scale" else None)
            operation_type = {
                "standard": "standardize",
                "minmax": "normalize",
                "robust": "robust_scale",
                "maxabs": "maxabs_scale",
            }.get(method)
            if operation_type is None:
                raise PipelineValidationError(f"history step {position} has unsupported scale method {method!r}")
            operation_parameters = {"range": parameters.get("range", [0.0, 1.0])} if operation_type == "normalize" else {}
        elif step_type == "outlier_remove_positions":
            raise PipelineValidationError(f"history step {position} uses row-position outlier removal, which cannot be reused safely on another dataset")
        elif step_type == "reset_columns":
            raise PipelineValidationError(f"history step {position} resets values to the source dataset and is not portable to another dataset")
        else:
            raise PipelineValidationError(f"history step {position} has unsupported operation {step_type!r}")
        if operation_type != "drop_duplicates" and not targets:
            raise PipelineValidationError(f"history step {position} has no explicit target columns; select targets before saving a reusable pipeline")
        operation_specs.append({"type": operation_type, "target_columns": targets, "parameters": operation_parameters})
    return create_pipeline(name, operation_specs, unexpected_columns=unexpected_columns)
