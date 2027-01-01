from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from harmonization import (
    FORMAT_MODES,
    apply_approved_mappings,
    apply_text_formatting,
    validate_mapping_dictionary,
)
from preprocessing_pipelines import transform_pipeline, validate_pipeline_definition


SCALE_METHODS = {"standard", "minmax", "robust", "maxabs"}
OUTLIER_METHODS = {"iqr", "zscore"}


def _validate_frame(df: pd.DataFrame) -> None:
    if not df.columns.is_unique:
        raise ValueError("Transformation operations require unique column names")


def _finite_numeric(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric[np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))]


def _scale_parameters(series: pd.Series, method: str, value_range: list[float]) -> dict[str, float]:
    values = _finite_numeric(series).astype(float)
    if values.empty:
        return {"center": 0.0, "scale": 0.0, "lower": float(value_range[0]), "upper": float(value_range[1])}

    if method == "standard":
        center, scale = float(values.mean()), float(values.std(ddof=0))
    elif method == "minmax":
        center = float(values.min())
        scale = float(values.max() - values.min())
    elif method == "robust":
        center = float(values.median())
        scale = float(values.quantile(0.75) - values.quantile(0.25))
    elif method == "maxabs":
        center = 0.0
        scale = float(values.abs().max())
    else:
        raise ValueError("method must be standard, minmax, robust, or maxabs")

    return {"center": center, "scale": scale, "lower": float(value_range[0]), "upper": float(value_range[1])}


def _outlier_bounds(series: pd.Series, method: str, threshold: float) -> tuple[float, float]:
    values = _finite_numeric(series).astype(float)
    if values.empty:
        return float("-inf"), float("inf")
    if method == "iqr":
        q1, q3 = float(values.quantile(0.25)), float(values.quantile(0.75))
        spread = q3 - q1
        return q1 - threshold * spread, q3 + threshold * spread
    if method == "zscore":
        center, spread = float(values.mean()), float(values.std(ddof=0))
        if spread == 0:
            return float("-inf"), float("inf")
        return center - threshold * spread, center + threshold * spread
    raise ValueError("method must be 'iqr' or 'zscore'")


def detect_outliers(series: pd.Series, method: str = "iqr", threshold: float = 1.5) -> dict[str, Any]:
    """Detect finite numeric outliers and return positional locations and fitted bounds."""
    if method not in OUTLIER_METHODS:
        raise ValueError("method must be 'iqr' or 'zscore'")
    if threshold <= 0:
        raise ValueError("threshold must be greater than zero")
    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(values)
    lower, upper = _outlier_bounds(series, method, float(threshold))
    positions = np.flatnonzero(finite & ((values < lower) | (values > upper))).tolist()
    finite_count = int(finite.sum())
    return {
        "method": method,
        "threshold": float(threshold),
        "count": len(positions),
        "percent": (len(positions) / finite_count * 100) if finite_count else 0.0,
        "finite_count": finite_count,
        "non_finite_count": int((~finite).sum()),
        "positions": positions,
        "lower_bound": lower,
        "upper_bound": upper,
    }


def _apply_step(
    df: pd.DataFrame, step: dict[str, Any], original: pd.DataFrame | None = None
) -> pd.DataFrame:
    _validate_frame(df)
    result = df.copy(deep=True)
    operation = step["type"]
    columns = list(step.get("target_columns", []))
    parameters = step.get("parameters", {})
    if operation == "reset_columns":
        if original is None:
            raise ValueError("Resetting columns requires the immutable original dataset")
        if not original.index.is_unique or not result.index.is_unique:
            raise ValueError("Reset selected columns requires unique row indexes")
        unknown_original = [column for column in columns if column not in original.columns]
        if unknown_original:
            raise ValueError(f"Columns are not present in the original dataset: {unknown_original}")
        source_positions = original.index.get_indexer(result.index)
        if np.any(source_positions < 0):
            raise ValueError("Working rows cannot be matched to the immutable original dataset")
        for column in columns:
            source_series = original.iloc[source_positions, original.columns.get_loc(column)].reset_index(drop=True)
            if column in result.columns:
                result[column] = source_series.array
            else:
                original_position = original.columns.get_loc(column)
                insertion_position = sum(
                    1 for preceding in original.columns[:original_position] if preceding in result.columns
                )
                result.insert(insertion_position, column, source_series.array)
        return result
    unknown = [column for column in columns if column not in result.columns]

    if operation == "drop_rows_missing":
        return result.dropna(subset=columns or None, how="any")
    if operation == "drop_columns_missing":
        targets = columns or result.columns[result.isna().any()].tolist()
        return result.drop(columns=targets)
    if operation in {"fill_mean", "fill_median", "fill_mode", "fill_custom", "forward_fill", "backward_fill"}:
        if unknown:
            raise ValueError(f"Unknown target columns: {unknown}")
        targets = columns or result.columns.tolist()
        for column in targets:
            series = result[column]
            missing = series.isna()
            if not missing.any():
                continue
            if operation == "fill_mean":
                values = _finite_numeric(series)
                fill_value = float(values.mean()) if not values.empty else None
            elif operation == "fill_median":
                values = _finite_numeric(series)
                fill_value = float(values.median()) if not values.empty else None
            elif operation == "fill_mode":
                modes = series.mode(dropna=True)
                fill_value = modes.iloc[0] if not modes.empty else None
            elif operation == "fill_custom":
                fill_value = parameters.get("value")
            elif operation == "forward_fill":
                result[column] = series.ffill()
                continue
            else:
                result[column] = series.bfill()
                continue
            if fill_value is not None:
                if pd.api.types.is_integer_dtype(series) and isinstance(fill_value, (float, np.floating)) and not float(fill_value).is_integer():
                    series = series.astype("Float64")
                elif not pd.api.types.is_object_dtype(series) and not (
                    pd.api.types.is_numeric_dtype(series) and isinstance(fill_value, (int, float, np.number))
                ) and not (pd.api.types.is_bool_dtype(series) and isinstance(fill_value, (bool, np.bool_))):
                    series = series.astype(object)
                result[column] = series.fillna(fill_value)
        return result
    if operation == "strip_whitespace":
        if unknown:
            raise ValueError(f"Unknown target columns: {unknown}")
        targets = columns or result.select_dtypes(include=["object", "string", "category"]).columns.tolist()
        for column in targets:
            result[column] = result[column].map(lambda value: value.strip() if isinstance(value, str) else value)
        return result
    if operation == "text_format":
        if unknown:
            raise ValueError(f"Unknown target columns: {unknown}")
        if not columns:
            raise ValueError("Explicit text formatting requires at least one target column")
        mode = parameters.get("mode")
        if mode not in FORMAT_MODES:
            raise ValueError(f"mode must be one of {sorted(FORMAT_MODES)}")
        for column in columns:
            result[column] = apply_text_formatting(result[column], mode)
        return result
    if operation == "harmonize":
        if unknown:
            raise ValueError(f"Unknown target columns: {unknown}")
        mappings = parameters.get("mappings")
        validated = validate_mapping_dictionary({"format_version": 1, "mappings": mappings})
        if not validated["mappings"] or any(item["approval_status"] != "approved" for item in validated["mappings"]):
            raise ValueError("Only explicitly approved harmonization mappings can be applied")
        invalid_targets = sorted({item["column"] for item in validated["mappings"]} - set(columns))
        if invalid_targets:
            raise ValueError(f"Harmonization mappings target unselected columns: {invalid_targets}")
        for column in columns:
            column_mappings = [item for item in validated["mappings"] if item["column"] == column]
            if column_mappings:
                result[column] = apply_approved_mappings(result[column], column_mappings)
        return result
    if operation == "drop_duplicates":
        return result.drop_duplicates(keep=parameters.get("keep", "first"))
    if operation == "pipeline_transform":
        transformed, _ = transform_pipeline(parameters.get("pipeline"), result)
        return transformed
    if operation in {"scale", "standardize", "normalize"}:
        method = parameters.get("method")
        if operation == "standardize" and method != "standard":
            raise ValueError("standardize operations require the standard method")
        if operation == "normalize" and method != "minmax":
            raise ValueError("normalize operations require the minmax method")
        if method not in SCALE_METHODS:
            raise ValueError("method must be standard, minmax, robust, or maxabs")
        if unknown:
            raise ValueError(f"Unknown target columns: {unknown}")
        for column in columns:
            numeric = pd.to_numeric(result[column], errors="coerce")
            fitted = parameters["scale_parameters"][column]
            scale = float(fitted["scale"])
            if scale == 0:
                raw_values = numeric.to_numpy(dtype=float, na_value=np.nan)
                constant_value = fitted["lower"] if method == "minmax" else 0.0
                transformed = pd.Series(np.where(np.isfinite(raw_values), constant_value, raw_values), index=result.index)
            elif method == "minmax":
                transformed = (numeric - fitted["center"]) / scale * (fitted["upper"] - fitted["lower"]) + fitted["lower"]
            else:
                transformed = (numeric - fitted["center"]) / scale
            result[column] = transformed
        return result
    if operation == "outlier_cap":
        if unknown:
            raise ValueError(f"Unknown target columns: {unknown}")
        for column in columns:
            bounds = parameters["bounds"][column]
            numeric = pd.to_numeric(result[column], errors="coerce")
            finite = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
            result.loc[finite, column] = numeric.loc[finite].clip(bounds["lower"], bounds["upper"])
        return result
    if operation == "outlier_remove_positions":
        positions = sorted({int(position) for position in parameters.get("positions", [])})
        if any(position < 0 or position >= len(result) for position in positions):
            raise ValueError("Outlier row positions are outside the current dataset")
        keep = np.ones(len(result), dtype=bool)
        keep[positions] = False
        return result.iloc[keep].copy()
    raise ValueError(f"Unsupported transformation: {operation}")


def _changed_values(before: pd.DataFrame, after: pd.DataFrame, columns: list[str]) -> int:
    if len(before) != len(after):
        return 0
    total = 0
    for column in columns:
        if column not in before.columns or column not in after.columns:
            continue
        left, right = before[column].reset_index(drop=True), after[column].reset_index(drop=True)
        equal = left.eq(right) | (left.isna() & right.isna())
        total += int((~equal.fillna(False)).sum())
    return total


def append_transformation(
    original: pd.DataFrame,
    history: list[dict[str, Any]],
    operation: str,
    columns: list[str] | None,
    parameters: dict[str, Any] | None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fit any needed parameters, append one serializable step, and replay from original."""
    _validate_frame(original)
    current = replay_transformations(original, history)
    targets = list(columns or [])
    params = dict(parameters or {})

    if operation == "pipeline_transform":
        pipeline = validate_pipeline_definition(params.get("pipeline"))
        if pipeline["fit_state"] != "fitted":
            raise ValueError("pipeline_transform requires a fitted pipeline; fit it on training data first")
        params["pipeline"] = pipeline
        pipeline_targets = list(dict.fromkeys(
            column for step in pipeline["operations"] for column in step["target_columns"]
        ))
        targets = pipeline_targets or current.columns.tolist()
    elif operation == "harmonize":
        mappings = validate_mapping_dictionary({"format_version": 1, "mappings": params.get("mappings")})
        if not mappings["mappings"] or any(item["approval_status"] != "approved" for item in mappings["mappings"]):
            raise ValueError("Only explicitly approved harmonization mappings can be applied")
        invalid_targets = sorted({item["column"] for item in mappings["mappings"]} - set(targets))
        if invalid_targets:
            raise ValueError(f"Harmonization mappings target unselected columns: {invalid_targets}")
        params["mappings"] = mappings["mappings"]
    elif operation == "text_format":
        mode = params.get("mode")
        if mode not in FORMAT_MODES:
            raise ValueError(f"mode must be one of {sorted(FORMAT_MODES)}")
        if not targets:
            raise ValueError("Explicit text formatting requires at least one target column")
    elif operation in {"scale", "standardize", "normalize"}:
        expected_method = {"standardize": "standard", "normalize": "minmax"}.get(operation)
        if expected_method and params.get("method", expected_method) != expected_method:
            raise ValueError(f"{operation} operation cannot use method {params.get('method')!r}")
        method = expected_method or params.get("method", "standard")
        if method not in SCALE_METHODS:
            raise ValueError("method must be standard, minmax, robust, or maxabs")
        value_range = params.get("range", [0.0, 1.0])
        if len(value_range) != 2 or float(value_range[0]) >= float(value_range[1]):
            raise ValueError("Scale range must contain an increasing lower and upper bound")
        params["method"] = method
        params["range"] = [float(value_range[0]), float(value_range[1])]
        params["scale_parameters"] = {
            column: _scale_parameters(current[column], method, params["range"])
            for column in targets
        }
    elif operation == "outlier_cap":
        method = params.get("method", "iqr")
        threshold = float(params.get("threshold", 1.5 if method == "iqr" else 3.0))
        if method not in OUTLIER_METHODS or threshold <= 0:
            raise ValueError("Provide a supported outlier method and a positive threshold")
        params["method"], params["threshold"] = method, threshold
        params["bounds"] = {
            column: dict(zip(("lower", "upper"), _outlier_bounds(current[column], method, threshold)))
            for column in targets
        }

    step = {
        "type": operation,
        "target_columns": targets,
        "parameters": params,
        "order": len(history) + 1,
    }
    before = current
    if operation == "pipeline_transform":
        after, execution_report = transform_pipeline(params["pipeline"], before)
        step["execution_report"] = execution_report
    else:
        after = _apply_step(before, step, original=original)
    step["affected_rows"] = abs(len(after) - len(before))
    step["affected_columns"] = abs(len(after.columns) - len(before.columns))
    step["affected_values"] = _changed_values(before, after, targets)
    new_history = [dict(item) for item in history] + [step]
    return after, new_history


def replay_transformations(original: pd.DataFrame, history: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the working dataset deterministically from the immutable original."""
    _validate_frame(original)
    working = original.copy(deep=True)
    for step in history:
        working = _apply_step(working, step, original=original)
    return working


def undo_last_transformation(
    original: pd.DataFrame, history: list[dict[str, Any]]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    shortened = [dict(item) for item in history[:-1]]
    for order, step in enumerate(shortened, start=1):
        step["order"] = order
    return replay_transformations(original, shortened), shortened


def reset_transformations(
    original: pd.DataFrame, history: list[dict[str, Any]], orders: list[int]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Remove selected one-based steps and recalculate remaining effects in replay order."""
    remove = set(orders)
    removed_row_steps = [
        step for step in history
        if step.get("order") in remove and step.get("affected_rows", 0) > 0
    ]
    if removed_row_steps and any(
        step.get("type") == "outlier_remove_positions"
        and any(step.get("order", 0) > removed.get("order", 0) for removed in removed_row_steps)
        for step in history if step.get("order") not in remove
    ):
        raise ValueError(
            "Removing an earlier row-changing step invalidates later stored outlier row positions; "
            "remove the dependent outlier step(s) as well."
        )
    candidates = [dict(item) for item in history if item.get("order") not in remove]
    working = original.copy(deep=True)
    rebuilt: list[dict[str, Any]] = []
    for order, step in enumerate(candidates, start=1):
        step["order"] = order
        before = working
        after = _apply_step(before, step, original=original)
        step["affected_rows"] = abs(len(after) - len(before))
        step["affected_columns"] = abs(len(after.columns) - len(before.columns))
        step["affected_values"] = _changed_values(before, after, list(step.get("target_columns", [])))
        rebuilt.append(step)
        working = after
    return working, rebuilt


def correlation_comparison(
    original: pd.DataFrame,
    transformed: pd.DataFrame,
    columns: list[str],
    method: str = "pearson",
) -> dict[str, pd.DataFrame]:
    """Return aligned original, transformed, and difference correlation matrices."""
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("method must be pearson, spearman, or kendall")
    order = list(dict.fromkeys(columns))

    def matrix(frame: pd.DataFrame) -> pd.DataFrame:
        present = [column for column in order if column in frame.columns]
        if present:
            numeric = frame[present].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            computed = numeric.corr(method=method, min_periods=2)
            computed = computed.reindex(index=order, columns=order)
        else:
            computed = pd.DataFrame(index=order, columns=order, dtype=float)
        return computed.astype(float)

    before = matrix(original)
    after = matrix(transformed)
    return {"original": before, "transformed": after, "difference": after - before}


def initialize_dataset_state(state: Any, dataframe: pd.DataFrame, filename: str | None = None) -> None:
    """Set immutable baseline and empty replay history for a newly uploaded file."""
    original = dataframe
    state["original_df"] = original
    state["source_df"] = original  # Backward-compatible alias used by existing pages.
    state["df"] = original.copy(deep=True)
    state["transformation_history"] = []
    state["data_modified"] = False
    state["active_matches_original"] = True
    state["dataset_revision"] = 0
    for key in ("profile_original", "profile_working", "profile_working_revision"):
        state.pop(key, None)
    if filename is not None:
        state["uploaded_filename"] = filename
    for key in ("openai_summary", "token_usage", "encoded_df", "export_csv_bytes", "export_excel_bytes", "export_revision"):
        state.pop(key, None)
    for key in list(state.keys()):
        if str(key).startswith("preview_"):
            state.pop(key, None)


def _invalidate_derived_state(state: Any) -> None:
    for key in ("openai_summary", "token_usage", "encoded_df", "export_csv_bytes", "export_excel_bytes", "export_revision"):
        state.pop(key, None)
    for key in list(state.keys()):
        if str(key).startswith("preview_"):
            state.pop(key, None)


def apply_transformation_to_state(
    state: Any, operation: str, columns: list[str] | None, parameters: dict[str, Any] | None
) -> pd.DataFrame:
    """Apply exactly one user-confirmed operation; regular app reruns do not call this."""
    original = state.get("original_df", state.get("source_df"))
    if not isinstance(original, pd.DataFrame):
        raise ValueError("No original dataset is loaded")
    history = state.get("transformation_history", [])
    working, updated_history = append_transformation(original, history, operation, columns, parameters)
    state["df"] = working
    state["transformation_history"] = updated_history
    state["data_modified"] = bool(updated_history)
    state["active_matches_original"] = not bool(updated_history)
    state["dataset_revision"] = state.get("dataset_revision", 0) + 1
    state.pop("profile_working", None)
    state.pop("profile_working_revision", None)
    _invalidate_derived_state(state)
    return working


def undo_transformation_in_state(state: Any) -> pd.DataFrame:
    original = state.get("original_df", state.get("source_df"))
    if not isinstance(original, pd.DataFrame):
        raise ValueError("No original dataset is loaded")
    working, history = undo_last_transformation(original, state.get("transformation_history", []))
    state["df"], state["transformation_history"] = working, history
    state["data_modified"] = bool(history)
    state["active_matches_original"] = not bool(history)
    state["dataset_revision"] = state.get("dataset_revision", 0) + 1
    state.pop("profile_working", None)
    state.pop("profile_working_revision", None)
    _invalidate_derived_state(state)
    return working


def reset_transformations_in_state(state: Any, orders: list[int] | None = None) -> pd.DataFrame:
    original = state.get("original_df", state.get("source_df"))
    if not isinstance(original, pd.DataFrame):
        raise ValueError("No original dataset is loaded")
    if orders is None:
        history: list[dict[str, Any]] = []
        working = original.copy(deep=True)
    else:
        working, history = reset_transformations(original, state.get("transformation_history", []), orders)
    state["df"], state["transformation_history"] = working, history
    state["data_modified"] = bool(history)
    state["active_matches_original"] = not bool(history)
    state["dataset_revision"] = state.get("dataset_revision", 0) + 1
    state.pop("profile_working", None)
    state.pop("profile_working_revision", None)
    _invalidate_derived_state(state)
    return working
