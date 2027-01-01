from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


def quality_score(df: pd.DataFrame, completeness_weight: float = 0.7) -> dict[str, Any]:
    """Application-specific score using completeness and exact duplicate-row rate only."""
    if not 0 <= completeness_weight <= 1:
        raise ValueError("completeness_weight must be between 0 and 1")
    rows, columns = df.shape
    if rows == 0 or columns == 0:
        return {
            "score": None,
            "dimensions": {},
            "weights": {},
            "methodology": (
                "Score unavailable: the dataset has no measurable cells/rows. "
                "Validity and consistency are excluded because no validation rules are configured."
            ),
        }

    cells = rows * columns
    completeness = float(df.notna().to_numpy().sum() / cells)
    uniqueness = float(1 - df.duplicated().sum() / rows)
    weights = {"completeness": float(completeness_weight), "uniqueness": float(1 - completeness_weight)}
    score = 100 * (completeness * weights["completeness"] + uniqueness * weights["uniqueness"])
    return {
        "score": round(score, 2),
        "dimensions": {"completeness": completeness, "uniqueness": uniqueness},
        "weights": weights,
        "methodology": (
            "Completeness = non-missing cells / all cells. Uniqueness = 1 - exact duplicate rows / rows. "
            "Weights are configurable and normalized by their 0–1 inputs. Validity and consistency "
            "are excluded because no validation/consistency rules are configured. Outliers and low-cardinality "
            "columns are not penalized. This is an application-specific indicator, not a universal quality measure."
        ),
    }


def _is_datetime_text(series: pd.Series, column_name: str) -> bool:
    values = series.dropna()
    if values.empty or pd.api.types.is_numeric_dtype(series):
        return False
    named_date = bool(re.search(r"date|time|päiv|aika", column_name, flags=re.IGNORECASE))
    sample = values.astype(str).head(500)
    date_looking = sample.str.contains(r"[-/:T]", regex=True).mean() >= 0.6
    if not named_date and not date_looking:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


def _safe_nunique(series: pd.Series) -> int:
    try:
        return int(series.nunique(dropna=True))
    except TypeError:
        return int(series.dropna().map(repr).nunique())


def _profile_column(series: pd.Series, name: str, position: int, rows: int) -> dict[str, Any]:
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    unique_count = _safe_nunique(series)
    is_bool = pd.api.types.is_bool_dtype(series) or (
        not non_null.empty and all(isinstance(value, (bool, np.bool_)) for value in non_null)
    )
    is_numeric = pd.api.types.is_numeric_dtype(series) and not is_bool
    is_native_datetime = pd.api.types.is_datetime64_any_dtype(series)
    datetime_text = not is_native_datetime and _is_datetime_text(series, name)

    if is_bool:
        inferred_type = "boolean"
    elif is_numeric:
        inferred_type = "numeric"
    elif is_native_datetime or datetime_text:
        inferred_type = "datetime"
    else:
        inferred_type = "categorical"

    numeric_parse_percent = None
    mixed_types = False
    suspicious = False
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        python_types = {type(value).__name__ for value in non_null}
        mixed_types = len(python_types) > 1
        parsed_numeric = pd.to_numeric(non_null, errors="coerce")
        numeric_parse_percent = float(parsed_numeric.notna().mean() * 100) if len(non_null) else 0.0
        suspicious = mixed_types or (numeric_parse_percent >= 80 and inferred_type == "categorical")
        if datetime_text and pd.api.types.is_object_dtype(series):
            suspicious = True

    numeric_values = pd.to_numeric(series, errors="coerce") if is_numeric else pd.Series(dtype=float)
    numeric_finite = numeric_values[np.isfinite(numeric_values.to_numpy(dtype=float, na_value=np.nan))] if is_numeric else pd.Series(dtype=float)
    profile: dict[str, Any] = {
        "position": position,
        "column": name,
        "dtype": str(series.dtype),
        "inferred_type": inferred_type,
        "missing_count": missing_count,
        "missing_percent": round(missing_count / rows * 100, 2) if rows else 0.0,
        "unique_count": unique_count,
        "unique_percent": round(unique_count / rows * 100, 2) if rows else 0.0,
        "is_constant": bool(rows > 0 and unique_count <= 1),
        "memory_bytes": int(series.memory_usage(index=False, deep=True)),
        "infinite_count": int((~np.isfinite(numeric_values.to_numpy(dtype=float, na_value=np.nan))).sum() - numeric_values.isna().sum()) if is_numeric else 0,
        "mixed_python_types": mixed_types,
        "numeric_parse_percent": round(numeric_parse_percent, 2) if numeric_parse_percent is not None else None,
        "suspicious_type": bool(suspicious),
        "potential_identifier": False,
        "identifier_reason": None,
        "outlier_count": 0,
        "outlier_percent": 0.0,
        "top_categories": [],
        "high_cardinality": False,
    }

    if is_numeric:
        values = numeric_finite.astype(float)
        profile.update({
            "mean": float(values.mean()) if len(values) else None,
            "median": float(values.median()) if len(values) else None,
            "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "minimum": float(values.min()) if len(values) else None,
            "q1": float(values.quantile(0.25)) if len(values) else None,
            "q3": float(values.quantile(0.75)) if len(values) else None,
            "maximum": float(values.max()) if len(values) else None,
            "skewness": float(values.skew()) if len(values) > 2 else None,
            "kurtosis": float(values.kurt()) if len(values) > 3 else None,
        })
        if len(values):
            q1, q3 = values.quantile([0.25, 0.75])
            spread = q3 - q1
            outliers = (values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)
            profile["outlier_count"] = int(outliers.sum())
            profile["outlier_percent"] = round(float(outliers.mean() * 100), 2)
    elif inferred_type == "datetime":
        date_values = pd.to_datetime(series, errors="coerce", format="mixed")
        profile["date_minimum"] = date_values.min() if date_values.notna().any() else None
        profile["date_maximum"] = date_values.max() if date_values.notna().any() else None
        profile["missing_timestamp_count"] = int(date_values.isna().sum())
    else:
        counts = series.astype("string").fillna("(puuttuva)").value_counts(dropna=False)
        profile["top_categories"] = [
            {"value": str(value), "count": int(count), "percent": round(int(count) / rows * 100, 2) if rows else 0.0}
            for value, count in counts.head(10).items()
        ]
        profile["high_cardinality"] = unique_count > 20

    normalized_name = name.casefold()
    identifier_name = any(token in normalized_name.split("_") for token in ("id", "key", "uuid", "guid")) or normalized_name.endswith(("id", "key", "code"))
    unique_ratio = unique_count / max(1, len(non_null))
    if unique_ratio >= 0.8 and (identifier_name or (rows >= 10 and unique_ratio >= 0.98)):
        profile["potential_identifier"] = True
        profile["identifier_reason"] = "Identifier-like name and/or high unique-value ratio; verify before use."

    return profile


def profile_dataset(df: pd.DataFrame, completeness_weight: float = 0.7) -> dict[str, Any]:
    """Profile every column without modifying it; duplicate labels are addressed by position."""
    rows, columns = df.shape
    column_profiles = [
        _profile_column(df.iloc[:, position], str(name), position, rows)
        for position, name in enumerate(df.columns)
    ]
    counts = {kind: sum(item["inferred_type"] == kind for item in column_profiles) for kind in ("numeric", "categorical", "boolean", "datetime")}
    score = quality_score(df, completeness_weight=completeness_weight)
    overview = {
        "rows": int(rows),
        "columns": int(columns),
        "missing_values": int(df.isna().to_numpy().sum()),
        "missing_percent": (float(df.isna().to_numpy().mean() * 100) if rows and columns else 0.0),
        "duplicate_rows": int(df.duplicated().sum()) if df.columns.is_unique else int(df.T.duplicated().sum()),
        "memory_bytes": int(df.memory_usage(index=True, deep=True).sum()),
        "numeric_columns": counts["numeric"],
        "categorical_columns": counts["categorical"],
        "boolean_columns": counts["boolean"],
        "datetime_columns": counts["datetime"],
        "constant_columns": sum(bool(item["is_constant"]) for item in column_profiles),
        "identifier_candidates": sum(bool(item["potential_identifier"]) for item in column_profiles),
        "quality_score": score["score"],
        "quality_dimensions": score["dimensions"],
        "quality_weights": score["weights"],
        "quality_methodology": score["methodology"],
    }
    return {"overview": overview, "columns": column_profiles}
