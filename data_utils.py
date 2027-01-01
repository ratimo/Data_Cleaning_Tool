from __future__ import annotations

import csv
import io
import re
from typing import Literal

import pandas as pd

MissingStrategy = Literal["keep", "drop_rows", "median_mode"]


def load_dataframe(file_name: str, contents: bytes) -> pd.DataFrame:
    """Load supported tabular formats from uploaded bytes, case-insensitively."""
    file_name_lower = file_name.lower()
    buffer = io.BytesIO(contents)
    if file_name_lower.endswith(".csv"):
        try:
            text = contents.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = contents.decode("cp1252")
        try:
            delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\\t|").delimiter
        except csv.Error:
            delimiter = ","
        return pd.read_csv(io.StringIO(text), sep=delimiter)
    if file_name_lower.endswith(".xlsx"):
        return pd.read_excel(buffer)
    raise ValueError("Only CSV or XLSX files are supported")



def calculate_quality_metrics(df: pd.DataFrame) -> dict[str, int | float]:
    """Return dataset-level quality metrics, with safe percentages for empty data."""
    rows, columns = df.shape
    missing_values = int(df.isna().sum().sum())
    columns_with_missing = int((df.isna().sum() > 0).sum())
    complete_rows = int(df.dropna().shape[0])
    duplicate_rows = int(df.duplicated().sum())
    cells = rows * columns

    return {
        "rows": rows,
        "columns": columns,
        "missing_values": missing_values,
        "columns_with_missing": columns_with_missing,
        "complete_rows": complete_rows,
        "missing_percent": (missing_values / cells * 100) if cells else 0.0,
        "complete_percent": (complete_rows / rows * 100) if rows else 0.0,
        "duplicate_rows": duplicate_rows,
        "duplicate_percent": (duplicate_rows / rows * 100) if rows else 0.0,
    }


def profile_columns(df: pd.DataFrame) -> list[dict[str, object]]:
    """Return a display-ready, null-safe profile for each column."""
    rows = len(df)
    profiles: list[dict[str, object]] = []
    for column in df.columns:
        series = df[column]
        non_null = series.dropna()
        unique_count = int(series.nunique(dropna=True))
        modes = series.mode(dropna=True)
        is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        is_datetime = pd.api.types.is_datetime64_any_dtype(series)
        profiles.append({
            "column": str(column),
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_percent": round(float(series.isna().mean() * 100), 2) if rows else 0.0,
            "unique_count": unique_count,
            "unique_percent": round(unique_count / rows * 100, 2) if rows else 0.0,
            "is_constant": bool(rows > 0 and unique_count <= 1),
            "minimum": non_null.min() if (is_numeric or is_datetime) and not non_null.empty else None,
            "maximum": non_null.max() if (is_numeric or is_datetime) and not non_null.empty else None,
            "mean": float(non_null.mean()) if is_numeric and not non_null.empty else None,
            "most_common": modes.iloc[0] if not modes.empty else None,
            "example": non_null.iloc[0] if not non_null.empty else None,
            "memory_kb": round(float(series.memory_usage(index=False, deep=True) / 1024), 2),
        })
    return profiles


def build_ai_metadata_summary(df: pd.DataFrame) -> dict[str, object]:
    """Return metadata-only summary without individual rows or cell values."""
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": [
            {
                "column": str(column),
                "dtype": str(df[column].dtype),
                "missing_count": int(df[column].isna().sum()),
                "missing_percent": round(float(df[column].isna().mean() * 100), 2) if len(df) else 0.0,
            }
            for column in df.columns
        ],
    }


def clean_dataframe(
    df: pd.DataFrame,
    *,
    missing_strategy: MissingStrategy = "keep",
    drop_duplicates: bool = False,
    strip_whitespace: bool = False,
) -> pd.DataFrame:
    """Apply explicit, reproducible cleanup choices without mutating the source."""
    if missing_strategy not in {"keep", "drop_rows", "median_mode"}:
        raise ValueError("missing_strategy must be 'keep', 'drop_rows', or 'median_mode'")

    cleaned = df.copy(deep=True)
    if strip_whitespace:
        text_columns = cleaned.select_dtypes(include=["object", "string", "category"]).columns
        for column in text_columns:
            cleaned[column] = cleaned[column].map(
                lambda value: value.strip() if isinstance(value, str) else value
            )

    if missing_strategy == "drop_rows":
        cleaned = cleaned.dropna(axis=0, how="any")
    elif missing_strategy == "median_mode":
        for column in cleaned.columns:
            series = cleaned[column]
            if not series.isna().any() or series.dropna().empty:
                continue
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                fill_value = series.median()
            else:
                modes = series.mode(dropna=True)
                if modes.empty:
                    continue
                fill_value = modes.iloc[0]
            if pd.api.types.is_integer_dtype(series) and not float(fill_value).is_integer():
                series = series.astype("Float64")
            cleaned[column] = series.fillna(fill_value)

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates(keep="first")

    return cleaned


def build_mysql_create_table_sql(df: pd.DataFrame, table_name: str) -> str:
    """Build conservative MySQL DDL, escaping column identifiers and validating table name."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
        raise ValueError("Table name must contain only letters, numbers, and underscores")
    if len(df.columns) == 0:
        raise ValueError("Cannot create a table without columns")

    fields: list[str] = []
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_bool_dtype(series):
            sql_type = "BOOLEAN"
        elif pd.api.types.is_integer_dtype(series):
            sql_type = "BIGINT"
        elif pd.api.types.is_float_dtype(series):
            sql_type = "DOUBLE"
        elif pd.api.types.is_datetime64_any_dtype(series):
            sql_type = "DATETIME"
        else:
            non_null = series.dropna().astype(str)
            if non_null.empty:
                sql_type = "VARCHAR(1)"
            else:
                max_chars = int(non_null.str.len().max())
                max_bytes = int(non_null.map(lambda value: len(value.encode("utf-8"))).max())
                if max_chars <= 255 and max_bytes <= 1020:
                    sql_type = f"VARCHAR({max_chars})"
                elif max_bytes <= 65_535:
                    sql_type = "TEXT"
                elif max_bytes <= 16_777_215:
                    sql_type = "MEDIUMTEXT"
                else:
                    sql_type = "LONGTEXT"

        escaped_column = str(column).replace("`", "``")
        fields.append(f"  `{escaped_column}` {sql_type} NULL")

    columns_sql = ",\n".join(fields)
    return f"CREATE TABLE `{table_name}` (\n{columns_sql}\n);"


