from __future__ import annotations

import pandas as pd


def category_frequencies(series: pd.Series) -> pd.Series:
    """Count every row, including missing values; intended for categorical summaries."""
    return series.value_counts(dropna=False)


def unique_count_from_frequencies(counts: pd.Series) -> int:
    """Return distinct non-missing categories from a complete frequency Series."""
    if counts.empty:
        return 0
    missing_count = int(pd.isna(counts.index).sum())
    return int(len(counts) - missing_count)


def _category_key(value: object) -> tuple:
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, bool) and missing:
        return ("missing",)
    try:
        hash(value)
    except TypeError as error:
        raise ValueError("Categorical values must be hashable") from error
    return ("value", type(value).__module__, type(value).__qualname__, value)


def _count_map(counts: pd.Series) -> dict[tuple, tuple[str, int]]:
    items = {}
    for value, count in counts.items():
        key = _category_key(value)
        label = "(Missing)" if key == ("missing",) else str(value)
        items[key] = (label, int(count))
    duplicate_labels: dict[str, int] = {}
    for label, _ in items.values():
        duplicate_labels[label] = duplicate_labels.get(label, 0) + 1
    for key, (label, count) in list(items.items()):
        if duplicate_labels[label] > 1:
            value_type = key[2] if key[0] == "value" else "missing"
            items[key] = (f"{label} ({value_type})", count)
    return items


def comparison_table(
    before_counts: pd.Series,
    after_counts: pd.Series,
    limit: int = 20,
    before_label: str = "Before",
    after_label: str = "After",
) -> pd.DataFrame:
    """Prepare a full-count, top-category comparison table without sampling rows."""
    if limit < 0:
        raise ValueError("limit must be non-negative")
    before = _count_map(before_counts)
    after = _count_map(after_counts)
    totals: dict[tuple, int] = {}
    labels: dict[tuple, str] = {}
    for source in (before, after):
        for key, (label, count) in source.items():
            totals[key] = totals.get(key, 0) + count
            labels[key] = label
    top_keys = sorted(totals, key=lambda key: (-totals[key], labels[key].casefold(), labels[key]))[:limit]
    rows = []
    for key in top_keys:
        rows.extend([
            {"category": labels[key], "count": before.get(key, (labels[key], 0))[1], "version": before_label},
            {"category": labels[key], "count": after.get(key, (labels[key], 0))[1], "version": after_label},
        ])
    return pd.DataFrame(rows, columns=["category", "count", "version"])
