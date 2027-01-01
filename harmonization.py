from __future__ import annotations

import csv
import difflib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Iterable

import pandas as pd

MAPPING_FORMAT_VERSION = 1
MAPPING_FIELDS = ("column", "original_value", "canonical_value", "mapping_method", "approval_status")
MAPPING_CSV_FIELDS = (*MAPPING_FIELDS, "domain")
VALID_APPROVAL_STATES = {"approved", "pending", "rejected"}
FORMAT_MODES = {
    "trim": "Remove leading and trailing whitespace",
    "collapse_whitespace": "Collapse repeated whitespace and trim edges",
    "casefold": "Convert text to case-folded form",
    "unicode_nfkc": "Apply Unicode NFKC normalization",
    "punctuation_to_space": "Replace punctuation with spaces and collapse whitespace",
    "punctuation_remove": "Remove punctuation characters",
    "remove_accents": "Remove combining accent marks",
}


def normalize_text(
    value: Any,
    *,
    casefold: bool = True,
    collapse_whitespace: bool = True,
    punctuation: str = "keep",
    remove_accents: bool = False,
) -> Any:
    """Deterministic text formatting only; it does not infer semantic equivalence."""
    if not isinstance(value, str):
        return value
    if punctuation not in {"keep", "space", "remove"}:
        raise ValueError("punctuation must be keep, space, or remove")
    normalized = unicodedata.normalize("NFKC", value)
    if remove_accents:
        normalized = "".join(
            character for character in unicodedata.normalize("NFKD", normalized)
            if not unicodedata.category(character).startswith("M")
        )
        normalized = unicodedata.normalize("NFKC", normalized)
    if casefold:
        normalized = normalized.casefold()
    if punctuation != "keep":
        output = []
        for character in normalized:
            category = unicodedata.category(character)
            if category.startswith("P"):
                if punctuation == "space":
                    output.append(" ")
                continue
            output.append(character)
        normalized = "".join(output)
    if collapse_whitespace:
        normalized = " ".join(normalized.split())
        return normalized.strip()
    return normalized


def apply_text_formatting(series: pd.Series, mode: str) -> pd.Series:
    """Apply an explicitly selected deterministic text-formatting operation."""
    if mode not in FORMAT_MODES:
        raise ValueError(f"Unsupported formatting mode: {mode}")
    source = series.astype(object) if isinstance(series.dtype, pd.CategoricalDtype) else series

    def transform(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        if mode == "trim":
            return value.strip()
        if mode == "collapse_whitespace":
            return " ".join(value.split())
        if mode == "casefold":
            return value.casefold()
        if mode == "unicode_nfkc":
            return unicodedata.normalize("NFKC", value)
        if mode == "punctuation_to_space":
            return normalize_text(value, casefold=False, punctuation="space")
        if mode == "punctuation_remove":
            return normalize_text(value, casefold=False, punctuation="remove", collapse_whitespace=False)
        unaccented = "".join(
            character for character in unicodedata.normalize("NFD", value)
            if not unicodedata.category(character).startswith("M")
        )
        return unicodedata.normalize("NFC", unaccented)

    return source.map(transform)


def _canonical_value(values: list[str], counts: Counter[str]) -> str:
    return sorted(
        values,
        key=lambda value: (
            -counts[value],
            value != unicodedata.normalize("NFKC", value),
            value != " ".join(value.split()),
            value.casefold(),
            value,
        ),
    )[0]


def _same_numeric_suffix_family(left: str, right: str) -> bool:
    left_match = re.fullmatch(r"(.+?)[\s_-]*(\d+)", left)
    right_match = re.fullmatch(r"(.+?)[\s_-]*(\d+)", right)
    return bool(
        left_match and right_match
        and left_match.group(1).casefold() == right_match.group(1).casefold()
        and left_match.group(2) != right_match.group(2)
    )


def _candidate_rows(
    values: Iterable[str],
    canonical: str,
    counts: Counter[str],
    *,
    score: float,
    method: str,
) -> list[dict[str, Any]]:
    return [
        {
            "original_value": value,
            "frequency": int(counts[value]),
            "canonical_value": canonical,
            "similarity_score": round(float(score), 2),
            "affected_records": int(counts[value]),
            "mapping_method": method,
            "review_status": "pending",
        }
        for value in sorted(values, key=lambda item: (-counts[item], item.casefold(), item))
        if value != canonical
    ]


def _blocked_pairs(values: list[str], max_candidate_pairs: int, bucket_limit: int = 48) -> list[tuple[int, int]]:
    """Create bounded candidate pairs from shared character trigrams and short prefixes."""
    postings: dict[str, list[int]] = defaultdict(list)
    keys = [normalize_text(value, punctuation="space", remove_accents=True) for value in values]
    for index, key in enumerate(keys):
        compact = str(key)
        grams = {compact[position:position + 3] for position in range(max(0, len(compact) - 2))}
        if len(compact) < 3:
            grams.add(f"short:{compact[:1]}:{len(compact)}")
        for gram in grams:
            postings[gram].append(index)
    pairs: set[tuple[int, int]] = set()
    for gram in sorted(postings):
        members = postings[gram]
        # Deterministic frequency-order truncation bounds large/common-token buckets.
        members = members[:bucket_limit]
        for left_position, left in enumerate(members):
            for right in members[left_position + 1:left_position + 1 + 24]:
                pairs.add((left, right))
                if len(pairs) >= max_candidate_pairs:
                    return sorted(pairs)
    return sorted(pairs)


def suggest_category_mappings(
    series: pd.Series,
    *,
    column: str,
    similarity_threshold: float = 88.0,
    max_unique_values: int = 300,
    max_candidate_pairs: int = 20_000,
) -> dict[str, Any]:
    """Suggest formatting and fuzzy candidates without approving or applying any mapping."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series")
    if not 0 < float(similarity_threshold) <= 100:
        raise ValueError("similarity_threshold must be greater than 0 and at most 100")
    if max_unique_values < 1:
        raise ValueError("max_unique_values must be at least 1")
    if max_candidate_pairs < 1:
        raise ValueError("max_candidate_pairs must be at least 1")

    string_values = series[series.map(lambda value: isinstance(value, str))]
    counts: Counter[str] = Counter(string_values.tolist())
    ordered_values = sorted(counts, key=lambda value: (-counts[value], value.casefold(), value))
    considered = ordered_values[:max_unique_values]
    considered_set = set(considered)
    strong_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    mapped_sources: set[str] = set()
    punctuation_groups: set[frozenset[str]] = set()
    accent_groups: set[frozenset[str]] = set()

    def groups_by(key_function) -> list[list[str]]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for value in considered:
            grouped[str(key_function(value))].append(value)
        return [group for group in grouped.values() if len(group) > 1]

    for group in groups_by(lambda value: normalize_text(value)):
        canonical = _canonical_value(group, counts)
        rows = _candidate_rows(group, canonical, counts, score=100.0, method="unicode_case_whitespace")
        strong_rows.extend({"column": str(column), **row} for row in rows)
        mapped_sources.update(row["original_value"] for row in rows)

    for group in groups_by(lambda value: normalize_text(value, punctuation="space")):
        if len({normalize_text(value) for value in group}) < 2:
            continue
        canonical = _canonical_value(group, counts)
        group_key = frozenset(group)
        punctuation_groups.add(group_key)
        rows = _candidate_rows(group, canonical, counts, score=100.0, method="punctuation_format")
        for row in rows:
            if row["original_value"] not in mapped_sources:
                review_rows.append({"column": str(column), **row})
                mapped_sources.add(row["original_value"])

    for group in groups_by(lambda value: normalize_text(value, remove_accents=True)):
        if len({normalize_text(value) for value in group}) < 2:
            continue
        accent_groups.add(frozenset(group))
        canonical = _canonical_value(group, counts)
        rows = _candidate_rows(group, canonical, counts, score=100.0, method="accent_fold")
        for row in rows:
            if row["original_value"] not in mapped_sources:
                review_rows.append({"column": str(column), **row})
                mapped_sources.add(row["original_value"])

    pairs = _blocked_pairs(considered, max_candidate_pairs)
    best_fuzzy: dict[str, tuple[float, str]] = {}
    evaluated = 0
    for left_index, right_index in pairs:
        left, right = considered[left_index], considered[right_index]
        if normalize_text(left) == normalize_text(right):
            continue
        if any(left in group and right in group for group in punctuation_groups | accent_groups):
            continue
        left_key = str(normalize_text(left, punctuation="space", remove_accents=True))
        right_key = str(normalize_text(right, punctuation="space", remove_accents=True))
        if _same_numeric_suffix_family(left_key, right_key):
            continue
        evaluated += 1
        score = difflib.SequenceMatcher(None, left_key, right_key, autojunk=False).ratio() * 100
        if score < similarity_threshold:
            continue
        canonical = _canonical_value([left, right], counts)
        source = right if canonical == left else left
        if source in mapped_sources or source == canonical:
            continue
        previous = best_fuzzy.get(source)
        candidate = (score, canonical)
        if previous is None or score > previous[0] or (
            score == previous[0]
            and (-counts[canonical], canonical.casefold(), canonical)
            < (-counts[previous[1]], previous[1].casefold(), previous[1])
        ):
            best_fuzzy[source] = candidate
    for source, (score, canonical) in best_fuzzy.items():
        review_rows.extend({"column": str(column), **row} for row in _candidate_rows([source], canonical, counts, score=score, method="fuzzy"))
        mapped_sources.add(source)

    strong_rows.sort(key=lambda row: (-row["frequency"], row["original_value"].casefold(), row["original_value"]))
    review_rows.sort(key=lambda row: (-row["similarity_score"], -row["frequency"], row["original_value"].casefold(), row["original_value"]))
    candidate_canonical_values = {row["canonical_value"] for row in strong_rows + review_rows}
    candidate_values = mapped_sources | candidate_canonical_values
    unmatched_considered = [
        {"original_value": value, "frequency": int(counts[value]), "review_status": "unmatched"}
        for value in considered if value not in candidate_values
    ]
    unmatched_considered.sort(key=lambda row: (-row["frequency"], row["original_value"].casefold(), row["original_value"]))
    outside_candidate_count = max(0, len(ordered_values) - len(considered))
    unmatched_unique_count = len(unmatched_considered) + outside_candidate_count

    non_string_count = int(series.notna().sum() - len(string_values))
    return {
        "column": str(column),
        "strong_candidates": strong_rows,
        "needs_review": review_rows,
        "unmatched_values": unmatched_considered[:100],
        "unmatched_unique_count": unmatched_unique_count,
        "unmatched_values_truncated": unmatched_unique_count > min(100, len(unmatched_considered)),
        "candidate_source_values": sorted(mapped_sources),
        "candidate_canonical_values": sorted(candidate_canonical_values),
        "unique_count": len(counts) + len({repr(value) for value in series.dropna() if not isinstance(value, str)}),
        "string_unique_count": len(counts),
        "considered_unique_count": len(considered),
        "truncated": len(ordered_values) > max_unique_values,
        "non_string_value_count": non_string_count,
        "similarity_threshold": float(similarity_threshold),
        "candidate_pairs_evaluated": evaluated,
        "max_candidate_pairs": int(max_candidate_pairs),
    }


def apply_approved_mappings(series: pd.Series, mappings: list[dict[str, Any]]) -> pd.Series:
    """Apply only explicit approved exact string mappings; preserve nulls and unknowns."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series")
    approved = [item for item in mappings if item.get("approval_status") == "approved"]
    if not approved:
        raise ValueError("At least one approved mapping is required")
    mapping: dict[str, str] = {}
    for item in approved:
        source, canonical = item.get("original_value"), item.get("canonical_value")
        if not isinstance(source, str) or not isinstance(canonical, str):
            raise ValueError("Approved mapping values must be strings")
        if source in mapping and mapping[source] != canonical:
            raise ValueError(f"Conflicting approved mappings for {source!r}")
        mapping[source] = canonical
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.astype(object).replace(mapping)
    return series.replace(mapping)


def validate_mapping_dictionary(payload: Any) -> dict[str, Any]:
    """Validate a portable mapping dictionary without executing or trusting embedded code."""
    if not isinstance(payload, dict) or payload.get("format_version") != MAPPING_FORMAT_VERSION:
        raise ValueError(f"format_version must be {MAPPING_FORMAT_VERSION}")
    domain = payload.get("domain")
    if domain is not None and (not isinstance(domain, str) or not domain.strip()):
        raise ValueError("domain must be a non-empty string when provided")
    mappings = payload.get("mappings")
    if not isinstance(mappings, list):
        raise ValueError("mappings must be a list")
    clean: list[dict[str, str]] = []
    seen: dict[tuple[str, str], str] = {}
    for index, item in enumerate(mappings):
        if not isinstance(item, dict):
            raise ValueError(f"mapping at index {index} must be an object")
        missing_fields = [field for field in MAPPING_FIELDS if field not in item]
        if missing_fields:
            raise ValueError(f"mapping at index {index} is missing fields: {', '.join(missing_fields)}")
        column, source, canonical, method, approval = (item[field] for field in MAPPING_FIELDS)
        if not all(isinstance(value, str) for value in (column, source, canonical, method, approval)):
            raise ValueError(f"mapping at index {index} fields must be strings")
        if not column.strip() or not canonical.strip() or not method.strip():
            raise ValueError(f"mapping at index {index} requires non-empty column, canonical value, and method")
        if approval not in VALID_APPROVAL_STATES:
            raise ValueError(f"mapping at index {index} has invalid approval_status")
        key = (column, source)
        if key in seen and seen[key] != canonical:
            raise ValueError(f"conflicting mappings for column {column!r} and source {source!r}")
        seen[key] = canonical
        clean.append({
            "column": column,
            "original_value": source,
            "canonical_value": canonical,
            "mapping_method": method,
            "approval_status": approval,
        })
    result = {"format_version": MAPPING_FORMAT_VERSION, "mappings": clean}
    if domain is not None:
        result["domain"] = domain.strip()
    return result


def export_mapping_dictionary(mappings: list[dict[str, Any]], *, domain: str | None = None) -> dict[str, Any]:
    """Export only approved mapping rules in the versioned JSON shape."""
    approved = [item for item in mappings if item.get("approval_status") == "approved"]
    return validate_mapping_dictionary({"format_version": MAPPING_FORMAT_VERSION, "mappings": approved, "domain": domain} if domain is not None else {"format_version": MAPPING_FORMAT_VERSION, "mappings": approved})


def parse_mapping_json(contents: str | bytes) -> dict[str, Any]:
    try:
        payload = json.loads(contents)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid mapping JSON: {error}") from error
    return validate_mapping_dictionary(payload)


def export_mapping_csv(mappings: list[dict[str, Any]], *, domain: str | None = None) -> str:
    payload = export_mapping_dictionary(mappings, domain=domain)
    buffer = io.StringIO(newline="")
    fieldnames = MAPPING_CSV_FIELDS if domain is not None else MAPPING_FIELDS
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows({**item, **({"domain": domain} if domain is not None else {})} for item in payload["mappings"])
    return buffer.getvalue()


def parse_mapping_csv(contents: str | bytes) -> dict[str, Any]:
    if isinstance(contents, bytes):
        try:
            contents = contents.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("Mapping CSV must use UTF-8 encoding") from error
    try:
        reader = csv.DictReader(io.StringIO(contents))
        if reader.fieldnames is None or not set(MAPPING_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"CSV must include columns: {', '.join(MAPPING_FIELDS)}")
        mappings = list(reader)
    except csv.Error as error:
        raise ValueError(f"Invalid mapping CSV: {error}") from error
    domains = {item.pop("domain", "").strip() for item in mappings if item.get("domain", "").strip()}
    if len(domains) > 1:
        raise ValueError("CSV mappings must use one dictionary domain")
    payload = {"format_version": MAPPING_FORMAT_VERSION, "mappings": mappings}
    if domains:
        payload["domain"] = next(iter(domains))
    return validate_mapping_dictionary(payload)
