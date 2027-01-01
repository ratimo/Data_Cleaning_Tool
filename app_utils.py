import json
from contextlib import nullcontext
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from profiling import profile_dataset


def dataset_frames(state: Any) -> tuple[pd.DataFrame | None, pd.DataFrame | None, list[dict[str, Any]]]:
    original = state.get("original_df", state.get("source_df"))
    working = state.get("df", original)
    history = state.get("transformation_history", [])
    return (
        original if isinstance(original, pd.DataFrame) else None,
        working if isinstance(working, pd.DataFrame) else None,
        history,
    )


def profiles_for_state(state: Any, show_spinner: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    original, working, _ = dataset_frames(state)
    if original is None or working is None:
        raise ValueError("No dataset is loaded")
    if "profile_original" not in state:
        context = st.spinner("Lasketaan alkuperäisen aineiston profiilia…") if show_spinner else nullcontext()
        with context:
            state["profile_original"] = profile_dataset(original)
    original_profile = state["profile_original"]
    if state.get("active_matches_original", working is original):
        state["profile_working"] = original_profile
        state["profile_working_revision"] = state.get("dataset_revision", 0)
        return original_profile, original_profile
    revision = state.get("dataset_revision", 0)
    if state.get("profile_working_revision") != revision or "profile_working" not in state:
        context = st.spinner("Päivitetään käsitellyn aineiston profiilia…") if show_spinner else nullcontext()
        with context:
            state["profile_working"] = profile_dataset(working)
        state["profile_working_revision"] = revision
    return original_profile, state["profile_working"]


def json_safe(value: Any) -> Any:
    """Convert numpy/pandas values and non-finite floats to portable JSON values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if np.isnan(number):
            return None
        if np.isposinf(number):
            return "Infinity"
        if np.isneginf(number):
            return "-Infinity"
        return number
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.DataFrame):
        return json_safe(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return json_safe(value.to_dict())
    return value


def export_json(payload: Any) -> str:
    return json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False, default=str)
