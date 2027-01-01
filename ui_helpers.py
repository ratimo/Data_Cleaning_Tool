import pandas as pd
import streamlit as st
from typing import Any

from app_utils import export_json
from comparison_engine import append_transformation, apply_transformation_to_state
from data_utils import calculate_quality_metrics


def dataset_context():
    original = st.session_state.get("original_df", st.session_state.get("source_df"))
    working = st.session_state.get("df", original)
    history = st.session_state.get("transformation_history", [])
    if not isinstance(original, pd.DataFrame) or not isinstance(working, pd.DataFrame):
        return None, None, history
    return original, working, history


def _summary(frame: pd.DataFrame) -> dict[str, int | float]:
    metrics = calculate_quality_metrics(frame)
    return {
        "rows": int(metrics["rows"]),
        "columns": int(metrics["columns"]),
        "missing_values": int(metrics["missing_values"]),
        "missing_percent": round(float(metrics["missing_percent"]), 3),
        "duplicate_rows": int(metrics["duplicate_rows"]),
        "memory_bytes": int(frame.memory_usage(index=True, deep=True).sum()),
    }


def create_preview(preview_key: str, spec: dict, before: pd.DataFrame) -> None:
    original = st.session_state.get("original_df", st.session_state.get("source_df"))
    history = st.session_state.get("transformation_history", [])
    if not isinstance(original, pd.DataFrame):
        st.error("Alkuperäistä aineistoa ei löydy istunnosta.")
        return
    try:
        with st.spinner("Lasketaan muunnoksen vaikutusta koko aineistoon…"):
            preview, updated_history = append_transformation(
                original,
                history,
                spec["type"],
                spec.get("columns", []),
                spec.get("parameters", {}),
            )
    except (KeyError, TypeError, ValueError) as error:
        st.session_state.pop(preview_key, None)
        st.error(f"Esikatselua ei voitu laskea: {error}")
        return
    st.session_state[preview_key] = {
        "spec": spec,
        "revision": st.session_state.get("dataset_revision", 0),
        "before_head": before.head(30).copy(deep=True),
        "after_head": preview.head(30).copy(deep=True),
        "before": _summary(before),
        "after": _summary(preview),
        "step": updated_history[-1],
    }


def render_pending_preview(preview_key: str, spec: dict, apply_label: str = "Vahvista ja ota muutos käyttöön") -> None:
    pending = st.session_state.get(preview_key)
    current_revision = st.session_state.get("dataset_revision", 0)
    if not pending:
        return
    if pending.get("spec") != spec or pending.get("revision") != current_revision:
        st.session_state.pop(preview_key, None)
        return

    st.subheader("Esikatselu · ENNEN / JÄLKEEN")
    if spec["type"] in {"drop_rows_missing", "drop_columns_missing", "outlier_remove_positions", "drop_duplicates"}:
        st.warning("Tämä muutos poistaa rivejä tai sarakkeita. Tarkista rivimäärä ja sisältö ennen vahvistusta.")
    before, after = pending["before"], pending["after"]
    metrics = st.columns(4)
    metrics[0].metric("Rivejä jälkeen", after["rows"], f"{after['rows'] - before['rows']:+}")
    metrics[1].metric("Sarakkeita jälkeen", after["columns"], f"{after['columns'] - before['columns']:+}")
    metrics[2].metric("Puuttuvia soluja", after["missing_values"], f"{after['missing_values'] - before['missing_values']:+}")
    metrics[3].metric("Duplikaattirivejä", after["duplicate_rows"], f"{after['duplicate_rows'] - before['duplicate_rows']:+}")
    left, right = st.columns(2)
    with left:
        st.markdown("**ENNEN · aktiivinen aineisto**")
        st.dataframe(pending["before_head"], width="stretch", hide_index=True)
    with right:
        st.markdown("**JÄLKEEN · muunnoksen esikatselu**")
        st.dataframe(pending["after_head"], width="stretch", hide_index=True)
    st.caption(
        f"Esikatselu koskee koko dataa: {before['rows']:,} → {after['rows']:,} riviä. "
        "Taulukoissa näytetään enintään 30 riviä."
    )
    with st.expander("Tähän historiaan tallentuva muunnos"):
        st.code(export_json(pending["step"]), language="json")
    if st.button(apply_label, type="primary", key=f"apply_{preview_key}"):
        with st.spinner("Sovelletaan muunnos ja päivitetään historiaa…"):
            apply_transformation_to_state(
                st.session_state,
                spec["type"],
                spec.get("columns", []),
                spec.get("parameters", {}),
            )
        st.rerun()


def column_has_scale(history: list[dict[str, Any]], column: str) -> bool:
    scaled = False
    for step in history:
        if column not in step.get("target_columns", []):
            continue
        if step.get("type") in {"scale", "standardize", "normalize"}:
            scaled = True
        elif step.get("type") == "reset_columns":
            scaled = False
    return scaled


def history_table(history: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Järjestys": step.get("order"),
            "Muunnos": step.get("type"),
            "Kohdesarakkeet": ", ".join(map(str, step.get("target_columns", []))) or "Kaikki / rivit",
            "Parametrit": export_json(step.get("parameters", {})),
            "Vaikutetut rivit": step.get("affected_rows", 0),
            "Vaikutetut sarakkeet": step.get("affected_columns", 0),
            "Muuttuneet solut": step.get("affected_values", 0),
        }
        for step in history
    ])
