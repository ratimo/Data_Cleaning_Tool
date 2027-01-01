from io import BytesIO

import pandas as pd
import streamlit as st

from app_utils import export_json, profiles_for_state
from profiling import quality_score
from sidebar_utils import show_sidebar_info
from ui_helpers import dataset_context
from metric_explanations import render_metric_explanation_panel

show_sidebar_info()
st.title("Vienti ja raportit")
st.caption("Viedyt rivit vastaavat aina oikeanpuoleista, aktiivista käsiteltyä aineistoa.")

original, working, history = dataset_context()
if working is None:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()

revision = st.session_state.get("dataset_revision", 0)
if st.session_state.get("export_revision") != revision:
    for key in ("export_csv_bytes", "export_excel_bytes"):
        st.session_state.pop(key, None)
    st.session_state["export_revision"] = revision

weight = st.slider("Laatupisteytyksen täydellisyyden paino", 0.0, 1.0, 0.7, 0.05, key="export_score_weight")
original_score = quality_score(original, weight)
working_score = quality_score(working, weight)
original_profile, working_profile = profiles_for_state(st.session_state)
render_metric_explanation_panel(
    ["rows", "columns", "missing_count", "missing_percent", "duplicate_rows", "memory_bytes", "quality_score"],
    key_prefix="export",
    values={"quality_score": working_score["score"], "duplicate_rows": working_profile["overview"]["duplicate_rows"],
            "missing_count": working_profile["overview"]["missing_values"],
            "missing_percent": working_profile["overview"]["missing_percent"]},
)

before, after = st.columns(2)
with before:
    st.markdown("### ENNEN · alkuperäinen")
    st.metric("Rivit × sarakkeet", f"{len(original):,} × {len(original.columns):,}".replace(",", " "))
    st.metric("Laatupisteet", "—" if original_score["score"] is None else f"{original_score['score']:.2f} / 100")
    st.dataframe(original.head(30), width="stretch", hide_index=True)
with after:
    st.markdown("### JÄLKEEN · vietävä aineisto")
    score_delta = None if original_score["score"] is None or working_score["score"] is None else working_score["score"] - original_score["score"]
    st.metric("Rivit × sarakkeet", f"{len(working):,} × {len(working.columns):,}".replace(",", " "), f"{len(working) - len(original):+} riviä")
    st.metric("Laatupisteet", "—" if working_score["score"] is None else f"{working_score['score']:.2f} / 100", None if score_delta is None else f"{score_delta:+.2f} pistettä")
    st.dataframe(working.head(30), width="stretch", hide_index=True)

st.subheader("Siivottu aineisto")
output_name = st.text_input("Tiedostonimi ilman päätettä", "data_prepared")
file_stem = output_name.strip().replace("/", "_").replace("\\", "_") or "data_prepared"
exports = st.columns(2)
with exports[0]:
    if st.button("Valmistele CSV-vienti", key="prepare_csv_export"):
        with st.spinner("Muodostetaan CSV koko käsitellystä aineistosta…"):
            st.session_state["export_csv_bytes"] = working.to_csv(index=False).encode("utf-8-sig")
    csv_bytes = st.session_state.get("export_csv_bytes")
    st.download_button(
        "Lataa siivottu CSV",
        csv_bytes or b"",
        f"{file_stem}.csv",
        "text/csv",
        disabled=csv_bytes is None,
        width="stretch",
    )
with exports[1]:
    excel_supported = len(working) <= 1_048_576 and len(working.columns) <= 16_384
    if not excel_supported:
        st.warning("Excelin riviraja (1 048 576) tai sarakeraja (16 384) ylittyy; vie aineisto CSV-muodossa.")
    elif st.button("Valmistele Excel-vienti", key="prepare_excel_export"):
        try:
            with st.spinner("Muodostetaan Excel-työkirjaa…"):
                buffer = BytesIO()
                with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                    working.to_excel(writer, index=False, sheet_name="Data")
                st.session_state["export_excel_bytes"] = buffer.getvalue()
        except (ValueError, OverflowError) as error:
            st.session_state.pop("export_excel_bytes", None)
            st.error(f"Excel-vienti ei onnistunut: {error}")
    excel_bytes = st.session_state.get("export_excel_bytes") if excel_supported else None
    st.download_button(
        "Lataa siivottu Excel",
        excel_bytes or b"",
        f"{file_stem}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        disabled=excel_bytes is None,
        width="stretch",
    )
st.caption(f"CSV/Excel sisältää tällä hetkellä näytetyn käsitellyn version: {len(working):,} riviä ja {len(working.columns)} saraketta.".replace(",", " "))

st.subheader("Laaturaportti")
report = {
    "filename": st.session_state.get("uploaded_filename"),
    "score_model": {"completeness_weight": weight, "uniqueness_weight": 1 - weight},
    "original": {"quality_score": original_score, "profile": original_profile},
    "working": {"quality_score": working_score, "profile": working_profile},
    "score_note": working_score["methodology"],
}
st.download_button("Lataa Before/After-laaturaportti (JSON)", export_json(report), "data_quality_report.json", "application/json")

st.subheader("Muunnoshistoria ja esikäsittelyasetukset")
if history:
    st.dataframe(pd.DataFrame([
        {
            "Järjestys": step["order"],
            "Toiminto": step["type"],
            "Kohteet": ", ".join(map(str, step.get("target_columns", []))) or "Kaikki / rivit",
            "Parametrit": export_json(step.get("parameters", {})),
            "Vaikutetut rivit": step.get("affected_rows", 0),
            "Vaikutetut sarakkeet": step.get("affected_columns", 0),
            "Muuttuneet solut": step.get("affected_values", 0),
        }
        for step in history
    ]), width="stretch", hide_index=True)
else:
    st.info("Muunnoshistoria on tyhjä; vietävä aineisto vastaa alkuperäistä.")
config = {
    "format_version": 1,
    "source_filename": st.session_state.get("uploaded_filename"),
    "source_fingerprint_sha256": st.session_state.get("upload_fingerprint"),
    "transformations": history,
    "note": "Reproducing this sequence requires the same source file. Stored parameters make fitted scaling and outlier limits deterministic.",
}
st.download_button("Lataa muunnoshistoria ja asetukset (JSON)", export_json(config), "preprocessing_config.json", "application/json")
