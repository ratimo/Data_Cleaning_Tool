import hashlib
import json
import re

import pandas as pd
import streamlit as st

from comparison_engine import reset_transformations_in_state, undo_transformation_in_state
from data_utils import load_dataframe
from harmonization import FORMAT_MODES
from metric_explanations import render_metric_explanation_panel
from preprocessing_pipelines import (
    PipelineExecutionError,
    PipelineValidationError,
    create_pipeline,
    export_pipeline_json,
    fit_pipeline,
    import_pipeline_json,
    pipeline_from_history,
    transform_pipeline,
)
from sidebar_utils import show_sidebar_info
from ui_helpers import create_preview, dataset_context, history_table, render_pending_preview


OPERATION_LABELS = {
    "Keskiarvoimputointi": "impute_mean",
    "Mediaani-imputointi": "impute_median",
    "Yleisimmän arvon imputointi": "impute_mode",
    "Täytä vakioarvolla": "fill_constant",
    "Täydennä edellinen arvo": "forward_fill",
    "Täydennä seuraava arvo": "backward_fill",
    "Poista rivit puuttuvista arvoista": "drop_rows_missing",
    "Poista sarakkeet, joissa on puuttuvia arvoja koulutusaineistossa": "drop_columns_missing",
    "Poista duplikaattirivit": "drop_duplicates",
    "Tekstimuotoilu": "text_format",
    "Hyväksytty kategoriamapping": "harmonize",
    "Standardointi (Z-pisteytys)": "standardize",
    "MinMax-normalisointi": "normalize",
    "Robust-skaalaus": "robust_scale",
    "MaxAbs-skaalaus": "maxabs_scale",
    "Outlier-arvojen rajaaminen": "outlier_cap",
    "Tietotyypin muunnos": "cast",
    "One-hot-koodaus": "one_hot",
}


def _load_uploaded_frame(file, state_prefix: str):
    if file is None:
        st.session_state.pop(f"{state_prefix}_frame", None)
        st.session_state.pop(f"{state_prefix}_fingerprint", None)
        return None
    contents = file.getvalue()
    fingerprint = hashlib.sha256(contents).hexdigest()
    if fingerprint != st.session_state.get(f"{state_prefix}_fingerprint"):
        try:
            frame = load_dataframe(file.name, contents)
        except (ValueError, OSError, UnicodeDecodeError) as error:
            st.error(f"Tiedoston lukeminen epäonnistui: {error}")
            return None
        st.session_state[f"{state_prefix}_frame"] = frame
        st.session_state[f"{state_prefix}_fingerprint"] = fingerprint
    return st.session_state.get(f"{state_prefix}_frame")


def _pipeline_targets(pipeline: dict) -> list[str]:
    return list(dict.fromkeys(column for operation in pipeline["operations"] for column in operation["target_columns"]))


def _current_harmonization_mappings(history: list[dict], columns: list[str]) -> list[dict]:
    return [
        mapping
        for step in history if step.get("type") == "harmonize"
        for mapping in step.get("parameters", {}).get("mappings", [])
        if mapping.get("column") in columns and mapping.get("approval_status") == "approved"
    ]


show_sidebar_info()
st.title("Uudelleenkäytettävät ML-esikäsittelyputket")
st.caption("Tallenna turvallinen JSON-määritys, sovita oppivat parametrit vain koulutusdataan ja muunna holdout-/ennustedata samoilla parametreilla.")
render_metric_explanation_panel(
    ["fit_transform", "imputation", "standardization", "normalization", "harmonization", "train_test_consistency"],
    key_prefix="pipelines",
)
original, current, history = dataset_context()
if current is None:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()

st.error(
    "Älä sovita imputointiarvoja, skaalausta, outlier-rajoja tai kategorioita koko aineistoon ennen train/test-jakoa. "
    "Tee jako ensin ja sovita putki vain koulutusosaan. Tällä sivulla ei tehdä automaattista jakoa. "
    "Exploratory cleaning -historia ei ole sama asia kuin ML-safe preprocessing."
)
st.caption("Putket ovat versionoituja JSON-kuvauksia; tiedostoja ei ladata ulkoiseen palveluun eikä tuotuja pickle-/Python-kooditiedostoja suoriteta.")

st.subheader("Rakenna putken määritys")
if "pipeline_builder_operations" not in st.session_state:
    st.session_state["pipeline_builder_operations"] = []

with st.expander("Tuo versionoitu pipeline JSON"):
    pipeline_file = st.file_uploader("Pipeline definition", type=["json"], key="pipeline_json_upload")
    imported_pipeline = None
    if pipeline_file is not None:
        try:
            imported_pipeline = import_pipeline_json(pipeline_file.getvalue())
        except PipelineValidationError as error:
            st.error(f"Pipeline ei kelpaa: {error}")
        else:
            st.json(imported_pipeline)
            st.caption("Tarkista versio, skeema ja operaatiot. Tuonti ei vielä sovita tai suorita putkea.")
            if st.button("Lataa pipeline tarkasteluun", key="pipeline_import_activate"):
                if imported_pipeline["fit_state"] == "fitted":
                    st.session_state["fitted_pipeline"] = imported_pipeline
                    st.session_state["pipeline_builder_operations"] = [
                        {key: value for key, value in operation.items() if key != "fitted_parameters"}
                        for operation in imported_pipeline["operations"]
                    ]
                else:
                    st.session_state["pipeline_builder_operations"] = [
                        {key: value for key, value in operation.items() if key != "fitted_parameters"}
                        for operation in imported_pipeline["operations"]
                    ]
                    st.session_state.pop("fitted_pipeline", None)
                st.session_state["pipeline_name"] = imported_pipeline["name"]
                st.session_state["pipeline_schema_policy_label"] = (
                    "Säilytä ja raportoi" if imported_pipeline["schema_policy"] == "preserve_unexpected"
                    else "Hylkää yhteensopimaton syöte"
                )
                st.rerun()

st.text_input("Pipeline name", value=st.session_state.get("pipeline_name", "dataset-preprocessing"), key="pipeline_name")
schema_policy = st.selectbox(
    "Odottamattomien sarakkeiden toiminta",
    ["Säilytä ja raportoi", "Hylkää yhteensopimaton syöte"],
    key="pipeline_schema_policy_label",
)
unexpected_policy = "preserve_unexpected" if schema_policy == "Säilytä ja raportoi" else "reject_unexpected"

all_columns = [str(column) for column in current.columns if isinstance(column, str)]
numeric_columns = [
    str(column) for column in current.columns
    if isinstance(column, str)
    and pd.api.types.is_numeric_dtype(current[column])
    and not pd.api.types.is_bool_dtype(current[column])
]
categorical_columns = [
    str(column) for column in current.columns
    if isinstance(column, str)
    and (pd.api.types.is_object_dtype(current[column]) or pd.api.types.is_string_dtype(current[column]) or isinstance(current[column].dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(current[column]))
]
operation_label = st.selectbox("Lisättävä operaatio", list(OPERATION_LABELS), key="pipeline_add_operation")
operation_type = OPERATION_LABELS[operation_label]
if operation_type in {"standardize", "normalize", "robust_scale", "maxabs_scale", "outlier_cap", "impute_mean", "impute_median"}:
    target_options = numeric_columns
elif operation_type == "one_hot":
    target_options = categorical_columns
elif operation_type == "harmonize":
    target_options = sorted({
        mapping.get("column") for step in history if step.get("type") == "harmonize"
        for mapping in step.get("parameters", {}).get("mappings", [])
        if mapping.get("approval_status") == "approved" and mapping.get("column") in all_columns
    })
else:
    target_options = all_columns
if operation_type == "drop_duplicates":
    selected_targets = []
    st.caption("Duplikaattien poisto tarkastelee koko riviä.")
else:
    selected_targets = st.multiselect("Kohdesarakkeet", target_options, key="pipeline_target_columns")

parameters = {}
if operation_type == "fill_constant":
    parameters["value"] = st.text_input("Täyttöarvo (tekstimuoto; tarvittaessa käytä erillistä cast-operaatiota)", key="pipeline_fill_value")
elif operation_type == "normalize":
    range_columns = st.columns(2)
    lower = range_columns[0].number_input("MinMax-alaraja", value=0.0, key="pipeline_norm_lower")
    upper = range_columns[1].number_input("MinMax-yläraja", value=1.0, key="pipeline_norm_upper")
    parameters["range"] = [lower, upper]
elif operation_type == "outlier_cap":
    parameters["method"] = st.selectbox("Rajaustapa", ["iqr", "zscore"], key="pipeline_outlier_method")
    parameters["threshold"] = st.number_input("Rajaustarkkuus", min_value=0.01, value=1.5, step=0.25, key="pipeline_outlier_threshold")
elif operation_type == "text_format":
    format_labels = {description: mode for mode, description in FORMAT_MODES.items()}
    selected_description = st.selectbox("Deterministinen muotoilu", list(format_labels), key="pipeline_text_format_mode")
    parameters["mode"] = format_labels[selected_description]
elif operation_type == "harmonize":
    parameters["mappings"] = _current_harmonization_mappings(history, selected_targets)
    parameters["unknown_policy"] = st.selectbox("Tuntemattomien kategorioiden käsittely", ["preserve", "error"], key="pipeline_harmonize_unknown")
    if not parameters["mappings"]:
        st.info("Hyväksy mapping-säännöt ensin Harmonisaatiostudiossa.")
elif operation_type == "cast":
    parameters["dtype"] = st.selectbox("Kohdetietotyyppi", ["string", "integer", "float", "boolean", "datetime"], key="pipeline_cast_dtype")
elif operation_type == "one_hot":
    parameters["unknown_policy"] = st.selectbox("Tuntemattomat kategoriat", ["error", "ignore"], key="pipeline_onehot_unknown")
    parameters["drop_original"] = st.checkbox("Poista alkuperäinen sarake", value=True, key="pipeline_onehot_drop_original")
    parameters["max_categories"] = st.number_input("Suurin sallittu luokkien määrä per sarake", min_value=1, max_value=5000, value=200, key="pipeline_onehot_max_categories")
    st.caption("Raja ehkäisee valtavan one-hot-matriisin. Suurille kardinaliteeteille tarvitaan usein muu encoder.")
elif operation_type == "drop_duplicates":
    parameters["keep"] = st.selectbox("Säilytä", ["first", "last", False], key="pipeline_duplicates_keep")
elif operation_type == "backward_fill":
    st.warning("Backward fill käyttää myöhempää riviä aiemman täyttöön; aikasarjaennusteissa tämä voi vuotaa tulevaisuustietoa.")

if st.button("Lisää vaihe putkeen", key="pipeline_add_step"):
    if operation_type != "drop_duplicates" and not selected_targets:
        st.warning("Valitse vähintään yksi kohdesarake.")
    else:
        step = {"type": operation_type, "target_columns": selected_targets, "parameters": parameters}
        try:
            candidate = create_pipeline(
                st.session_state["pipeline_name"],
                [*st.session_state["pipeline_builder_operations"], step],
                unexpected_columns=unexpected_policy,
            )
        except PipelineValidationError as error:
            st.error(f"Vaihetta ei lisätty: {error}")
        else:
            st.session_state["pipeline_builder_operations"] = [
                {key: value for key, value in operation.items() if key != "fitted_parameters"}
                for operation in candidate["operations"]
            ]
            st.session_state.pop("fitted_pipeline", None)
            st.rerun()

history_columns = st.columns([2, 1])
with history_columns[0]:
    if st.button("Rakenna resepti nykyisestä muunnoshistoriasta", disabled=not history, key="pipeline_from_history"):
        try:
            converted = pipeline_from_history(
                history,
                name=st.session_state["pipeline_name"],
                unexpected_columns=unexpected_policy,
            )
        except PipelineValidationError as error:
            st.error(f"Historiaa ei voi muuntaa uudelleenkäytettäväksi pipeline-reseptiksi: {error}")
        else:
            st.session_state["pipeline_builder_operations"] = converted["operations"]
            st.session_state.pop("fitted_pipeline", None)
            st.rerun()
with history_columns[1]:
    operation_count = len(st.session_state["pipeline_builder_operations"])
    if st.button("Poista viimeinen pipeline-vaihe", disabled=operation_count == 0, key="pipeline_remove_step"):
        st.session_state["pipeline_builder_operations"] = st.session_state["pipeline_builder_operations"][:-1]
        st.session_state.pop("fitted_pipeline", None)
        st.rerun()

builder_operations = st.session_state["pipeline_builder_operations"]
try:
    pipeline_config = create_pipeline(
        st.session_state["pipeline_name"], builder_operations, unexpected_columns=unexpected_policy
    )
except PipelineValidationError as error:
    pipeline_config = None
    st.error(f"Pipeline-määrityksen validointi epäonnistui: {error}")
if builder_operations:
    st.dataframe(pd.DataFrame([
        {"Järjestys": index, "Operaatio": operation["type"], "Kohdesarakkeet": ", ".join(operation["target_columns"]) or "Kaikki rivit", "Parametrit": json.dumps(operation["parameters"], ensure_ascii=False)}
        for index, operation in enumerate(builder_operations, start=1)
    ]), width="stretch", hide_index=True)
else:
    st.info("Lisää vähintään yksi vaihe tai tuo JSON-määritys.")

if pipeline_config is not None:
    st.download_button(
        "Vie pipeline-määritys JSON-muodossa",
        export_pipeline_json(pipeline_config),
        f"{re.sub(r'[^A-Za-z0-9_-]+', '_', pipeline_config['name'])}.json",
        "application/json",
        key="pipeline_export_config",
    )

st.subheader("Fit · opi parametrit vain koulutusdatasta")
source_options = ["Valitse koulutusdatan lähde", "Alkuperäinen aineisto (valitsen sen koulutusdataksi)", "Lataa erillinen koulutusaineisto"]
training_source = st.selectbox("Koulutusaineiston lähde", source_options, key="pipeline_training_source")
training_frame = None
if training_source == "Alkuperäinen aineisto (valitsen sen koulutusdataksi)":
    training_frame = original
    st.warning("Alkuperäisen aineiston valinta ei tee siitä koulutusjakoa. Käytä tätä vain, jos olet jo erottanut koulutusdatan ennen lataamista.")
elif training_source == "Lataa erillinen koulutusaineisto":
    training_file = st.file_uploader("Koulutusdata (CSV/XLSX)", type=["csv", "xlsx"], key="pipeline_training_upload")
    training_frame = _load_uploaded_frame(training_file, "pipeline_training")
training_fingerprint = (
    st.session_state.get("pipeline_training_fingerprint")
    if training_source == "Lataa erillinen koulutusaineisto"
    else st.session_state.get("upload_fingerprint", "original-dataset")
)
config_signature = export_pipeline_json(pipeline_config) if pipeline_config is not None else "invalid-config"
fit_signature = hashlib.sha256(
    f"{training_source}:{training_fingerprint}:{config_signature}".encode("utf-8")
).hexdigest()
if st.session_state.get("pipeline_fit_signature") != fit_signature:
    st.session_state["pipeline_fit_ack"] = False
    st.session_state["pipeline_fit_signature"] = fit_signature
fit_acknowledged = st.checkbox(
    "Vahvistan, että valittu data on koulutusosa; validointi-/testidataa ei käytetä sovitukseen.",
    key="pipeline_fit_ack",
)
if st.button("Fit putki koulutusdatalla", type="primary", disabled=not (pipeline_config and training_frame is not None and fit_acknowledged), key="pipeline_fit"):
    try:
        fitted = fit_pipeline(pipeline_config, training_frame)
    except PipelineValidationError as error:
        st.error(f"Fit epäonnistui: {error}")
    else:
        st.session_state["fitted_pipeline"] = fitted
        st.session_state.pop("pipeline_transformed_output", None)
        st.rerun()

fitted_pipeline = st.session_state.get("fitted_pipeline")
if fitted_pipeline and fitted_pipeline.get("fit_state") == "fitted":
    st.success(f"Pipeline '{fitted_pipeline['name']}' on sovitettu. Transform-vaihe käyttää tallennettuja parametreja eikä sovita niitä uudelleen.")
    st.dataframe(pd.DataFrame([
        {"Järjestys": index, "Operaatio": operation["type"], "Kohteet": ", ".join(operation["target_columns"]), "Fitted parameters": json.dumps(operation["fitted_parameters"], ensure_ascii=False)}
        for index, operation in enumerate(fitted_pipeline["operations"], start=1)
    ]), width="stretch", hide_index=True)
    filename = f"{re.sub(r'[^A-Za-z0-9_-]+', '_', fitted_pipeline['name'])}_fitted.json"
    st.download_button("Vie fitted pipeline JSON-muodossa", export_pipeline_json(fitted_pipeline), filename, "application/json", key="pipeline_export_fitted")

    st.subheader("Transform · käytä samoja parametreja holdout-/ennustedataan")
    transform_file = st.file_uploader("Transformattava uusi data (CSV/XLSX)", type=["csv", "xlsx"], key="pipeline_transform_upload")
    transform_frame = _load_uploaded_frame(transform_file, "pipeline_transform_input")
    if transform_file is None:
        st.session_state.pop("pipeline_transformed_output", None)
    if transform_frame is not None:
        if st.button("Transformoi uusi dataset (ei refit)", key="pipeline_transform_new"):
            try:
                transformed, report = transform_pipeline(fitted_pipeline, transform_frame)
            except (PipelineValidationError, PipelineExecutionError) as error:
                st.error(f"Transform epäonnistui; vaihetta ei ohitettu: {error}")
                st.session_state.pop("pipeline_transformed_output", None)
            else:
                st.session_state["pipeline_transformed_output"] = {
                    "fingerprint": st.session_state.get("pipeline_transform_input_fingerprint"),
                    "frame": transformed,
                    "report": report,
                }
    output = st.session_state.get("pipeline_transformed_output")
    if output and transform_frame is not None and output.get("fingerprint") == st.session_state.get("pipeline_transform_input_fingerprint"):
        st.write("Transform execution report")
        st.json(output["report"])
        st.dataframe(output["frame"].head(100), width="stretch", hide_index=True)
        st.caption("Taulukossa näytetään enintään 100 riviä; laskenta kohdistui koko transform-syötteeseen.")
        st.download_button(
            "Lataa transformattu CSV",
            output["frame"].to_csv(index=False).encode("utf-8-sig"),
            "transformed_dataset.csv",
            "text/csv",
            key="pipeline_download_transformed",
        )

    st.subheader("Lisää fitted pipeline aktiiviseen ENNEN/JÄLKEEN-historiaan")
    st.caption("Tämä erillinen toiminto muuttaa nykyistä working-dataa ja tallentaa fitted pipeline -parametrit yhdeksi muunnoshistorian askeleeksi. Älä käytä saman aineiston tulosta holdout-suorituskyvyn arviointiin.")
    pipeline_spec = {
        "type": "pipeline_transform",
        "columns": _pipeline_targets(fitted_pipeline),
        "parameters": {"pipeline": fitted_pipeline},
    }
    if st.button("Esikatsele fitted pipeline aktiiviseen aineistoon", key="pipeline_preview_active"):
        create_preview("preview_pipeline_active", pipeline_spec, current)
    render_pending_preview("preview_pipeline_active", pipeline_spec, "Vahvista pipeline muunnoshistoriaan")
    if history:
        with st.expander("Aktiivinen muunnoshistoria"):
            st.dataframe(history_table(history), width="stretch", hide_index=True)
