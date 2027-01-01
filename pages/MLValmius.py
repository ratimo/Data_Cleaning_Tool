import hashlib

import pandas as pd
import streamlit as st

from data_utils import load_dataframe
from metric_explanations import render_metric_explanation_panel
from ml_readiness import analyze_ml_readiness
from sidebar_utils import show_sidebar_info

show_sidebar_info()
st.title("Koneoppimisvalmius")
st.caption("Aineistoon perustuvat tarkistukset ja suositukset. Tämä sivu ei kouluta mallia eikä takaa mallin suorituskykyä.")
if "df" not in st.session_state or not isinstance(st.session_state.get("df"), pd.DataFrame):
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()

frame = st.session_state["df"]
render_metric_explanation_panel(
    ["missing_percent", "cardinality", "pearson", "class_imbalance", "potential_identifier",
     "constant_feature", "schema_consistency", "fit_transform", "quality_score"],
    key_prefix="readiness",
)
st.warning(
    "Suositukset ovat skeema- ja aineistokohtaisia tarkistusvihjeitä. Ne eivät vahvista, että malli toimii. "
    "Pipeline-parametrit on sovitettava vain koulutusosasta; koko aineistolla sovittaminen ennen jakoa voi vuotaa tietoa."
)

controls = st.columns(3)
target_options = [None, *frame.columns.tolist()]
target_label = controls[0].selectbox(
    "Kohdemuuttuja (valinnainen)", target_options,
    format_func=lambda value: "(Ei kohdetta)" if value is None else str(value),
    key="ml_target",
)
task_label = controls[1].selectbox("Tehtävä", ["Ei valittu", "Luokittelu", "Regressio"], key="ml_task")
model_labels = {
    "Yleinen / ei valittu": "other",
    "Lineaarinen": "linear",
    "Etäisyysperusteinen": "distance",
    "Puu-/sääntöpohjainen": "tree",
}
model_label = controls[2].selectbox("Aiottu malliperhe", list(model_labels), key="ml_model_family")
target = target_label
task_type = {"Luokittelu": "classification", "Regressio": "regression"}.get(task_label)

st.subheader("Tarkastelurajat")
st.caption("Nämä ovat käyttäjän valitsemia tarkasteluvihjeitä, eivät universaaleja laatu- tai tilastollisen merkitsevyyden rajoja.")
threshold_columns = st.columns(3)
cardinality_threshold = threshold_columns[0].number_input("Kardinaliteetin tarkasteluraja", min_value=2, max_value=100_000, value=50, step=1, key="ml_cardinality_threshold")
correlation_threshold = threshold_columns[1].number_input("|Pearson r| -tarkasteluraja", min_value=0.01, max_value=1.0, value=0.95, step=0.01, key="ml_correlation_threshold")
minority_share_threshold = threshold_columns[2].number_input("Pienimmän luokan osuus (%)", min_value=0.0, max_value=50.0, value=10.0, step=1.0, key="ml_minority_share_threshold") / 100
identifier_threshold_columns = st.columns(2)
identifier_unique_ratio_threshold = identifier_threshold_columns[0].number_input("Tunnistevihjeen uniikkiusraja (%)", min_value=0.0, max_value=100.0, value=98.0, step=1.0, key="ml_identifier_unique_ratio") / 100
identifier_min_rows = identifier_threshold_columns[1].number_input("Tunnisteheuristiikan vähimmäisrivit", min_value=2, max_value=1_000_000, value=10, step=1, key="ml_identifier_min_rows")
numeric_feature_options = [
    column for column in frame.columns
    if column != target and pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(frame[column])
]
correlation_columns = st.multiselect(
    "Korrelaatiotarkasteluun valittavat numeeriset piirteet · enintään 50",
    numeric_feature_options,
    default=numeric_feature_options[:50],
    max_selections=50,
    key="ml_correlation_columns",
)
st.caption("Korrelaatioparit lasketaan vain valituista sarakkeista; tämä rajaus ei muuta tai samplea puhdistettavaa dataa.")

st.subheader("Train/test-skeeman tarkistus")
st.caption("Valinnainen tiedosto luetaan vain paikalliseen istuntoon ja sen skeema verrataan aktiiviseen aineistoon. Rivejä ei käytetä valmiussuositusten sovitukseen.")
holdout_file = st.file_uploader("Valinnainen validointi-/testiaineisto (CSV/XLSX)", type=["csv", "xlsx"], key="ml_holdout_schema")
holdout_frame = None
if holdout_file is None:
    st.session_state.pop("ml_holdout_frame", None)
    st.session_state.pop("ml_holdout_fingerprint", None)
else:
    holdout_bytes = holdout_file.getvalue()
    fingerprint = hashlib.sha256(holdout_bytes).hexdigest()
    if fingerprint != st.session_state.get("ml_holdout_fingerprint"):
        try:
            candidate = load_dataframe(holdout_file.name, holdout_bytes)
        except (ValueError, OSError, UnicodeDecodeError) as error:
            st.session_state.pop("ml_holdout_frame", None)
            st.session_state.pop("ml_holdout_fingerprint", None)
            st.error(f"Skeematiedoston lukeminen epäonnistui: {error}")
        else:
            st.session_state["ml_holdout_frame"] = candidate
            st.session_state["ml_holdout_fingerprint"] = fingerprint
    holdout_frame = st.session_state.get("ml_holdout_frame")

analysis_signature = (
    st.session_state.get("dataset_revision", 0), target, task_type, model_labels[model_label],
    int(cardinality_threshold), float(correlation_threshold), float(minority_share_threshold),
    float(identifier_unique_ratio_threshold), int(identifier_min_rows),
    tuple(correlation_columns), st.session_state.get("ml_holdout_fingerprint"),
)
if st.session_state.get("ml_readiness_signature") != analysis_signature:
    try:
        report = analyze_ml_readiness(
            frame,
            target=target,
            task_type=task_type,
            model_family=model_labels[model_label],
            cardinality_threshold=int(cardinality_threshold),
            correlation_threshold=float(correlation_threshold),
            minority_share_threshold=float(minority_share_threshold),
            identifier_unique_ratio_threshold=float(identifier_unique_ratio_threshold),
            identifier_min_rows=int(identifier_min_rows),
            comparison_frame=holdout_frame,
            correlation_columns=correlation_columns,
        )
    except (TypeError, ValueError) as error:
        st.error(f"Valmiusarviota ei voitu laskea: {error}")
        st.stop()
    st.session_state["ml_readiness_report"] = report
    st.session_state["ml_readiness_signature"] = analysis_signature
else:
    report = st.session_state["ml_readiness_report"]

summary_columns = st.columns(3)
summary_columns[0].metric("Rivejä", f"{report['rows']:,}".replace(",", " "))
summary_columns[1].metric("Sarakkeita", report["columns"])
summary_columns[2].metric("Tarkistuksia", len(report["checks"]))

status_labels = {
    "informational": "Tiedoksi",
    "review": "Kannattaa tarkistaa",
    "potential_issue": "Mahdollinen ongelma",
}
status_icons = {"informational": "ℹ️", "review": "🔎", "potential_issue": "⚠️"}
st.subheader("Havainnot ja suositukset")
checks_table = pd.DataFrame([
    {
        "Tila": f"{status_icons[item['status']]} {status_labels[item['status']]}",
        "Tarkistus": item["title"],
        "Aineistohavainto": item["evidence"],
    }
    for item in report["checks"]
])
st.dataframe(checks_table, width="stretch", hide_index=True)
for item in report["checks"]:
    with st.expander(f"{status_icons[item['status']]} {item['title']} · {status_labels[item['status']]}"):
        st.write(item["evidence"])
        st.write(item["recommendation"])
        if item.get("columns"):
            st.caption("Sarakkeet: " + ", ".join(map(str, item["columns"])))
        if item.get("pairs"):
            st.dataframe(pd.DataFrame(item["pairs"], columns=["Muuttuja 1", "Muuttuja 2"]), hide_index=True, width="stretch")

st.caption(
    f"Rajat: kardinaliteetti ≥ {report['thresholds']['cardinality_threshold']} uniikkia; "
    f"korrelaatio |r| ≥ {report['thresholds']['correlation_threshold']:.2f}; "
    f"pienimmän luokan osuus < {report['thresholds']['minority_share_threshold']:.0%}; "
    f"ID-heuristiikka: uniikkius ≥ {report['thresholds']['identifier_unique_ratio_threshold']:.0%} vähintään {report['thresholds']['identifier_min_rows']} rivillä. "
    "Kaikki rajat ovat käyttäjän asetettavia tarkasteluvihjeitä.")
