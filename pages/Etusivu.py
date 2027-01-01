import hashlib

import pandas as pd
import streamlit as st

from app_utils import profiles_for_state
from comparison_engine import initialize_dataset_state
from data_utils import load_dataframe
from profiling import quality_score
from metric_explanations import render_metric_explanation_panel
from sidebar_utils import show_sidebar_info


def clear_dataset():
    for key in (
        "df", "source_df", "original_df", "transformation_history", "data_modified",
        "uploaded_filename", "upload_fingerprint", "dataset_revision", "active_matches_original",
        "profile_original", "profile_working", "profile_working_revision", "openai_summary", "token_usage",
        "encoded_df", "dataset_uploader", "export_csv_bytes", "export_excel_bytes", "export_revision",
    ):
        st.session_state.pop(key, None)
    for key in list(st.session_state.keys()):
        if str(key).startswith("preview_"):
            st.session_state.pop(key, None)


def format_number(value):
    return "—" if value is None else f"{value:,}".replace(",", " ")


def bytes_to_mb(value):
    return value / (1024 * 1024)


header, clear_column = st.columns([5, 1], vertical_alignment="center")
with header:
    st.title("Datan laatu ja esikäsittely")
    st.caption("Tarkastele alkuperäistä aineistoa, tee toistettavat muunnokset ja vertaa vaikutuksia.")
with clear_column:
    st.button(
        "Tyhjennä aineisto",
        disabled="df" not in st.session_state,
        width="stretch",
        on_click=clear_dataset,
    )

st.subheader("Lataa aineisto")
uploaded_file = st.file_uploader(
    "Valitse CSV- tai Excel-tiedosto",
    type=["csv", "xlsx"],
    key="dataset_uploader",
    help="CSV-erotin ja yleinen Windows-merkistö tunnistetaan automaattisesti. Excelistä luetaan ensimmäinen välilehti.",
)

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    fingerprint = hashlib.sha256(raw_bytes).hexdigest()
    identity_changed = (
        fingerprint != st.session_state.get("upload_fingerprint")
        or uploaded_file.name != st.session_state.get("uploaded_filename")
    )
    if identity_changed:
        try:
            loaded_df = load_dataframe(uploaded_file.name, raw_bytes)
        except Exception as error:
            st.error(f"Tiedoston lukeminen epäonnistui: {error}")
            if "df" in st.session_state:
                st.info("Aiemmin ladattu aineisto on edelleen aktiivinen.")
        else:
            initialize_dataset_state(st.session_state, loaded_df, uploaded_file.name)
            st.session_state["upload_fingerprint"] = fingerprint
            profiles_for_state(st.session_state)
            st.success(f"{uploaded_file.name} ladattiin ja profiloitiin.")

show_sidebar_info()

if "df" not in st.session_state:
    st.info("Aloita lataamalla CSV- tai XLSX-tiedosto. Aineisto käsitellään vain tämän istunnon muistissa.")
    st.markdown("#### Työtilan osiot")
    feature_cols = st.columns(4)
    feature_cards = [
        ("📊 Yleiskuva", "Rakenne, laatupisteet ja Before/After-mittarit."),
        ("🔎 Sarakeprofiilit", "Tyypit, puuttuvat arvot, jakaumat ja poikkeamaehdokkaat."),
        ("🧹 Muunnokset", "Puuttuvien käsittely, skaalaus, poikkeamat ja historia."),
        ("📤 Vienti", "Siivottu data, laaturaportti ja toistettava muunnoshistoria."),
    ]
    for column, (title, description) in zip(feature_cols, feature_cards):
        with column.container(border=True):
            st.markdown(f"### {title}")
            st.caption(description)
else:
    original = st.session_state.get("original_df", st.session_state.get("source_df"))
    working = st.session_state["df"]
    history = st.session_state.get("transformation_history", [])
    st.caption(f"Aineisto: **{st.session_state.get('uploaded_filename', 'ladattu tiedosto')}** · Muunnoksia: **{len(history)}**")
    original_profile, working_profile = profiles_for_state(st.session_state)
    before, after = original_profile["overview"], working_profile["overview"]

    st.subheader("Aineiston yleiskuva")
    if len(original.columns) == 0:
        st.warning("Tiedostossa ei ole sarakkeita.")
    elif original.empty:
        st.warning("Tiedostossa ei ole tietorivejä. Osa profiilimittareista ei ole määritettävissä.")

    score_weight = st.slider(
        "Laatupisteytyksen täydellisyyden paino",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="Loput painosta kohdistuu täysin duplikaattirivittömyyteen. Validiteettiä ja yhdenmukaisuutta ei pisteytetä, koska sääntöjä ei ole määritetty.",
    )
    before_score = quality_score(original, score_weight)
    after_score = quality_score(working, score_weight)
    render_metric_explanation_panel(
        ["rows", "columns", "missing_count", "missing_percent", "duplicate_rows", "memory_bytes",
         "numeric_columns", "categorical_columns", "boolean_columns", "datetime_columns", "infinite_count", "quality_score"],
        key_prefix="overview",
        values={"missing_count": after["missing_values"], "missing_percent": after["missing_percent"],
                "duplicate_rows": after["duplicate_rows"], "memory_bytes": after["memory_bytes"],
                "quality_score": after_score["score"]},
    )

    comparison_rows = [
        ("Rivejä", before["rows"], after["rows"], after["rows"] - before["rows"], None if not before["rows"] else round((after["rows"] - before["rows"]) / before["rows"] * 100, 2)),
        ("Sarakkeita", before["columns"], after["columns"], after["columns"] - before["columns"], None if not before["columns"] else round((after["columns"] - before["columns"]) / before["columns"] * 100, 2)),
        ("Puuttuvia arvoja", before["missing_values"], after["missing_values"], after["missing_values"] - before["missing_values"], None if not before["missing_values"] else round((after["missing_values"] - before["missing_values"]) / before["missing_values"] * 100, 2)),
        ("Puuttuvia soluja (%)", before["missing_percent"], after["missing_percent"], after["missing_percent"] - before["missing_percent"], None if not before["missing_percent"] else round((after["missing_percent"] - before["missing_percent"]) / before["missing_percent"] * 100, 2)),
        ("Duplikaattirivejä", before["duplicate_rows"], after["duplicate_rows"], after["duplicate_rows"] - before["duplicate_rows"], None if not before["duplicate_rows"] else round((after["duplicate_rows"] - before["duplicate_rows"]) / before["duplicate_rows"] * 100, 2)),
        ("Numeerisia sarakkeita", before["numeric_columns"], after["numeric_columns"], after["numeric_columns"] - before["numeric_columns"], None if not before["numeric_columns"] else round((after["numeric_columns"] - before["numeric_columns"]) / before["numeric_columns"] * 100, 2)),
        ("Kategorisia sarakkeita", before["categorical_columns"], after["categorical_columns"], after["categorical_columns"] - before["categorical_columns"], None if not before["categorical_columns"] else round((after["categorical_columns"] - before["categorical_columns"]) / before["categorical_columns"] * 100, 2)),
        ("Boolean-sarakkeita", before["boolean_columns"], after["boolean_columns"], after["boolean_columns"] - before["boolean_columns"], None if not before["boolean_columns"] else round((after["boolean_columns"] - before["boolean_columns"]) / before["boolean_columns"] * 100, 2)),
        ("Aikaleimasarakkeita", before["datetime_columns"], after["datetime_columns"], after["datetime_columns"] - before["datetime_columns"], None if not before["datetime_columns"] else round((after["datetime_columns"] - before["datetime_columns"]) / before["datetime_columns"] * 100, 2)),
        ("Muisti (MiB)", round(bytes_to_mb(before["memory_bytes"]), 3), round(bytes_to_mb(after["memory_bytes"]), 3), round(bytes_to_mb(after["memory_bytes"] - before["memory_bytes"]), 3), None if not before["memory_bytes"] else round((after["memory_bytes"] - before["memory_bytes"]) / before["memory_bytes"] * 100, 2)),
    ]
    comparison_table = pd.DataFrame(
        comparison_rows,
        columns=["Mittari", "Ennen", "Jälkeen", "Muutos (absoluuttinen)", "Muutos (%)"],
    )
    before_column, after_column = st.columns(2)
    with before_column:
        st.markdown("### ENNEN · alkuperäinen")
        st.metric("Rivejä × sarakkeita", f"{before['rows']:,} × {before['columns']:,}".replace(",", " "))
        st.metric("Laatupisteet", "—" if before_score["score"] is None else f"{before_score['score']:.2f} / 100")
        st.dataframe(comparison_table[["Mittari", "Ennen"]], hide_index=True, width="stretch")
    with after_column:
        st.markdown("### JÄLKEEN · käsitelty")
        st.metric("Rivejä × sarakkeita", f"{after['rows']:,} × {after['columns']:,}".replace(",", " "), f"{after['rows'] - before['rows']:+,} riviä · {after['columns'] - before['columns']:+} saraketta".replace(",", " "))
        score_delta = None if before_score["score"] is None or after_score["score"] is None else after_score["score"] - before_score["score"]
        st.metric("Laatupisteet", "—" if after_score["score"] is None else f"{after_score['score']:.2f} / 100", None if score_delta is None else f"{score_delta:+.2f} pistettä")
        st.dataframe(comparison_table[["Mittari", "Jälkeen", "Muutos (absoluuttinen)", "Muutos (%)"]], hide_index=True, width="stretch")

    with st.expander("Miten laatupisteet lasketaan?"):
        st.write(after_score["methodology"])
        st.write(f"Nykyiset painot: täydellisyys {score_weight:.0%}, duplikaattirivittömyys {1 - score_weight:.0%}.")

    with st.expander("Automaattinen sarakeprofiili", expanded=False):
        st.caption("Profiili lasketaan koko aineistosta. Yksityiskohtaiset jakaumakaaviot piirretään vain valitulle sarakkeelle.")
        profile_before, profile_after = st.columns(2)
        with profile_before:
            st.markdown("**ENNEN**")
            st.dataframe(pd.DataFrame(original_profile["columns"]), width="stretch", hide_index=True)
        with profile_after:
            st.markdown("**JÄLKEEN**")
            st.dataframe(pd.DataFrame(working_profile["columns"]), width="stretch", hide_index=True)

    st.subheader("Tietojen esikatselu")
    preview_before, preview_after = st.columns(2)
    with preview_before:
        st.markdown("**ENNEN · alkuperäinen**")
        st.dataframe(original.head(100), width="stretch", hide_index=True)
    with preview_after:
        st.markdown("**JÄLKEEN · käsitelty**")
        st.dataframe(working.head(100), width="stretch", hide_index=True)
    st.caption("Esikatselussa näkyy enintään 100 ensimmäistä riviä. Profiilimittarit lasketaan koko aineistosta.")

    st.subheader("Jatka työkaluihin")
    pages = [
        ("Puhdistus ja skaalaus", "Käsittele puuttuvat arvot, skaalaa numeroita ja tarkastele historiaa.", "pages/Puhdistus.py"),
        ("Sarakeprofiilit", "Tutki muuttujatyyppejä ja vertaile yksittäisten sarakkeiden jakaumia.", "pages/Sarakeanalyysi.py"),
        ("Visualisoinnit", "Vertaa numeerisia, kategorisia ja aikapohjaisia jakaumia.", "pages/Visualisoinnit.py"),
        ("Korrelaatiot", "Vertaile alkuperäistä, käsiteltyä ja korrelaatioiden muutosta.", "pages/Korrelaatiot.py"),
        ("Poikkeamat", "Tarkastele ja käsittele poikkeavia havaintoja harkiten.", "pages/Poikkeamat.py"),
        ("Vienti", "Vie datasetti, pisteytysraportti ja muunnoshistoria.", "pages/Vienti.py"),
    ]
    for start in range(0, len(pages), 3):
        cards = st.columns(3)
        for column, (title, description, page) in zip(cards, pages[start:start + 3]):
            with column.container(border=True):
                st.markdown(f"### {title}")
                st.caption(description)
                st.page_link(page, label="Avaa")

st.sidebar.caption("Aineisto säilyy vain tämän Streamlit-istunnon muistissa.")
