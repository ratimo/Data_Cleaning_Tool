import pandas as pd
import streamlit as st

from app_utils import profiles_for_state
from data_utils import build_mysql_create_table_sql
from sidebar_utils import show_sidebar_info
from ui_helpers import dataset_context
from metric_explanations import render_metric_explanation_panel

show_sidebar_info()
st.title("Sarakeprofiilit")
st.caption("Automaattinen profiili koko aineistolle; valitse yksi sarake tarkempaan Before/After-tarkasteluun.")

original, working, _ = dataset_context()
if working is None:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()
if not len(original.columns) and not len(working.columns):
    st.warning("Aineistossa ei ole sarakkeita profiloitavaksi.")
    st.stop()

with st.spinner("Lasketaan sarakekohtaiset profiilit…"):
    before_profile, after_profile = profiles_for_state(st.session_state)

profile_tab, sql_tab = st.tabs(["ENNEN / JÄLKEEN -profiilit", "MySQL SQL-rakenne"])
with profile_tab:
    all_columns = list(dict.fromkeys([*map(str, original.columns), *map(str, working.columns)]))
    search = st.text_input("Suodata sarakkeita nimellä", placeholder="Kirjoita sarakkeen nimen osa")
    visible_columns = [column for column in all_columns if search.casefold() in column.casefold()]
    before_by_name = {item["column"]: item for item in before_profile["columns"]}
    after_by_name = {item["column"]: item for item in after_profile["columns"]}
    table_fields = [
        "column", "dtype", "inferred_type", "missing_count", "missing_percent", "unique_count",
        "unique_percent", "is_constant", "potential_identifier", "suspicious_type", "outlier_count",
        "outlier_percent", "infinite_count", "memory_bytes",
    ]
    before_table = pd.DataFrame([
        {key: before_by_name[column].get(key) for key in table_fields} for column in visible_columns if column in before_by_name
    ])
    after_table = pd.DataFrame([
        {key: after_by_name[column].get(key) for key in table_fields} for column in visible_columns if column in after_by_name
    ])
    before_column, after_column = st.columns(2)
    with before_column:
        st.markdown("### ENNEN · alkuperäinen")
        st.dataframe(before_table, width="stretch", hide_index=True)
    with after_column:
        st.markdown("### JÄLKEEN · käsitelty")
        st.dataframe(after_table, width="stretch", hide_index=True)

    selected_columns = visible_columns or all_columns
    if selected_columns:
        selected_column = st.selectbox("Yksityiskohtainen sarakeprofiili", selected_columns)
        before_item, after_item = before_by_name.get(selected_column), after_by_name.get(selected_column)
        render_metric_explanation_panel(
            ["type_inference", "missing_count", "missing_percent", "unique_count", "unique_percent", "cardinality", "potential_identifier",
             "constant_feature", "mean", "median", "std", "minimum", "q1", "q3", "maximum",
             "skewness", "kurtosis", "outlier_count", "outlier_percent", "infinite_count", "memory_bytes", "frequency"],
            key_prefix="column_profile",
        )
        st.subheader(f"{selected_column} · yhteenveto")
        if before_item and before_item.get("potential_identifier"):
            st.warning("Mahdollinen tunnistesarake. Tämä on heuristinen ehdotus — varmista merkitys ennen skaalausta tai poistamista.")
        if before_item and before_item.get("suspicious_type"):
            st.warning("Sarakkeen tallennustyyppi vaikuttaa epäilyttävältä tai sekoittuneelta. Tarkista profiilin dtype ja numeeriseksi tulkittavien arvojen osuus.")
        if after_item is None:
            st.info("Sarake poistettiin käsitellystä aineistosta.")
        if before_item and after_item and before_item["inferred_type"] == "numeric":
            stats = [
                ("Keskiarvo", "mean"), ("Mediaani", "median"), ("Keskihajonta", "std"),
                ("Minimi", "minimum"), ("Q1", "q1"), ("Q3", "q3"), ("Maksimi", "maximum"),
                ("Vinous", "skewness"), ("Huipukkuus", "kurtosis"),
                ("Poikkeamaehdokkaita (IQR)", "outlier_count"),
                ("Puuttuvia", "missing_count"), ("Äärettömiä", "infinite_count"),
            ]
            stats_df = pd.DataFrame([
                {"Mittari": label, "Ennen": before_item.get(key), "Jälkeen": after_item.get(key)}
                for label, key in stats
            ])
            st.dataframe(stats_df, width="stretch", hide_index=True)
        elif before_item and before_item["inferred_type"] in {"categorical", "boolean"}:
            st.caption(f"Uniikkeja arvoja: {before_item['unique_count']} · korkea kardinaliteetti: {'kyllä' if before_item['high_cardinality'] else 'ei'}")
            frequency_search = st.text_input("Hae luokkia", key="frequency_search")
            show_all = st.checkbox("Näytä kaikki hakuehtoon sopivat luokat (enintään 500)", value=False)
            frequency_columns = st.columns(2)
            for layout, frame, section in (
                (frequency_columns[0], original, "ENNEN"),
                (frequency_columns[1], working, "JÄLKEEN"),
            ):
                with layout:
                    st.markdown(f"**{section}**")
                    if selected_column not in frame.columns:
                        st.info("Sarake ei ole tässä versiossa.")
                        continue
                    counts = frame[selected_column].astype("string").fillna("(puuttuva)").value_counts(dropna=False)
                    table = pd.DataFrame({"Luokka": counts.index.astype(str), "Määrä": counts.to_numpy()})
                    table["Osuus (%)"] = table["Määrä"] / max(1, len(frame)) * 100
                    if frequency_search:
                        table = table[table["Luokka"].str.contains(frequency_search, case=False, regex=False)]
                    elif not show_all:
                        table = table.head(20)
                    else:
                        table = table.head(500)
                    st.dataframe(table, width="stretch", hide_index=True, height=350)
        elif before_item and before_item["inferred_type"] == "datetime":
            date_summary = pd.DataFrame([
                {"Mittari": "Aikaisin", "Ennen": before_item.get("date_minimum"), "Jälkeen": after_item.get("date_minimum") if after_item else None},
                {"Mittari": "Myöhäisin", "Ennen": before_item.get("date_maximum"), "Jälkeen": after_item.get("date_maximum") if after_item else None},
                {"Mittari": "Puuttuvia aikaleimoja", "Ennen": before_item.get("missing_timestamp_count"), "Jälkeen": after_item.get("missing_timestamp_count") if after_item else None},
            ])
            st.dataframe(date_summary, width="stretch", hide_index=True)
        else:
            st.info("Tämän sarakkeen numeerinen tai aika-arvojen tilastoprofiili ei ole määritettävissä.")

with sql_tab:
    st.markdown("Pääavainta tai pakollisuutta ei päätellä datasta. Tarkista saraketyypit ennen SQL:n suorittamista.")
    table_name = st.text_input("Taulun nimi", "oma_tauluni")
    try:
        sql = build_mysql_create_table_sql(working, table_name)
    except ValueError as error:
        st.warning(str(error))
    else:
        st.code(sql, language="sql")
        st.download_button("Lataa MySQL DDL", sql, f"{table_name}.sql", "text/sql")
