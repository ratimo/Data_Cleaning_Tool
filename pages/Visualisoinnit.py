import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_utils import profiles_for_state
from sidebar_utils import show_sidebar_info
from ui_helpers import column_has_scale, dataset_context
from visualization_utils import (
    AFTER_COLOR,
    BEFORE_COLOR,
    categorical_comparison_data,
    categorical_figure,
    datetime_comparison_data,
    distribution_comparison_figures,
    missingness_comparison_data,
    missingness_matrix,
    paired_grouped_box_figures,
    paired_line_figures,
    paired_scatter_figures,
)
from metric_explanations import render_metric_explanation_panel

show_sidebar_info()
st.title("Vertailtavat profiilikaaviot")
st.caption("Kaaviot vertaavat alkuperäistä aineistoa ja nykyistä käsiteltyä versiota. Tilastot lasketaan täydestä aineistosta.")

original, working, history = dataset_context()
if working is None:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()
with st.spinner("Päivitetään profiilit…"):
    original_profile, working_profile = profiles_for_state(st.session_state)

st.subheader("Puuttuvat arvot sarakkeittain")
missing_comparison = missingness_comparison_data(original, working)
if missing_comparison.empty:
    st.info("Aineistossa ei ole sarakkeita.")
else:
    maximum_visible = min(50, max(1, len(missing_comparison)))
    limit = 1 if maximum_visible == 1 else st.slider(
        "Näytettävät sarakkeet", 1, maximum_visible, min(20, maximum_visible)
    )
    search = st.text_input("Suodata puuttuvuuden kuvaajaa", key="missing_chart_search")
    ranked_missing = missing_comparison.sort_values("before_missing_percent", ascending=False, kind="stable")
    if search:
        ranked_missing = ranked_missing[ranked_missing["column"].str.contains(search, case=False, regex=False)]
    displayed = ranked_missing.head(limit)
    left, right = st.columns(2)
    with left:
        st.markdown("**ENNEN · alkuperäinen**")
        fig = go.Figure(go.Bar(
            x=displayed["column"], y=displayed["before_missing_percent"], marker_color=BEFORE_COLOR,
            customdata=displayed["status"], hovertemplate="%{x}<br>Puuttuvia %{y:.2f}%<br>Tila jälkeen: %{customdata}<extra></extra>",
        ))
        fig.update_layout(yaxis_title="Puuttuvia arvoja (%)", height=360, title="Puuttuvuus sarakkeittain")
        left.plotly_chart(fig, width="stretch", key="missing_before_chart")
    with right:
        st.markdown("**JÄLKEEN · käsitelty**")
        fig = go.Figure(go.Bar(
            x=displayed["column"], y=displayed["after_missing_percent"], marker_color=AFTER_COLOR,
            customdata=displayed["status"], hovertemplate="%{x}<br>Puuttuvia %{y:.2f}%<br>Tila: %{customdata}<extra></extra>",
        ))
        fig.update_layout(yaxis_title="Puuttuvia arvoja (%)", height=360, title="Puuttuvuus sarakkeittain")
        right.plotly_chart(fig, width="stretch", key="missing_after_chart")
    st.dataframe(displayed, width="stretch", hide_index=True)

with st.expander("Puuttuvuuden matriisi ja kuviot", expanded=False):
    matrix_columns = st.multiselect("Matriisiin sisällytettävät sarakkeet", list(dict.fromkeys([*map(str, original.columns), *map(str, working.columns)])), default=list(map(str, original.columns[:25])))
    matrix_left, matrix_right = st.columns(2)
    for column, frame, label in ((matrix_left, original, "ENNEN"), (matrix_right, working, "JÄLKEEN")):
        with column:
            st.markdown(f"**{label}**")
            if not frame.columns.size or not len(frame):
                st.info("Ei rivejä tai sarakkeita matriisin näyttämiseen.")
                continue
            figure, sampled = missingness_matrix(frame, matrix_columns, max_rows=1000)
            st.plotly_chart(figure, width="stretch", key=f"missing_matrix_{label}")
            if sampled:
                st.caption("Matriisi näyttää deterministisen 1 000 rivin otoksen; puuttuvuusprosentit lasketaan koko datasta.")

st.divider()
st.subheader("Yksittäisen sarakkeen jakauma")
profiles_by_name_before = {item["column"]: item for item in original_profile["columns"]}
profiles_by_name_after = {item["column"]: item for item in working_profile["columns"]}
column_names = list(dict.fromkeys([*profiles_by_name_before.keys(), *profiles_by_name_after.keys()]))
if not column_names:
    st.info("Sarakkeita ei ole analysoitavaksi.")
    st.stop()
selected = st.selectbox("Valitse sarake", column_names)
before_item, after_item = profiles_by_name_before.get(selected), profiles_by_name_after.get(selected)
kind = (before_item or after_item or {}).get("inferred_type")
render_metric_explanation_panel(
    ["type_inference", "missing_count", "missing_percent", "unique_count", "unique_percent", "cardinality", "frequency", "mean", "median", "std",
     "minimum", "q1", "q3", "maximum", "skewness", "kurtosis", "outlier_count", "outlier_percent", "infinite_count"],
    key_prefix="visual_profile",
)
if before_item and before_item.get("suspicious_type"):
    st.warning("Sarakkeen arvot voivat olla sekoittunutta tyyppiä tai tallennettu epäilyttävässä muodossa. Tarkista sarakeprofiili.")

if kind == "numeric":
    summary_fields = [
        ("count", "Lukumäärä"), ("mean", "Keskiarvo"), ("median", "Mediaani"), ("std", "Keskihajonta"),
        ("minimum", "Minimi"), ("q1", "Q1"), ("q3", "Q3"), ("maximum", "Maksimi"),
        ("skewness", "Vinous"), ("kurtosis", "Huipukkuus"), ("outlier_count", "IQR-poikkeamat"),
        ("missing_count", "Puuttuvia"), ("infinite_count", "Äärettömiä"),
    ]
    stats_rows = []
    for key, label in summary_fields:
        if key == "count":
            before_value = int(original[selected].notna().sum()) if selected in original.columns else None
            after_value = int(working[selected].notna().sum()) if selected in working.columns else None
        else:
            before_value = before_item.get(key) if before_item else None
            after_value = after_item.get(key) if after_item else None
        stats_rows.append({"Mittari": label, "Ennen": before_value, "Jälkeen": after_value})
    st.dataframe(pd.DataFrame(stats_rows), width="stretch", hide_index=True)
    chart_types = {"Histogrammi": "histogram", "Tiheysjakauma": "density", "Laatikkokaavio": "box", "Viulukuvio": "violin"}
    chart_choice = st.selectbox("Kaaviotyyppi", list(chart_types), key="numeric_chart_type")
    bins = st.slider("Histogrammin binien määrä", 5, 80, 30, key="numeric_hist_bins")
    scaled = column_has_scale(history, selected)
    shared = not scaled
    if scaled:
        st.info("Skaalausmuunnos vaikuttaa mittayksikköön. Akselivälit lasketaan erikseen, jotta molemmat jakaumat näkyvät oikein.")
    if selected not in original.columns or selected not in working.columns:
        st.info("Valittu numeerinen sarake puuttuu toisesta aineistoversiosta; täydellistä Before/After-kuvaajaa ei muodosteta.")
    elif after_item and after_item["inferred_type"] != "numeric":
        st.warning("Sarakkeen tietotyyppi muuttui. Numeerinen vertailu ei ole mielekäs tässä käsitellyssä versiossa.")
    else:
        before_fig, after_fig, metadata = distribution_comparison_figures(
            original, working, selected, kind=chart_types[chart_choice], bins=bins, shared_scale=shared,
        )
        left, right = st.columns(2)
        left.markdown("**ENNEN · alkuperäinen**")
        right.markdown("**JÄLKEEN · käsitelty**")
        left.plotly_chart(before_fig, width="stretch", key="numeric_before_distribution")
        right.plotly_chart(after_fig, width="stretch", key="numeric_after_distribution")
        if metadata["sampled_before"] or metadata["sampled_after"]:
            st.caption(f"Kuvaaja käyttää enintään 50 000 äärellistä arvoa per versio; tunnusluvut yllä on laskettu koko aineistosta. Otantasiemen on kiinteä.")
elif kind in {"categorical", "boolean"}:
    st.caption(f"Uniikkeja arvoja ennen: {before_item['unique_count'] if before_item else '—'} · korkea kardinaliteetti: {'kyllä' if before_item and before_item['high_cardinality'] else 'ei'}")
    top_n = st.slider("Näytettävien luokkien enimmäismäärä", 5, 40, 15, key="category_top_n")
    if selected not in original.columns or selected not in working.columns:
        st.info("Valittu sarake puuttuu toisesta versiosta.")
    else:
        category_data = categorical_comparison_data(original, working, selected, top_n=top_n)
        maximum = max(category_data["before_counts"] + category_data["after_counts"], default=1)
        left, right = st.columns(2)
        left.markdown("**ENNEN · alkuperäinen**")
        right.markdown("**JÄLKEEN · käsitelty**")
        left.plotly_chart(categorical_figure(category_data["categories"], category_data["before_counts"], selected, BEFORE_COLOR, maximum), width="stretch", key="category_before")
        right.plotly_chart(categorical_figure(category_data["categories"], category_data["after_counts"], selected, AFTER_COLOR, maximum), width="stretch", key="category_after")
        st.caption("Luokkajärjestys perustuu alkuperäisen datan yleisyyteen; uudet luokat lisätään sen jälkeen. Korkean kardinaliteetin sarakkeista piirretään vain Top-N.")
        search_category = st.text_input("Hae luokan tarkkaa frekvenssiä", key="category_search")
        if search_category:
            frequency_rows = []
            for label, frame in (("Ennen", original), ("Jälkeen", working)):
                if selected not in frame.columns:
                    continue
                counts = frame[selected].astype("string").fillna("(puuttuva)").value_counts(dropna=False)
                for value, count in counts.items():
                    if search_category.casefold() in str(value).casefold():
                        frequency_rows.append({"Versio": label, "Luokka": str(value), "Määrä": int(count), "Osuus (%)": count / max(1, len(frame)) * 100})
            st.dataframe(pd.DataFrame(frequency_rows).head(1000), width="stretch", hide_index=True)
            st.caption("Hakutaulukko rajataan enintään 1 000 osumaan. Top-N-kaavion kategoriat eivät rajoita frekvenssien laskentaa.")
elif kind == "datetime":
    if selected not in original.columns or selected not in working.columns:
        st.info("Valittu aikaleimasarake puuttuu toisesta versiosta.")
    else:
        intervals = {"Päivä": "D", "Viikko": "W", "Kuukausi": "M", "Kvartaali": "Q", "Vuosi": "Y"}
        interval_label = st.selectbox("Aikajakson aggregointi", list(intervals), key="date_interval")
        date_data = datetime_comparison_data(original, working, selected, intervals[interval_label])
        left, right = st.columns(2)
        for column, label, counts, color in (
            (left, "ENNEN · alkuperäinen", date_data["before_counts"], BEFORE_COLOR),
            (right, "JÄLKEEN · käsitelty", date_data["after_counts"], AFTER_COLOR),
        ):
            with column:
                st.markdown(f"**{label}**")
                fig = go.Figure(go.Scatter(x=date_data["periods"], y=counts, mode="lines+markers", line={"color": color}, hovertemplate="Jakso %{x}<br>Rivejä %{y}<extra></extra>"))
                fig.update_layout(title=f"Tietueet ajanjaksoittain · {interval_label.lower()}", xaxis_title="Aikajakso", yaxis_title="Rivimäärä", height=380)
                st.plotly_chart(fig, width="stretch", key=f"date_{label}")
        st.dataframe(pd.DataFrame([
            {"Mittari": "Puuttuvia aikaleimoja", "Ennen": date_data["missing_before"], "Jälkeen": date_data["missing_after"]},
            {"Mittari": "Alkaen", "Ennen": date_data["minimum_before"], "Jälkeen": date_data["minimum_after"]},
            {"Mittari": "Päättyen", "Ennen": date_data["maximum_before"], "Jälkeen": date_data["maximum_after"]},
        ]), width="stretch", hide_index=True)
else:
    st.info("Valitun sarakkeen profiili ei tuota numeerista, kategorista tai aika-arvojen jakaumakaaviota.")

st.divider()
st.subheader("Monimuuttuja-kaaviot · Before / After")
numeric_common = [
    name for name in dict.fromkeys([*profiles_by_name_before, *profiles_by_name_after])
    if name in original.columns and name in working.columns
    and name in profiles_by_name_before and name in profiles_by_name_after
    and profiles_by_name_before[name]["inferred_type"] == "numeric"
    and profiles_by_name_after[name]["inferred_type"] == "numeric"
]
categorical_common = [
    name for name in dict.fromkeys([*profiles_by_name_before, *profiles_by_name_after])
    if name in original.columns and name in working.columns
    and (profiles_by_name_before.get(name, {}).get("inferred_type") in {"categorical", "boolean"}
         or profiles_by_name_after.get(name, {}).get("inferred_type") in {"categorical", "boolean"})
]
multivariate_kind = st.selectbox(
    "Kaaviotyyppi",
    ["Hajontakaavio", "Ryhmitelty laatikkokaavio", "Numeerinen viivakaavio"],
    key="multivariate_chart_type",
)
if multivariate_kind == "Hajontakaavio":
    if len(numeric_common) < 2:
        st.info("Hajontakaavio vaatii vähintään kaksi numeerista saraketta molemmissa versioissa.")
    else:
        controls = st.columns(2)
        x_column = controls[0].selectbox("X-akseli", numeric_common, key="scatter_x")
        y_options = [column for column in numeric_common if column != x_column]
        y_column = controls[1].selectbox("Y-akseli", y_options, key="scatter_y")
        scaled = any(column_has_scale(history, column) for column in (x_column, y_column))
        before_figure, after_figure, metadata = paired_scatter_figures(
            original, working, x_column, y_column, shared_axes=not scaled,
        )
        left, right = st.columns(2)
        left.markdown("**ENNEN · alkuperäinen**")
        right.markdown("**JÄLKEEN · käsitelty**")
        left.plotly_chart(before_figure, width="stretch", key="paired_scatter_before")
        right.plotly_chart(after_figure, width="stretch", key="paired_scatter_after")
        if scaled:
            st.info("Aiempi skaalaus muutti mittayksikköä; x- ja y-akselien asteikot ovat erilliset.")
        if metadata["sampled_before"] or metadata["sampled_after"]:
            st.caption("Hajontakaavio näyttää deterministisen, enintään 5 000 pisteen otoksen versiota kohti.")
elif multivariate_kind == "Ryhmitelty laatikkokaavio":
    if not numeric_common or not categorical_common:
        st.info("Ryhmitelty laatikkokaavio vaatii numeerisen ja kategorisen sarakkeen molemmissa versioissa.")
    else:
        controls = st.columns(2)
        numeric_column = controls[0].selectbox("Numeerinen sarake", numeric_common, key="grouped_numeric")
        category_column = controls[1].selectbox("Ryhmäsarake", categorical_common, key="grouped_category")
        top_n = st.slider("Näytettävät ryhmät", 3, 30, 15, key="grouped_top_n")
        scaled = column_has_scale(history, numeric_column)
        before_figure, after_figure, metadata = paired_grouped_box_figures(
            original, working, category_column, numeric_column, top_n=top_n, shared_y_axis=not scaled,
        )
        left, right = st.columns(2)
        left.markdown("**ENNEN · alkuperäinen**")
        right.markdown("**JÄLKEEN · käsitelty**")
        left.plotly_chart(before_figure, width="stretch", key="paired_grouped_before")
        right.plotly_chart(after_figure, width="stretch", key="paired_grouped_after")
        if metadata["sampled_before"] or metadata["sampled_after"]:
            st.caption("Suurista ryhmistä piirretään deterministinen enintään 5 000 arvon otos; ryhmien luokittelu ja profiilit perustuvat koko aineistoon.")
        if scaled:
            st.info("Skaalaus muutti mittayksikköä; Before/After-laatikkokaavioissa on erilliset y-akselit.")
else:
    if not numeric_common:
        st.info("Viivakaavio vaatii numeerisen sarakkeen molemmissa versioissa.")
    else:
        controls = st.columns(2)
        y_column = controls[0].selectbox("Numeerinen sarake", numeric_common, key="line_numeric")
        datetime_common = [
            name for name in dict.fromkeys([*profiles_by_name_before, *profiles_by_name_after])
            if name in original.columns and name in working.columns
            and profiles_by_name_before.get(name, {}).get("inferred_type") == "datetime"
            and profiles_by_name_after.get(name, {}).get("inferred_type") == "datetime"
        ]
        x_options = ["Alkuperäinen rivijärjestys", *datetime_common]
        x_choice = controls[1].selectbox("X-akseli", x_options, key="line_x")
        x_column = None if x_choice == "Alkuperäinen rivijärjestys" else x_choice
        scaled = column_has_scale(history, y_column)
        before_figure, after_figure, metadata = paired_line_figures(
            original, working, y_column, x_column=x_column, shared_y_axis=not scaled,
        )
        left, right = st.columns(2)
        left.markdown("**ENNEN · alkuperäinen**")
        right.markdown("**JÄLKEEN · käsitelty**")
        left.plotly_chart(before_figure, width="stretch", key="paired_line_before")
        right.plotly_chart(after_figure, width="stretch", key="paired_line_after")
        if metadata["sampled_before"] or metadata["sampled_after"]:
            st.caption("Viivakaavio käyttää determinististä, enintään 10 000 rivin otosta.")
        if scaled:
            st.info("Skaalaus muutti mittayksikköä; Before/After-viivakaavioissa on erilliset y-akselit.")
