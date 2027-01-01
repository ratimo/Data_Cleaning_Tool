import pandas as pd
import streamlit as st

from comparison_engine import detect_outliers
from sidebar_utils import show_sidebar_info
from ui_helpers import column_has_scale, create_preview, dataset_context, render_pending_preview
from visualization_utils import distribution_comparison_figures, outlier_scatter_figure
from metric_explanations import render_metric_explanation_panel

show_sidebar_info()
st.title("Poikkeama-analyysi")
st.caption("Poikkeama on havainto, joka erottuu valitulla menetelmällä — se ei automaattisesti ole virhe.")
render_metric_explanation_panel(
    ["outlier_count", "outlier_percent", "iqr_rule", "zscore_threshold", "skewness", "kurtosis", "std"],
    key_prefix="outliers",
)

original, working, _ = dataset_context()
if working is None:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()
numeric_columns = [
    column for column in original.columns
    if column in working.columns
    and pd.api.types.is_numeric_dtype(original[column])
    and pd.api.types.is_numeric_dtype(working[column])
    and not pd.api.types.is_bool_dtype(original[column])
]
if not numeric_columns:
    st.info("Poikkeama-analyysi vaatii vähintään yhden numeerisen sarakkeen molemmissa versioissa.")
    st.stop()

controls = st.columns([2, 1, 1])
with controls[0]:
    column = st.selectbox("Analysoitava sarake", numeric_columns)
with controls[1]:
    method_label = st.selectbox("Tunnistusmenetelmä", ["IQR (kvartiiliväli)", "Z-pisteet"])
method = "iqr" if method_label.startswith("IQR") else "zscore"
with controls[2]:
    threshold = st.slider("Raja-arvo", 0.5, 6.0, 1.5 if method == "iqr" else 3.0, 0.1, key=f"outlier_threshold_{method}")

before_detection = detect_outliers(original[column], method, threshold)
after_detection = detect_outliers(working[column], method, threshold)
if method == "iqr":
    st.caption("IQR-rajat: Q1 − k×IQR ja Q3 + k×IQR. Z-pisteissä käytetään keskiarvoa ja väestökeskihajontaa.")
else:
    st.caption("Z-pisteet lasketaan äärellisistä arvoista; puuttuvat ja ±äärettömät arvot raportoidaan erikseen.")

before_metric, after_metric = st.columns(2)
with before_metric:
    st.markdown("### ENNEN · alkuperäinen")
    st.metric("Poikkeamia", before_detection["count"], f"{before_detection['percent']:.2f}% äärellisistä")
    st.caption(f"Rajoitteet: [{before_detection['lower_bound']:.5g}, {before_detection['upper_bound']:.5g}] · äärettömiä / puuttuvia: {before_detection['non_finite_count']}")
with after_metric:
    st.markdown("### JÄLKEEN · käsitelty")
    st.metric("Poikkeamia", after_detection["count"], f"{after_detection['percent']:.2f}% äärellisistä")
    st.caption(f"Rajoitteet: [{after_detection['lower_bound']:.5g}, {after_detection['upper_bound']:.5g}] · äärettömiä / puuttuvia: {after_detection['non_finite_count']}")

scaled = column_has_scale(st.session_state.get("transformation_history", []), column)
box_before, box_after, box_metadata = distribution_comparison_figures(
    original, working, column, kind="box", shared_scale=not scaled,
)
scatter_before, sampled_before = outlier_scatter_figure(
    original, column, before_detection["positions"], f"ENNEN · {column} · tunnistetut poikkeamat",
)
scatter_after, sampled_after = outlier_scatter_figure(
    working, column, after_detection["positions"], f"JÄLKEEN · {column} · tunnistetut poikkeamat",
)
plots = [
    ("Laatikkojakauma · ENNEN", box_before),
    ("Laatikkojakauma · JÄLKEEN", box_after),
    ("Ääriarvot · ENNEN", scatter_before),
    ("Ääriarvot · JÄLKEEN", scatter_after),
]
for index in (0, 2):
    left, right = st.columns(2)
    for layout, (title, figure) in zip((left, right), plots[index:index + 2]):
        with layout:
            st.markdown(f"**{title}**")
            st.plotly_chart(figure, width="stretch", key=f"outlier_chart_{index}_{title}")
if scaled:
    st.info("Aiempi skaalaus on muuttanut mittayksikköä; jakaumien asteikot ovat erilliset.")
if sampled_before or sampled_after or box_metadata["sampled_before"] or box_metadata["sampled_after"]:
    st.caption("Jakaumakaaviot käyttävät determinististä, enintään 50 000 arvon otosta. Poikkeamien lukumäärät lasketaan kaikista äärellisistä arvoista.")
st.caption("Oranssit pisteet ovat tunnistettuja poikkeamaehdokkaita. Poikkeamien vähentäminen ei itsessään tarkoita parempaa laatua.")

st.subheader("Tarkasta ja valitse poikkeamahavainnot")
positions = after_detection["positions"]
if positions:
    selected_positions = positions[:1000]
    if len(positions) > 1000:
        st.warning("Valintaluettelo näyttää ensimmäiset 1 000 tunnistettua riviä. Määrät ja raja-arvot perustuvat kaikkiin havaintoihin.")
    inspect = working.iloc[selected_positions].copy()
    inspect.insert(0, "_rivin_järjestys", selected_positions)
    st.dataframe(inspect.head(200), width="stretch", hide_index=True)
    if len(inspect) > 200:
        st.caption("Taulukon esikatselu näyttää enintään 200 riviä. Poistorivien valinta alla voi sisältää enintään 1 000 listattua havaintoa.")
else:
    st.success("Valitulla menetelmällä ei löytynyt äärellisiä poikkeamaehdokkaita.")
    selected_positions = []

action = st.selectbox("Toiminto", ["Pidä poikkeamat ennallaan", "Poista valitut rivit", "Rajoita arvoja raja-arvoihin"])
if action == "Poista valitut rivit":
    selected_for_removal = st.multiselect(
        "Poistettavat rivijärjestykset",
        selected_positions,
        format_func=lambda position: f"Rivi {position} · arvo {working[column].iloc[position]}",
        key="selected_outlier_rows",
    )
    st.warning("Rivien poistaminen muuttaa otosta ja voi vääristää populaatiota tai analyysin tuloksia. Poisto ei tapahdu automaattisesti.")
    outlier_spec = {
        "type": "outlier_remove_positions",
        "columns": [column],
        "parameters": {"positions": selected_for_removal, "method": method, "threshold": threshold},
    }
    if st.button("Esikatsele valittujen rivien poisto", disabled=not selected_for_removal, key="preview_outlier_remove"):
        create_preview("preview_outliers", outlier_spec, working)
    render_pending_preview("preview_outliers", outlier_spec, "Vahvista rivien poisto")
elif action == "Rajoita arvoja raja-arvoihin":
    cap_columns = st.multiselect("Rajoitettavat numeeriset sarakkeet", numeric_columns, default=[column], key="cap_columns")
    st.warning("Rajaaminen muuttaa ääriarvoja valittuihin rajoihin. Säilytä alkuperäinen aineisto ja arvioi analyysivaikutus.")
    cap_spec = {
        "type": "outlier_cap",
        "columns": cap_columns,
        "parameters": {"method": method, "threshold": threshold},
    }
    if st.button("Esikatsele arvojen rajaaminen", disabled=not cap_columns, key="preview_outlier_cap"):
        create_preview("preview_outliers", cap_spec, working)
    render_pending_preview("preview_outliers", cap_spec, "Vahvista arvojen rajaaminen")
else:
    st.info("Poikkeamat säilyvät muuttumattomina, kunnes valitset erikseen poistamisen tai rajaamisen ja vahvistat muutoksen.")
