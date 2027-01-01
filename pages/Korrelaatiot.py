import numpy as np
import pandas as pd
import streamlit as st

from comparison_engine import correlation_comparison
from sidebar_utils import show_sidebar_info
from ui_helpers import dataset_context
from visualization_utils import correlation_heatmap
from metric_explanations import render_metric_explanation_panel

show_sidebar_info()
st.title("Korrelaatioanalyysi")
st.caption("Vertaa alkuperäisen ja käsitellyn datan yhteyksiä samoilla muuttujajärjestyksillä.")
render_metric_explanation_panel(["pearson", "spearman", "kendall"], key_prefix="correlations")

original, working, _ = dataset_context()
if working is None:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()
numeric_columns = list(dict.fromkeys([
    *[
        column for column in original.columns
        if pd.api.types.is_numeric_dtype(original[column]) and not pd.api.types.is_bool_dtype(original[column])
    ],
    *[
        column for column in working.columns
        if pd.api.types.is_numeric_dtype(working[column]) and not pd.api.types.is_bool_dtype(working[column])
    ],
]))
if len(numeric_columns) < 2:
    st.info("Korrelaatiovertailu vaatii vähintään kaksi numeerista saraketta jommassakummassa versiossa.")
    st.stop()

method_labels = {"Pearson": "pearson", "Spearman": "spearman", "Kendall": "kendall"}
controls = st.columns([2, 1])
with controls[0]:
    selected_columns = st.multiselect(
        "Numeeriset muuttujat (enintään 25)",
        numeric_columns,
        default=numeric_columns[: min(12, len(numeric_columns))],
        max_selections=25,
    )
with controls[1]:
    method_label = st.selectbox("Korrelaatiomenetelmä", list(method_labels))
if len(numeric_columns) > 25:
    st.caption("Valitse enintään 25 muuttujaa kerrallaan, jotta lämpökartat pysyvät luettavina.")
if len(selected_columns) < 2:
    st.warning("Valitse vähintään kaksi muuttujaa.")
    st.stop()

method = method_labels[method_label]
with st.spinner("Lasketaan valittujen numeeristen muuttujien korrelaatiot…"):
    matrices = correlation_comparison(original, working, selected_columns, method)
st.subheader("A · B · C: korrelaatioiden vertailu")
left, right = st.columns(2)
with left:
    st.markdown("### A. ENNEN · alkuperäinen")
    st.plotly_chart(correlation_heatmap(matrices["original"], f"Alkuperäinen · {method_label}", -1, 1, zmid=0), width="stretch", key="correlation_original")
with right:
    st.markdown("### B. JÄLKEEN · käsitelty")
    st.plotly_chart(correlation_heatmap(matrices["transformed"], f"Käsitelty · {method_label}", -1, 1, zmid=0), width="stretch", key="correlation_transformed")
st.markdown("### C. Muutos · käsitelty − alkuperäinen")
st.plotly_chart(
    correlation_heatmap(matrices["difference"], "Korrelaation erotus", -2, 2, colorscale="RdBu_r", zmid=0),
    width="stretch",
    key="correlation_difference",
)

st.subheader("Suurimmat korrelaatiomuutokset")
differences = matrices["difference"].to_numpy(dtype=float)
upper_rows, upper_cols = np.triu_indices(len(selected_columns), k=1)
changes = []
for row, column in zip(upper_rows, upper_cols):
    delta = differences[row, column]
    before_value = matrices["original"].iloc[row, column]
    after_value = matrices["transformed"].iloc[row, column]
    if np.isfinite(delta):
        changes.append({
            "Muuttuja 1": selected_columns[row],
            "Muuttuja 2": selected_columns[column],
            "Ennen": before_value,
            "Jälkeen": after_value,
            "Erotus": delta,
            "|Erotus|": abs(delta),
        })
change_table = pd.DataFrame(changes)
if change_table.empty:
    st.info("Valituilla muuttujilla ei ole vähintään kahden havaintoparin perusteella laskettavia korrelaatioita.")
else:
    st.dataframe(change_table.sort_values("|Erotus|", ascending=False).drop(columns="|Erotus|").head(25), width="stretch", hide_index=True)
    meaningful = change_table[change_table["|Erotus|"] >= 0.2]
    if meaningful.empty:
        st.success("Mikään valittu korrelaatio ei muuttunut vähintään 0,20:llä. Pienet erot voivat johtua pyöristyksestä tai aineiston pienistä muutoksista.")
    else:
        st.warning(f"{len(meaningful)} muuttujaparin korrelaatio muuttui vähintään 0,20:llä. Tämä raja on tarkasteluvihje, ei yleispätevä tilastollinen merkitsevyysraja.")

with st.expander("Tulkinta ja rajoitukset"):
    st.markdown(
        "Korrelaation muutos voi johtua puuttuvien arvojen imputoinnista, rivien poistosta, "
        "poikkeamien käsittelystä, epälineaarisista muunnoksista tai muuttuneesta otoskoostumuksesta. "
        "Positiivinen lineaarinen skaalaus ja standardointi säilyttävät normaalisti Pearson-korrelaation; "
        "muuttumaton korrelaatio ei siis tarkoita, että esikäsittely epäonnistui. "
        "Vakiomuuttujat tai liian vähän havaintopareja tuottavat tyhjiä (NaN) korrelaatioita."
    )
