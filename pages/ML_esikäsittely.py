from io import BytesIO

import pandas as pd
import streamlit as st

from sidebar_utils import show_sidebar_info

show_sidebar_info()
st.title("ML-esikäsittely")
st.caption("Tarkastele numeerisia muuttujia ja koodaa kategorioita ilman, että alkuperäinen aineisto muuttuu.")

if "df" not in st.session_state:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()

df = st.session_state["df"]
numeric_df = df.select_dtypes(include="number")
if numeric_df.empty:
    st.info("Aineistossa ei ole numeerisia sarakkeita yhteenvetoon.")
else:
    st.subheader("Numeeristen sarakkeiden yhteenveto")
    st.dataframe(numeric_df.describe().transpose(), width="stretch")

categorical_columns = df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
if not categorical_columns:
    st.info("Aineistossa ei ole kategorisia sarakkeita koodattavaksi.")
else:
    st.subheader("One-hot-koodaus")
    selected_columns = st.multiselect("Koodattavat sarakkeet", categorical_columns)
    settings = st.columns(2)
    drop_first = settings[0].checkbox("Jätä ensimmäinen luokka pois", value=False)
    include_missing = settings[1].checkbox("Tee puuttuvista oma luokka", value=True)

    estimated_columns = len(df.columns) - len(selected_columns)
    for column in selected_columns:
        count = int(df[column].nunique(dropna=True))
        if include_missing and df[column].isna().any():
            count += 1
        if drop_first and count:
            count -= 1
        estimated_columns += count

    st.caption(f"Arvioitu tulossarakkeiden määrä: {estimated_columns}")
    if estimated_columns > 500:
        st.warning("Koodaus tuottaisi yli 500 saraketta. Valitse vähemmän tai pienemmän kardinaliteetin sarakkeita.")
    if st.button("Suorita one-hot-koodaus", disabled=not selected_columns or estimated_columns > 500):
        encoded = pd.get_dummies(
            df,
            columns=selected_columns,
            drop_first=drop_first,
            dummy_na=include_missing,
            dtype="int8",
        )
        st.session_state["encoded_df"] = encoded
        st.success("Koodaus valmis. Muut valitsemattomat sarakkeet säilyivät mukana.")

if "encoded_df" in st.session_state:
    encoded = st.session_state["encoded_df"]
    st.subheader("Koodattu aineisto")
    st.caption(f"{len(encoded):,} riviä · {len(encoded.columns)} saraketta")
    st.dataframe(encoded.head(100), width="stretch", hide_index=True)
    csv_bytes = encoded.to_csv(index=False).encode("utf-8-sig")
    excel_buffer = BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        encoded.to_excel(writer, index=False, sheet_name="Data")
    exports = st.columns(2)
    exports[0].download_button("Lataa CSV", csv_bytes, "data_encoded.csv", "text/csv", width="stretch")
    exports[1].download_button(
        "Lataa Excel",
        excel_buffer.getvalue(),
        "data_encoded.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
