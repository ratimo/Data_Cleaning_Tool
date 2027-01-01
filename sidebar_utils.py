import pandas as pd
import streamlit as st


def show_sidebar_info():
    st.sidebar.markdown("## Aineisto")
    current = st.session_state.get("df")
    if not isinstance(current, pd.DataFrame):
        st.sidebar.info("Aineistoa ei ole ladattu.")
        return

    filename = st.session_state.get("uploaded_filename", "Ladattu tiedosto")
    st.sidebar.markdown(f"**{filename}**")
    st.sidebar.metric("Rivejä", f"{len(current):,}".replace(",", " "))
    st.sidebar.metric("Sarakkeita", len(current.columns))
    original = st.session_state.get("original_df", st.session_state.get("source_df"))
    if st.session_state.get("data_modified", False):
        st.sidebar.success("Käsitelty versio aktiivinen")
        if isinstance(original, pd.DataFrame):
            st.sidebar.caption(f"Alkuperäinen: {len(original):,} × {len(original.columns)}".replace(",", " "))
    else:
        st.sidebar.caption("Alkuperäinen aineisto aktiivinen")
    st.sidebar.caption(f"Vahvistettuja muunnoksia: {len(st.session_state.get('transformation_history', []))}")
    st.sidebar.caption("Käsittely tapahtuu istunnon muistissa.")
