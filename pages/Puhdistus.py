import pandas as pd
import streamlit as st

from app_utils import profiles_for_state
from comparison_engine import reset_transformations_in_state, undo_transformation_in_state
from sidebar_utils import show_sidebar_info
from ui_helpers import create_preview, dataset_context, history_table, render_pending_preview
from metric_explanations import render_metric_explanation_panel
from harmonization import FORMAT_MODES

show_sidebar_info()
st.title("Muunnokset ja puuttuvat arvot")
st.caption("Esikatsele koko aineistoon kohdistuvat muutokset; vahvistetut operaatiot tallentuvat järjestettyyn historiaan.")
render_metric_explanation_panel(
    ["missing_count", "missing_percent", "imputation", "mean", "median", "std", "infinite_count", "standardization", "normalization"],
    key_prefix="cleaning",
)

original_df, current_df, history = dataset_context()
if current_df is None:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()

control_left, control_right, _ = st.columns([1, 1, 3])
with control_left:
    if st.button("↶ Kumoa viimeisin", disabled=not history, key="undo_cleaning"):
        undo_transformation_in_state(st.session_state)
        st.rerun()
with control_right:
    if st.button("Palauta alkuperäinen", disabled=not history, key="reset_cleaning"):
        reset_transformations_in_state(st.session_state)
        st.rerun()
st.caption(f"ENNEN = muuttumaton alkuperäinen · JÄLKEEN = {len(history)} vahvistetun muunnoksen aktiivinen tulos")

missing_tab, text_tab, scaling_tab, history_tab = st.tabs([
    "Puuttuvat arvot", "Tekstit ja duplikaatit", "Skaalaus", "Historia ja palautus"
])

with missing_tab:
    st.subheader("Puuttuvien arvojen käsittely")
    missing_columns = current_df.columns[current_df.isna().any()].tolist()
    if not missing_columns:
        st.success("Aktiivisessa aineistossa ei ole puuttuvia arvoja.")
    st.caption("Laskenta ja esikatselu käyttää koko aineistoa, ei visualisoinnin otosta.")
    operation_labels = {
        "Poista puuttuvia sisältävät rivit": "drop_rows_missing",
        "Poista valitut sarakkeet": "drop_columns_missing",
        "Täytä keskiarvolla": "fill_mean",
        "Täytä mediaanilla": "fill_median",
        "Täytä yleisimmällä arvolla": "fill_mode",
        "Täytä mukautetulla arvolla": "fill_custom",
        "Täytä edellisellä arvolla": "forward_fill",
        "Täytä seuraavalla arvolla": "backward_fill",
    }
    missing_operation_label = st.selectbox("Toiminto", list(operation_labels), key="missing_operation")
    operation = operation_labels[missing_operation_label]
    numeric_columns = [
        column for column in current_df.columns
        if pd.api.types.is_numeric_dtype(current_df[column]) and not pd.api.types.is_bool_dtype(current_df[column])
    ]
    if operation in {"fill_mean", "fill_median"}:
        options = numeric_columns
    elif operation == "drop_columns_missing":
        options = missing_columns
    else:
        options = list(current_df.columns)
    default_columns = [column for column in missing_columns if column in options]
    selected_columns = st.multiselect(
        "Kohdesarakkeet",
        options,
        default=default_columns,
        key="missing_target_columns",
        help="Tyhjä valinta tarkoittaa kaikkia sarakkeita vain rivien poistotoiminnossa.",
    )
    custom_value = st.text_input("Mukautettu täyttöarvo", key="missing_custom_value") if operation == "fill_custom" else None
    if operation == "drop_rows_missing":
        st.warning("Rivien poistaminen muuttaa aineiston rivimäärää ja voi muuttaa analyysin otosta.")
    elif operation == "drop_columns_missing":
        st.warning("Valitut sarakkeet poistetaan koko aineistosta. Tarkista, ettei niissä ole tarvittavia tietoja.")
    missing_spec = {
        "type": operation,
        "columns": selected_columns,
        "parameters": {"value": custom_value} if operation == "fill_custom" else {},
    }
    if st.button("Laske vaikutusarvio", disabled=not options, key="preview_missing_button"):
        if operation not in {"drop_rows_missing", "drop_columns_missing"} and not selected_columns:
            st.warning("Valitse vähintään yksi kohdesarake.")
        elif operation == "drop_columns_missing" and not selected_columns:
            st.warning("Valitse vähintään yksi puuttuva arvo sisältävä sarake.")
        else:
            create_preview("preview_missing", missing_spec, current_df)
    render_pending_preview("preview_missing", missing_spec, "Vahvista ja ota käyttöön")

with text_tab:
    st.subheader("Deterministinen tekstimuotoilu ja duplikaatit")
    st.caption("Nämä ovat eksplisiittisiä merkkijonomuotoiluja, eivät semanttisia kategoriamappingeja. Hyväksy kategoriavastaavuudet erikseen Harmonisaatiostudiossa.")
    text_columns = current_df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    formatting_labels = {
        "Yhdistä toistuvat välilyönnit (muotoilu)": "collapse_whitespace",
        "Muunna kirjainkoko casefold-muotoon": "casefold",
        "Unicode NFKC -normalisointi": "unicode_nfkc",
        "Korvaa välimerkit välilyönneillä": "punctuation_to_space",
        "Poista välimerkit": "punctuation_remove",
        "Poista aksenttimerkit": "remove_accents",
    }
    text_operation_options = [
        "Poista reunavälit tekstisarakkeista",
        *formatting_labels,
        "Poista duplikaattirivit",
    ]
    text_operation_label = st.selectbox(
        "Toiminto", text_operation_options, key="text_operation"
    )
    text_is_duplicate = text_operation_label == "Poista duplikaattirivit"
    selected_text_columns = st.multiselect(
        "Tekstisarakkeet",
        text_columns,
        default=text_columns if not text_is_duplicate else [],
        disabled=text_is_duplicate,
        key="text_target_columns",
    )
    if text_is_duplicate:
        st.warning("Duplikaattirivien poisto säilyttää ensimmäisen rivin ja poistaa myöhemmät täsmälleen samanlaiset rivit.")
    if text_operation_label == "Poista reunavälit tekstisarakkeista":
        text_spec = {"type": "strip_whitespace", "columns": selected_text_columns, "parameters": {}}
    elif text_operation_label in formatting_labels:
        mode = formatting_labels[text_operation_label]
        st.caption(f"Muotoilu: {FORMAT_MODES[mode]}. Toiminto vaikuttaa vain tekstiarvoihin.")
        text_spec = {"type": "text_format", "columns": selected_text_columns, "parameters": {"mode": mode}}
    else:
        text_spec = {"type": "drop_duplicates", "columns": [], "parameters": {}}
    if st.button(
        "Laske tekstimuutoksen vaikutus",
        disabled=not text_is_duplicate and not text_columns,
        key="preview_text_button",
    ):
        if not text_is_duplicate and not selected_text_columns:
            st.warning("Valitse vähintään yksi tekstisarake.")
        else:
            create_preview("preview_text", text_spec, current_df)
    render_pending_preview("preview_text", text_spec, "Vahvista ja ota käyttöön")

with scaling_tab:
    st.subheader("Numeeristen muuttujien skaalaus")
    _, current_profile = profiles_for_state(st.session_state)
    identifier_names = {item["column"] for item in current_profile["columns"] if item["potential_identifier"]}
    numeric_columns = [
        column for column in current_df.columns
        if pd.api.types.is_numeric_dtype(current_df[column])
        and not pd.api.types.is_bool_dtype(current_df[column])
        and column not in identifier_names
    ]
    st.caption("Tunnistetunniste-ehdokkaita ei ehdoteta oletuksena skaalattavaksi; tarkista ne sarakeprofiilista.")
    if not numeric_columns:
        st.info("Skaalattavia numeerisia sarakkeita ei löytynyt.")
    else:
        scale_labels = {
            "StandardScaler / z-pisteytys": ("standardize", "standard"),
            "MinMaxScaler": ("normalize", "minmax"),
            "RobustScaler": ("scale", "robust"),
            "MaxAbsScaler": ("scale", "maxabs"),
        }
        selected_scale_columns = st.multiselect("Skaalattavat sarakkeet", numeric_columns, key="scale_columns")
        scale_label = st.selectbox("Menetelmä", list(scale_labels), key="scale_method")
        operation, method = scale_labels[scale_label]
        is_minmax = method == "minmax"
        min_value = st.number_input("MinMax-alueen alaraja", value=0.0, disabled=not is_minmax)
        max_value = st.number_input("MinMax-alueen yläraja", value=1.0, disabled=not is_minmax)
        st.caption("Standardointi (z-pisteytys) ja MinMax-normalisointi ovat eri numeerisia muunnoksia. Kategorioiden harmonisointi tehdään erillisellä sivulla.")
        st.caption("Puuttuvat ja äärettömät arvot säilytetään; vakiosarakkeen äärelliset arvot muuttuvat nolliksi (MinMax: alarajaksi).")
        st.warning("Skaalaus muuttaa arvojen mittayksikköä. Before/After-jakaumissa käytetään siksi tarvittaessa erillisiä akseleita.")
        scale_spec = {
            "type": operation,
            "columns": selected_scale_columns,
            "parameters": {"method": method, "range": [min_value, max_value]},
        }
        if st.button("Esikatsele skaalaus", key="preview_scale_button"):
            if not selected_scale_columns:
                st.warning("Valitse vähintään yksi skaalattava sarake.")
            elif is_minmax and min_value >= max_value:
                st.warning("MinMax-alueen ylärajan on oltava alarajaa suurempi.")
            else:
                create_preview("preview_scale", scale_spec, current_df)
        render_pending_preview("preview_scale", scale_spec, "Vahvista ja skaalaa")
        pending_scale = st.session_state.get("preview_scale")
        if pending_scale and pending_scale.get("spec") == scale_spec:
            st.markdown("**Käytetyt skaalausparametrit**")
            params = pending_scale["step"]["parameters"].get("scale_parameters", {})
            st.dataframe(pd.DataFrame(params).T.rename_axis("Sarake"), width="stretch")
            st.caption("Standard = väestökeskihajonta (ddof=0); Robust = mediaani ja kvartiiliväli; MaxAbs = suurin itseisarvo.")

    st.divider()
    st.subheader("Palauta valitut sarakkeet alkuperäisiksi")
    st.caption("Palautus on oma historiavaihe. Se säilyttää rivisuodatukset, mutta palauttaa valittujen sarakkeiden alkuperäiset arvot nykyisille riveille.")
    reset_columns = st.multiselect(
        "Palautettavat sarakkeet",
        st.session_state.get("original_df", st.session_state.get("source_df")).columns.tolist(),
        key="reset_column_selection",
    )
    reset_columns_spec = {"type": "reset_columns", "columns": reset_columns, "parameters": {}}
    if st.button("Esikatsele sarakkeiden palautus", key="preview_reset_columns_button"):
        if not reset_columns:
            st.warning("Valitse vähintään yksi sarake.")
        else:
            create_preview("preview_reset_columns", reset_columns_spec, current_df)
    render_pending_preview("preview_reset_columns", reset_columns_spec, "Vahvista sarakkeiden palautus")

with history_tab:
    st.subheader("Toistettava muunnoshistoria")
    if history:
        st.dataframe(history_table(history), width="stretch", hide_index=True)
        st.caption("Historia sisältää järjestyksen, tyypin, sarakkeet, tallennetut parametrit ja vaikutettujen rivien/sarakkeiden/solujen määrän.")
        orders = [int(step["order"]) for step in history]
        selected_orders = st.multiselect("Poista historiasta ja laske jäljelle jäävät muunnokset uudelleen", orders)
        if st.button("Poista valitut muunnokset", disabled=not selected_orders, key="reset_selected_history"):
            try:
                reset_transformations_in_state(st.session_state, selected_orders)
            except (KeyError, TypeError, ValueError) as error:
                st.error(f"Muunnossekvenssiä ei voi laskea uudelleen näillä poistoilla: {error}")
            else:
                st.rerun()
    else:
        st.info("Muunnoshistoria on tyhjä. Vahvistetut toiminnot lisätään tähän järjestyksessä.")
    st.caption("Sovellus toistaa jäljellä olevat muunnokset aina muuttumattomasta alkuperäisestä aineistosta.")
