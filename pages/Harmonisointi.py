import hashlib
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from comparison_engine import reset_transformations_in_state, undo_transformation_in_state
from harmonization import (
    apply_approved_mappings,
    export_mapping_csv,
    export_mapping_dictionary,
    parse_mapping_csv,
    parse_mapping_json,
    suggest_category_mappings,
)
from harmonization_ui_utils import category_frequencies, comparison_table, unique_count_from_frequencies
from metric_explanations import render_metric_explanation_panel
from sidebar_utils import show_sidebar_info
from ui_helpers import create_preview, dataset_context, history_table, render_pending_preview


def _cached_value_counts(frame: pd.DataFrame, column: str, cache_key: tuple, dropna: bool = False) -> pd.Series:
    cache = st.session_state.setdefault("harmonization_frequency_cache", {})
    if cache_key not in cache:
        series = frame[column]
        if not isinstance(series, pd.Series):
            raise ValueError("Harmonization requires a unique column label")
        cache[cache_key] = series.value_counts(dropna=dropna) if dropna else category_frequencies(series)
        while len(cache) > 8:
            cache.pop(next(iter(cache)))
    return cache[cache_key]


def _cached_mapped_series(series: pd.Series, mappings: list[dict], cache_key: tuple) -> pd.Series:
    cached_key, cached_series = st.session_state.get("harmonization_preview_series_cache", (None, None))
    if cached_key != cache_key:
        cached_series = apply_approved_mappings(series, mappings)
        st.session_state["harmonization_preview_series_cache"] = (cache_key, cached_series)
    return cached_series


def _frequency_table(series: pd.Series, limit: int = 50, counts: pd.Series | None = None) -> pd.DataFrame:
    frequencies: pd.Series = counts if counts is not None else category_frequencies(series)
    frequencies = frequencies.head(limit)
    return pd.DataFrame({
        "Kategoria": ["(Puuttuva)" if pd.isna(value) else str(value) for value in frequencies.index],
        "Rivejä": [int(count) for count in frequencies.values],
    })


def _frequency_comparison(before_counts: pd.Series, after_counts: pd.Series, limit: int = 20):
    rows = comparison_table(before_counts, after_counts, limit=limit, before_label="Ennen", after_label="Jälkeen")
    rows = rows.rename(columns={"category": "Kategoria", "count": "Rivejä", "version": "Versio"})
    figure = px.bar(rows, x="Kategoria", y="Rivejä", color="Versio", barmode="group")
    figure.update_layout(xaxis_title="Kategoria (20 yleisintä yhteensä)", yaxis_title="Rivien määrä")
    return figure


def _count_for_source(counts: pd.Series, source: str) -> int:
    count = counts.get(source, 0)
    return int(count) if count is not None else 0


def _mapping_rows(
    result: dict,
    frame: pd.DataFrame,
    column: str,
    imported: list[dict],
    manual: list[dict],
    explicitly_approved: list[dict],
    counts: pd.Series | None = None,
) -> list[dict]:
    frequency_counts: pd.Series = counts if counts is not None else frame[column].value_counts(dropna=True)
    rows_by_source: dict[tuple[str, str], dict] = {}
    for label, candidates in (("Vahva muotoiluehdokas", result["strong_candidates"]), ("Vaatii tarkistuksen", result["needs_review"])):
        for item in candidates:
            if item["column"] != column:
                continue
            row = {
                "Kandidaatti": label,
                "Alkuperäinen arvo": item["original_value"],
                "Frekvenssi": item["frequency"],
                "Vaikutettavat rivit": item["affected_records"],
                "Kanoninen arvo": item["canonical_value"],
                "Samankaltaisuus (ei todennäköisyys)": item["similarity_score"],
                "Menetelmä": item["mapping_method"],
                "Arvio": "pending",
            }
            rows_by_source[(column, item["original_value"])] = row
    for item in explicitly_approved:
        if item["column"] != column:
            continue
        source = item["original_value"]
        if (column, source) in rows_by_source:
            rows_by_source[(column, source)]["Kanoninen arvo"] = item["canonical_value"]
            rows_by_source[(column, source)]["Arvio"] = "approved"
    for item in imported:
        if item["column"] != column:
            continue
        source = item["original_value"]
        rows_by_source[(column, source)] = {
            "Kandidaatti": "Tuotu sanakirja · odottaa hyväksyntää",
            "Alkuperäinen arvo": source,
            "Frekvenssi": _count_for_source(frequency_counts, source),
            "Vaikutettavat rivit": _count_for_source(frequency_counts, source),
            "Kanoninen arvo": item["canonical_value"],
            "Samankaltaisuus (ei todennäköisyys)": None,
            "Menetelmä": f"tuotu:{item['mapping_method']}",
            "Arvio": "pending",
        }
    for item in manual:
        if item["column"] != column:
            continue
        source = item["original_value"]
        rows_by_source[(column, source)] = {
            "Kandidaatti": "Manuaalinen · odottaa hyväksyntää",
            "Alkuperäinen arvo": source,
            "Frekvenssi": _count_for_source(frequency_counts, source),
            "Vaikutettavat rivit": _count_for_source(frequency_counts, source),
            "Kanoninen arvo": item["canonical_value"],
            "Samankaltaisuus (ei todennäköisyys)": None,
            "Menetelmä": "manual",
            "Arvio": "pending",
        }
    return sorted(rows_by_source.values(), key=lambda row: (-int(row["Frekvenssi"]), str(row["Alkuperäinen arvo"]).casefold()))


show_sidebar_info()
st.title("Tietojen harmonisointistudio")
st.caption("Kategoristen arvojen tarkastelu, hyväksyntä ja vertailu. Sumeat ehdotukset eivät ole todennäköisyyksiä, eikä mitään yhdistetä automaattisesti.")
render_metric_explanation_panel(
    ["cardinality", "harmonization", "similarity_score", "frequency", "standardization", "normalization", "unique_count", "missing_count"],
    key_prefix="harmonization",
)
original, current, history = dataset_context()
if current is None:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()
revision = st.session_state.get("dataset_revision", 0)
st.session_state["harmonization_explicit_approved_pending"] = [
    item for item in st.session_state.get("harmonization_explicit_approved_pending", [])
    if item.get("dataset_revision") == revision
]

button_left, button_right, _ = st.columns([1, 1, 3])
with button_left:
    if st.button("↶ Kumoa viimeisin", disabled=not history, key="undo_harmonization"):
        undo_transformation_in_state(st.session_state)
        st.rerun()
with button_right:
    if st.button("Palauta alkuperäinen", disabled=not history, key="reset_harmonization"):
        reset_transformations_in_state(st.session_state)
        st.rerun()

if not current.columns.is_unique:
    st.error("Harmonisointistudio edellyttää yksilöllisiä sarakenimiä; nimeä duplikaattisarakkeet ensin.")
    st.stop()
categorical_columns = [
    column for column in current.columns
    if isinstance(column, str) and (
        pd.api.types.is_object_dtype(current[column])
    or pd.api.types.is_string_dtype(current[column])
    or isinstance(current[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(current[column])
    )
]
if not categorical_columns:
    st.info("Aktiivisessa aineistossa ei ole tunnistettuja tekstinimisiä kategoriasarakkeita.")
    st.stop()
column = st.selectbox("Kategorinen sarake", categorical_columns, key="harmonization_column")
selected_series = current[column]
if not isinstance(selected_series, pd.Series):
    st.error("Valitun sarakkeen nimi ei ole yksilöllinen.")
    st.stop()
current_counts = _cached_value_counts(current, column, ("active", revision, column))
original_fingerprint = st.session_state.get("upload_fingerprint", "original-session-data")
original_counts = pd.Series(dtype="int64")
original_series = None
if isinstance(original, pd.DataFrame) and column in original.columns:
    candidate_original_series = original[column]
    if isinstance(candidate_original_series, pd.Series):
        original_series = candidate_original_series
        original_counts = _cached_value_counts(original, column, ("original", original_fingerprint, column))
st.caption("Harmonisaatio muuttaa valittuja kategorisia tunnisteita. Standardointi (Z-pisteytys) ja normalisointi (esimerkiksi MinMax) ovat numeerisia skaalaustoimintoja ja löytyvät Puhdistus-sivulta.")

st.subheader("Ehdotusten haku")
control_columns = st.columns(3)
similarity_threshold = control_columns[0].number_input("Fuzzy-tarkasteluraja (0–100)", min_value=50.0, max_value=100.0, value=88.0, step=1.0, key="harmonization_threshold")
max_unique_values = control_columns[1].number_input("Vertailtavien uniikkien tekstiarvojen yläraja", min_value=20, max_value=1000, value=300, step=20, key="harmonization_max_unique")
max_candidate_pairs = 20_000
control_columns[2].caption(f"Ehdokaspareja enintään {max_candidate_pairs:,}. Rivejä ei näytteistetä: frekvenssit lasketaan koko aktiivisesta aineistosta.")
if st.button("Etsi mahdollisia vastaavuuksia", type="primary", key="harmonization_suggest"):
    with st.spinner("Haetaan muotoilu- ja merkkijonoehdokkaita rajatusta uniikkien arvojen joukosta…"):
        st.session_state["harmonization_candidate_result"] = suggest_category_mappings(
            selected_series,
            column=str(column),
            similarity_threshold=float(similarity_threshold),
            max_unique_values=int(max_unique_values),
            max_candidate_pairs=max_candidate_pairs,
        )
        st.session_state["harmonization_candidate_meta"] = {
            "revision": st.session_state.get("dataset_revision", 0),
            "column": str(column),
            "threshold": float(similarity_threshold),
            "max_unique": int(max_unique_values),
        }
        st.session_state["harmonization_table_generation"] = st.session_state.get("harmonization_table_generation", 0) + 1

meta = st.session_state.get("harmonization_candidate_meta", {})
expected_meta = {
    "revision": st.session_state.get("dataset_revision", 0),
    "column": str(column),
    "threshold": float(similarity_threshold),
    "max_unique": int(max_unique_values),
}
result = st.session_state.get("harmonization_candidate_result") if meta == expected_meta else None
if result is not None:
    summary_columns = st.columns(4)
    summary_columns[0].metric("Uniikkeja tekstiarvoja", result["string_unique_count"])
    summary_columns[1].metric("Vahvoja muotoiluehdotuksia", len(result["strong_candidates"]))
    summary_columns[2].metric("Vaatii tarkistuksen", len(result["needs_review"]))
    summary_columns[3].metric("Ehdotusten ulkopuolella", result["unmatched_unique_count"])
    st.caption(f"Samankaltaisuusraja {result['similarity_threshold']:g}/100. Pistemäärä kuvaa merkkijonojen samankaltaisuutta, ei vastaavuuden todennäköisyyttä.")
    if result["truncated"]:
        st.warning(
            f"Korkean kardinaliteetin sarake: sumeassa haussa vertailtiin enintään {result['considered_unique_count']} "
            f"yleisintä uniikkia tekstiarvoa / {result['string_unique_count']}. Muut arvot jäävät muuttumattomiksi, "
            "kunnes käyttäjä valitsee tai yhdistää ne. Frekvenssit ovat silti koko sarakkeesta."
        )
    if result["non_string_value_count"]:
        st.info(f"{result['non_string_value_count']} ei-tekstiarvoa jätettiin fuzzy-haun ulkopuolelle.")
    with st.expander("Ehdotusryhmät ja tunnistamisen rajat"):
        st.write("Vahvat ehdokkaat perustuvat Unicode-, kirjainkoko- ja välilyöntieroihin. Välimerkit, aksenttien poisto ja fuzzy-osumat vaativat aina erillisen hyväksynnän.")
        st.write("Mercedes, Mercedes-Benz ja Mercedes-AMG sekä arvot Unknown / Other / Not specified pidetään erillisinä, ellei käyttäjä määritä hyväksyttyä mappingia.")
        st.write("Korkeintaan 50 yleisintä arvoa yhdistävä merkkijonosuffix-ryhmä voi silti olla erillinen koodi; sellaista fuzzy-ehdotusta ei tehdä.")
    if result["unmatched_unique_count"]:
        with st.expander("Sovittamattomat arvot · sivutus 50 arvoa kerrallaan"):
            full_counts = current_counts.dropna()
            candidate_values = set(result["candidate_source_values"]) | set(result["candidate_canonical_values"])
            unmatched_mask = [isinstance(value, str) and value not in candidate_values for value in full_counts.index]
            unmatched_counts = full_counts.iloc[unmatched_mask]
            page_size = 50
            page_count = max(1, (len(unmatched_counts) + page_size - 1) // page_size)
            generation = st.session_state.get("harmonization_table_generation", 0)
            page_number = st.number_input(
                "Sivu",
                min_value=1,
                max_value=page_count,
                value=1,
                step=1,
                key=f"harmonization_unmatched_page_{st.session_state.get('dataset_revision', 0)}_{column}_{generation}",
            )
            start = (int(page_number) - 1) * page_size
            page_values = unmatched_counts.iloc[start:start + page_size]
            st.dataframe(pd.DataFrame({"Alkuperäinen arvo": page_values.index, "Rivejä": page_values.to_numpy()}), width="stretch", hide_index=True)
            st.caption(f"Sivu {int(page_number)} / {page_count}. Uniikkien ehdotusten ulkopuolisten tekstiarvojen määrä: {len(unmatched_counts)}.")

with st.expander("Tuo mapping-sanakirja (JSON/CSV) · esikatselu ja aktivointi erikseen"):
    mapping_file = st.file_uploader("Mapping-sanakirja", type=["json", "csv"], key="harmonization_dictionary_upload")
    imported_payload = None
    imported_fingerprint = None
    if mapping_file is not None:
        contents = mapping_file.getvalue()
        imported_fingerprint = hashlib.sha256(contents).hexdigest()
        try:
            imported_payload = parse_mapping_json(contents) if mapping_file.name.casefold().endswith(".json") else parse_mapping_csv(contents)
        except ValueError as error:
            st.error(f"Sanakirjan validointi epäonnistui: {error}")
        else:
            preview_rows = []
            if imported_payload.get("domain"):
                st.caption(f"Sanakirjan domain-tunniste: {imported_payload['domain']} (vain metadata, ei automaattista domain-synonyymien päätelmää).")
            for item in imported_payload["mappings"]:
                preview_rows.append({
                    **item,
                    "Sarake löytyy nykyisestä aineistosta": item["column"] in current.columns,
                    "Lähdearvo löytyy aktiivisesta sarakkeesta": (
                        item["column"] in current.columns
                        and current[item["column"]].eq(item["original_value"]).any()
                    ),
                })
            st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)
            st.warning("Tuodun tiedoston approval_status ei aktivoi sääntöjä. Lisää säännöt tarkasteluun ja hyväksy ne erikseen alla.")
            if st.button("Lisää tuotu sanakirja tarkasteluun", key="harmonization_import_activate"):
                st.session_state["harmonization_imported_pending"] = [
                    {**item, "approval_status": "pending"} for item in imported_payload["mappings"]
                ]
                st.session_state["harmonization_import_fingerprint"] = imported_fingerprint
                st.session_state["harmonization_table_generation"] = st.session_state.get("harmonization_table_generation", 0) + 1
                st.rerun()
    imported_pending = st.session_state.get("harmonization_imported_pending", [])
    if imported_pending:
        st.caption(f"Tarkastelujonossa {len(imported_pending)} tuotu(a) sääntöä; mikään ei ole vielä aktiivinen.")

with st.expander("Luo manuaalinen mapping (alkuperäinen arvo → kanoninen arvo)"):
    st.caption("Kirjoita lähdearvo täsmälleen. Manuaalinen mapping lisätään jonoon tilassa odottaa, eikä se muuta dataa ennen hyväksyntää ja esikatselua.")
    with st.form("harmonization_manual_form"):
        manual_source = st.text_input("Alkuperäinen arvo", key="harmonization_manual_source")
        manual_canonical = st.text_input("Kanoninen arvo", key="harmonization_manual_canonical")
        manual_submitted = st.form_submit_button("Lisää mapping tarkastelujonoon")
    if manual_submitted:
        values_present = selected_series.map(lambda value: isinstance(value, str) and value == manual_source).any()
        if not manual_source or not manual_canonical:
            st.warning("Anna sekä alkuperäinen että kanoninen arvo.")
        elif not values_present:
            st.error("Alkuperäistä arvoa ei löydy aktiivisesta sarakkeesta. Tietoa ei lisätty.")
        else:
            pending_manual = st.session_state.get("harmonization_manual_pending", [])
            pending_manual = [item for item in pending_manual if not (item["column"] == str(column) and item["original_value"] == manual_source)]
            pending_manual.append({
                "column": str(column),
                "original_value": manual_source,
                "canonical_value": manual_canonical,
                "mapping_method": "manual",
                "approval_status": "pending",
            })
            st.session_state["harmonization_manual_pending"] = pending_manual
            st.session_state["harmonization_table_generation"] = st.session_state.get("harmonization_table_generation", 0) + 1
            st.rerun()

if result is None:
    st.info("Valitse sarake ja etsi ehdotukset. Hakua ei tehdä automaattisesti suurille sarakkeille.")
else:
    manual_pending = st.session_state.get("harmonization_manual_pending", [])
    imported_pending = st.session_state.get("harmonization_imported_pending", [])
    explicitly_approved = st.session_state.get("harmonization_explicit_approved_pending", [])
    editor_rows = _mapping_rows(result, current, str(column), imported_pending, manual_pending, explicitly_approved, current_counts)
    if editor_rows:
        st.subheader("Mappingien tarkastelu ja hyväksyntä")
        st.caption("Muokkaa kanonista arvoa, hylkää ehdotus tai aseta arvio=approved. Yksi lähdearvo käsitellään kerrallaan; sama kanoninen arvo usealle lähteelle yhdistää ne.")
        generation = st.session_state.get("harmonization_table_generation", 0)
        editor_key = f"harmonization_editor_{st.session_state.get('dataset_revision', 0)}_{str(column)}_{generation}"
        edited_table = st.data_editor(
            pd.DataFrame(editor_rows),
            key=editor_key,
            width="stretch",
            hide_index=True,
            num_rows="fixed",
            disabled=["Kandidaatti", "Alkuperäinen arvo", "Frekvenssi", "Vaikutettavat rivit", "Samankaltaisuus (ei todennäköisyys)", "Menetelmä"],
            column_config={
                "Kanoninen arvo": st.column_config.TextColumn("Kanoninen arvo", required=True),
                "Arvio": st.column_config.SelectboxColumn("Arvio", options=["pending", "approved", "rejected"], required=True),
            },
        )
        st.dataframe(_frequency_table(selected_series, counts=current_counts), width="stretch", hide_index=True)
        if st.button(
            "Hyväksy kaikki vahvat muotoiluehdotukset yllä",
            disabled=not result["strong_candidates"],
            help="Hyväksyy näkyvät case/Unicode/välilyönti-ehdotukset vasta käyttäjän klikkauksella; sitä ei vielä sovelleta dataan.",
            key="harmonization_approve_strong",
        ):
            decisions = []
            for row in edited_table.to_dict(orient="records"):
                if row["Kandidaatti"] != "Vahva muotoiluehdokas" or str(row["Arvio"]) == "rejected":
                    continue
                canonical = row["Kanoninen arvo"]
                if pd.isna(canonical) or not str(canonical).strip():
                    continue
                decisions.append({
                    "column": str(column),
                    "original_value": str(row["Alkuperäinen arvo"]),
                    "canonical_value": str(canonical),
                    "mapping_method": str(row["Menetelmä"]),
                    "approval_status": "approved",
                    "dataset_revision": revision,
                })
            if not decisions:
                st.warning("Hyväksyttävää vahvaa muotoiluehdotusta ei jäänyt valituksi.")
            else:
                remaining = [
                    item for item in st.session_state.get("harmonization_explicit_approved_pending", [])
                    if not (item["column"] == str(column) and item["original_value"] in {row["original_value"] for row in decisions})
                ]
                st.session_state["harmonization_explicit_approved_pending"] = remaining + decisions
                st.session_state["harmonization_table_generation"] = st.session_state.get("harmonization_table_generation", 0) + 1
                st.rerun()
        approved_rows = edited_table.loc[edited_table["Arvio"] == "approved"]
        approved_mappings = [
            {
                "column": str(column),
                "original_value": str(row["Alkuperäinen arvo"]),
                "canonical_value": str(row["Kanoninen arvo"]),
                "mapping_method": str(row["Menetelmä"]),
                "approval_status": "approved",
            }
            for _, row in approved_rows.iterrows()
        ]
        mapping_spec = {"type": "harmonize", "columns": [column], "parameters": {"mappings": approved_mappings}}
        if st.button("Esikatsele hyväksytyt mappingit", type="primary", disabled=not approved_mappings, key="harmonization_preview"):
            before_values = set(selected_series.dropna().tolist())
            missing_sources = [item["original_value"] for item in approved_mappings if item["original_value"] not in before_values]
            if missing_sources:
                st.error("Mappingin lähdearvoja ei löydy aktiivisesta sarakkeesta: " + ", ".join(missing_sources))
            else:
                try:
                    create_preview("preview_harmonization", mapping_spec, current)
                except (KeyError, TypeError, ValueError) as error:
                    st.error(f"Harmonisoinnin esikatselu epäonnistui: {error}")
        render_pending_preview("preview_harmonization", mapping_spec, "Hyväksy ja ota harmonisointi käyttöön")
        pending_preview = st.session_state.get("preview_harmonization")
        if pending_preview and pending_preview.get("spec") == mapping_spec and pending_preview.get("revision") == st.session_state.get("dataset_revision", 0):
            mapping_cache_key = (revision, str(column), tuple((item["original_value"], item["canonical_value"]) for item in approved_mappings))
            after_series = _cached_mapped_series(selected_series, approved_mappings, mapping_cache_key)
            after_counts = _cached_value_counts(after_series.to_frame(name=str(column)), str(column), ("preview", mapping_cache_key))
            affected = sum(_count_for_source(current_counts, item["original_value"]) for item in approved_mappings)
            original_unique = unique_count_from_frequencies(original_counts)
            before_unique = unique_count_from_frequencies(current_counts)
            after_unique = unique_count_from_frequencies(after_counts)
            merged_categories = sum(item["original_value"] != item["canonical_value"] for item in approved_mappings)
            metrics = st.columns(5)
            metrics[0].metric("Alkuperäisiä uniikkeja", original_unique)
            metrics[1].metric("Ennen uniikkeja", before_unique)
            metrics[2].metric("Jälkeen uniikkeja", after_unique)
            metrics[3].metric("Lähdekategorioita yhdistetty", merged_categories)
            metrics[4].metric("Vaikutetut rivit", affected)
            st.plotly_chart(_frequency_comparison(current_counts, after_counts), width="stretch")
            st.caption("Kuvaaja näyttää enintään 20 yleisintä yhteistä kategoriaa; frekvenssit on laskettu koko aineistosta. Puuttuvat arvot jätetään mappingien ulkopuolelle.")
            st.markdown("**Alkuperäinen / aktiivinen ennen / harmonisoinnin esikatselu**")
            original_column, before_column, after_column = st.columns(3)
            with original_column:
                st.markdown("**Alkuperäinen · muuttumaton**")
                if isinstance(original_series, pd.Series):
                    st.dataframe(_frequency_table(original_series, counts=original_counts), width="stretch", hide_index=True)
                else:
                    st.caption("Alkuperäisessä aineistossa ei ole tätä saraketta.")
            with before_column:
                st.markdown("**Aktiivinen ennen mappingia**")
                st.dataframe(_frequency_table(selected_series, counts=current_counts), width="stretch", hide_index=True)
            with after_column:
                st.markdown("**Jälkeen · hyväksytty esikatselu**")
                st.dataframe(_frequency_table(after_series, counts=after_counts), width="stretch", hide_index=True)
            if result["unmatched_unique_count"]:
                st.caption(f"Ehdotusten ulkopuolelle jääneitä uniikkeja arvoja: {result['unmatched_unique_count']}. Ne säilyvät muuttumattomina. Näytetään enintään 100 frekvenssin mukaan järjestettyä arvoa.")
                st.dataframe(pd.DataFrame(result["unmatched_values"]), width="stretch", hide_index=True)
            st.markdown("**Esikatselussa sovellettavat säännöt**")
            st.dataframe(pd.DataFrame(approved_mappings), width="stretch", hide_index=True)
    else:
        st.info("Ehdotuksia ei löytynyt asetetulla rajalla. Voit luoda manuaalisen mappingin, jos tunnet vastaavuuden.")

all_applied_mappings = [
    mapping
    for step in history if step.get("type") == "harmonize"
    for mapping in step.get("parameters", {}).get("mappings", [])
]
if all_applied_mappings:
    st.subheader("Aktiivisen session hyväksytyt säännöt")
    st.dataframe(pd.DataFrame(all_applied_mappings), width="stretch", hide_index=True)
    dictionary_domain = st.text_input("Sanakirjan domain (valinnainen metatieto)", placeholder="vehicle_manufacturer", key="harmonization_dictionary_domain")
    selected_domain = dictionary_domain.strip() or None
    approved_dictionary = export_mapping_dictionary(all_applied_mappings, domain=selected_domain)
    json_bytes = json.dumps(approved_dictionary, ensure_ascii=False, indent=2).encode("utf-8")
    csv_bytes = export_mapping_csv(all_applied_mappings, domain=selected_domain).encode("utf-8-sig")
    download_columns = st.columns(2)
    download_columns[0].download_button("Vie mapping-dictionary JSON", json_bytes, "harmonization_mappings.json", "application/json", key="export_mappings_json")
    download_columns[1].download_button("Vie mapping-dictionary CSV", csv_bytes, "harmonization_mappings.csv", "text/csv", key="export_mappings_csv")
else:
    st.caption("Kun mappingit on hyväksytty ja lisätty muunnoshistoriaan, ne voi viedä JSON- tai CSV-sanakirjana.")

if history:
    with st.expander("Aktiivinen muunnoshistoria · kumoa tai palauta Puhdistus-sivulla"):
        st.dataframe(history_table(history), width="stretch", hide_index=True)
