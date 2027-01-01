import json
from pathlib import Path

import streamlit as st

from data_utils import build_ai_metadata_summary
from sidebar_utils import show_sidebar_info

show_sidebar_info()
st.title("AI-avusteinen laatuyhteenveto")

if "df" not in st.session_state:
    st.info("Lataa aineisto ensin etusivulla.")
    st.stop()

df = st.session_state["df"]
if df.empty or len(df.columns) == 0:
    st.warning("AI-yhteenvetoa varten tarvitaan vähintään yksi sarake ja yksi tietorivi.")
    st.stop()

st.warning(
    "AI-yhteenveto on vapaaehtoinen. OpenAI-palveluun lähetetään sarakkeiden nimet ja tietotyypit "
    "sekä rivien, duplikaattien ja puuttuvien arvojen määrät. Yksittäisiä rivejä tai soluarvoja ei lähetetä. "
    "Tarkista silti sarakenimet ja organisaatiosi tietosuojakäytännöt ennen käyttöä."
)
acknowledge_external = st.checkbox("Ymmärrän, että yhteenveto lähetetään OpenAI-palveluun")

if st.button("Luo AI-yhteenveto", disabled=not acknowledge_external):
    try:
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        import os

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            st.error("OPENAI_API_KEY puuttuu ympäristöstä.")
        else:
            payload = build_ai_metadata_summary(df)
            prompt = (
                "Arvioi tämän aineiston laatua ja ehdota konkreettisia tarkistuksia. "
                "Älä väitä näkeväsi arvoja, joita yhteenvedossa ei ole. "
                "Erota operatiiviset toimet ja rajoitteet.\n\n"
                + json.dumps(payload, ensure_ascii=False, indent=2)
            )
            with st.spinner("Luodaan yhteenvetoa…"):
                response = OpenAI(api_key=api_key).chat.completions.create(
                    model="gpt-4o-mini",
                    store=False,
                    messages=[{"role": "user", "content": prompt}],
                )
            st.session_state["openai_summary"] = response.choices[0].message.content or "Tyhjä vastaus."
            st.session_state["token_usage"] = response.usage
    except Exception as error:
        st.error(f"AI-yhteenvedon luonti epäonnistui: {error}")

if "openai_summary" in st.session_state:
    st.markdown(st.session_state["openai_summary"])
if "token_usage" in st.session_state and st.session_state["token_usage"] is not None:
    usage = st.session_state["token_usage"]
    st.caption(
        f"Tokenit: {usage.prompt_tokens} syöte + {usage.completion_tokens} vastaus "
        f"= {usage.total_tokens} yhteensä. Kustannusnäyttö jätetty pois, koska hinnat voivat muuttua."
    )
