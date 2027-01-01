import streamlit as st

st.set_page_config(
    page_title="Datan laatu ja esikäsittely",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "Työtila": [
        st.Page("pages/Etusivu.py", title="Etusivu", icon="🏠", default=True),
        st.Page("pages/Puhdistus.py", title="Puhdistus", icon="🧹"),
        st.Page("pages/Sarakeanalyysi.py", title="Sarakeprofiili", icon="📋"),
        st.Page("pages/Visualisoinnit.py", title="Profiilikaaviot", icon="📈"),
        st.Page("pages/Korrelaatiot.py", title="Korrelaatioanalyysi", icon="🔗"),
        st.Page("pages/Poikkeamat.py", title="Poikkeamat", icon="🎯"),
        st.Page("pages/Vienti.py", title="Vienti ja raportit", icon="📤"),
        st.Page("pages/Harmonisointi.py", title="Kategorioiden harmonisointi", icon="🔤"),
        st.Page("pages/MLValmius.py", title="ML-valmius", icon="🧭"),
        st.Page("pages/MLModelStudio.py", title="ML-mallistudio", icon="🧪"),
        st.Page("pages/Esikasittelyputket.py", title="Esikäsittelyputket", icon="🧩"),
        st.Page("pages/ML_esikäsittely.py", title="ML-esikäsittely", icon="🧠"),
    ],
    "Lisätyökalut": [
        st.Page("pages/Analyysi.py", title="AI-laatuanalyysi", icon="✨"),
    ],
}

navigation = st.navigation(pages, position="sidebar")
navigation.run()
