"""Application Streamlit du projet de Deep Learning : point d'entrée et navigation.

Deux pages :
  - Coca-Cola (NeuralProphet) : app/ko_page.py, lit data/ et artifacts/ produits par le pipeline ;
  - Formes de visage (CNN)    : app/cnn_page.py, CNN PyTorch du dossier cnn_face_shape/.

Lancement : streamlit run app/streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="Deep Learning : NeuralProphet et CNN", page_icon="📈", layout="wide")

pages = st.navigation([
    st.Page("ko_page.py", title="Coca-Cola : prévision NeuralProphet", icon="📈", url_path="coca-cola",
            default=True),
    st.Page("cnn_page.py", title="Formes de visage : CNN", icon="🙂", url_path="formes-de-visage"),
])
pages.run()
