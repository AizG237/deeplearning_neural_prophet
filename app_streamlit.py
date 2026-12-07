# -*- coding: utf-8 -*-
"""Application des deux projets : formes de visage et cours de Coca-Cola.

Lancement :
    streamlit run app_streamlit.py

Une seule page, deux modules chargés à la demande :
  - Formes de visage (CNN)         : CNN Face Shape/app_streamlit.py
  - Cours Coca-Cola (NeuralProphet): cout d'action de COCAL NEURAL PROPHET/
                                    Cours de l'action COCA COLA NEURAL PROPHET/
                                    app_streamlit.py

Le module choisi est le seul chargé : ouvrir la page Coca-Cola ne charge pas
le CNN, et inversement.
"""
import importlib.util
import os
import sys

import streamlit as st

st.set_page_config(
    page_title="Formes de visage et cours de Coca-Cola",
    layout="wide",
)

RACINE = os.path.dirname(os.path.abspath(__file__))
PAGE_CNN = os.path.join(RACINE, "CNN Face Shape", "app_streamlit.py")
PAGE_KO = os.path.join(
    RACINE, "cout d'action de COCAL NEURAL PROPHET",
    "Cours de l'action COCA COLA NEURAL PROPHET", "app_streamlit.py")

NOM_CNN = "Formes de visage (CNN)"
NOM_KO = "Cours de Coca-Cola (NeuralProphet)"


def charger_page(nom_module, chemin_fichier):
    """Charge une page une seule fois, pour garder les caches de Streamlit."""
    if nom_module in sys.modules:
        return sys.modules[nom_module]
    spec = importlib.util.spec_from_file_location(nom_module, chemin_fichier)
    module = importlib.util.module_from_spec(spec)
    sys.modules[nom_module] = module
    spec.loader.exec_module(module)
    return module


st.markdown(
    """
    <style>
    .entete-fono {
        background: #FFFFFF;
        border: 1px solid #E3E3E3;
        border-radius: 8px;
        padding: 20px 24px;
        margin: 0 0 18px;
    }
    .entete-fono h1 {
        margin: 0 0 9px;
        font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
        font-size: clamp(1.4rem, 2.3vw, 1.8rem);
        line-height: 1.25;
        font-weight: 600;
        color: #1F1F1F;
    }
    .entete-fono p {
        margin: 0;
        max-width: 80ch;
        font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
        font-size: .95rem;
        line-height: 1.6;
        color: #4A4A4A;
    }
    .entete-fono p + p { margin-top: 6px; }
    .entete-fono .consigne {
        margin-top: 12px;
        font-size: .88rem;
        color: #6A6A6A;
    }
    </style>
    <div class="entete-fono">
        <h1>Formes de visage et cours de Coca-Cola</h1>
        <p>Deux projets de Deep Learning réunis dans une seule application :
        un CNN qui reconnaît la forme d'un visage sur une photo, et
        NeuralProphet qui prolonge le cours de l'action Coca-Cola sur vingt
        séances. Les deux modèles tournent sous PyTorch.</p>
        <p class="consigne">Choisissez la page à ouvrir : le modèle de l'autre
        page ne se charge que si vous en avez besoin.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

choix = st.radio(
    "Que voulez-vous ouvrir ?",
    [NOM_CNN, NOM_KO],
    horizontal=True,
    help="Le modèle de l'autre page n'est chargé que si vous ouvrez cette page.",
)

if not os.path.exists(PAGE_CNN) or not os.path.exists(PAGE_KO):
    st.error("Page introuvable. Ce fichier doit rester à la racine du projet, "
             "à côté des dossiers « CNN Face Shape » et "
             "« cout d'action de COCAL NEURAL PROPHET ».")
    st.stop()

if choix == NOM_CNN:
    charger_page("page_cnn_visage", PAGE_CNN).afficher(entete=False)
else:
    charger_page("page_ko_coca", PAGE_KO).afficher_page_ko(entete=False)

st.divider()
st.caption(
    "Projet Deep Learning, Master 2 Data, Yannick Fono. Les protocoles "
    "d'entraînement sont dans les notebooks ; les réglages retenus et les "
    "métriques sont dans les dossiers outputs/baseline et sorties/modeles de "
    "chaque projet."
)
