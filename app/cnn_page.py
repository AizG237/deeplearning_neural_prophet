"""Page « Formes de visage » : le CNN de cnn_face_shape/ (entraîné dans cnn_face_shape_pytorch.ipynb).

L'interface est celle du projet CNN (cnn_face_shape/app_streamlit.py), chargée une seule fois
pour garder ses caches (modèle, détecteur de visage). torch n'est importé qu'à l'ouverture de cette page.
"""
import importlib.util
import sys
from pathlib import Path

import streamlit as st

PAGE = Path(__file__).resolve().parents[1] / "cnn_face_shape" / "app_streamlit.py"
MODULE = "cnn_face_shape_app"


def charger():
    if MODULE not in sys.modules:
        spec = importlib.util.spec_from_file_location(MODULE, PAGE)
        module = importlib.util.module_from_spec(spec)
        sys.modules[MODULE] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[MODULE]
            raise
    return sys.modules[MODULE]


if not PAGE.exists():
    st.error("Projet CNN introuvable : le dossier cnn_face_shape/ doit être à la racine du dépôt.")
    st.stop()

try:
    page = charger()
except ImportError as e:
    st.error(f"Dépendance manquante pour le CNN : {e}. Installer `uv sync --extra app --extra cnn` "
             "(ou app/requirements.txt).")
    st.stop()

page.afficher(entete=True)
