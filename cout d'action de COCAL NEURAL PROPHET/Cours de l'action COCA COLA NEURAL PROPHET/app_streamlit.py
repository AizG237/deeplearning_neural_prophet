# -*- coding: utf-8 -*-
"""Cours de Coca-Cola (KO) : page NeuralProphet de l'application.

Le modèle final est un NeuralProphet entraîné sur les rendements
logarithmiques du cours, avec 40 retards autorégressifs et 20 pas de
prévision. Il est enregistré dans sorties/modeles/KO_NeuralProphet_modele_final.np
et se recharge avec torch.load, puis restore_trainer : NeuralProphet repose
sur PyTorch, il n'y a donc qu'un seul moteur d'inférence pour les deux pages.

Lancement seul :
    streamlit run app_streamlit.py
"""
import json
import os

import numpy as np

# NeuralProphet 0.9 utilise encore np.NaN, que NumPy 2 a retiré.
# On rétablit l'alias avant d'importer quoi que ce soit de NeuralProphet.
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pandas as pd
import streamlit as st

ICI = os.path.dirname(os.path.abspath(__file__))
MODELES = os.path.join(ICI, "sorties", "modeles")
RAPPORTS = os.path.join(ICI, "sorties", "rapports")
FIGURES = os.path.join(ICI, "sorties", "figures")
DONNEES = os.path.join(ICI, "donnees", "preprocessees")

FICHIER_MODELE = os.path.join(MODELES, "KO_NeuralProphet_modele_final.np")
FICHIER_CONFIG = os.path.join(MODELES, "config_modele_final.json")
FICHIER_SERIE = os.path.join(DONNEES, "ko_pret_modelisation.csv")
FICHIER_RAPPORT = os.path.join(RAPPORTS, "rapport_prediction_20_seances_KO.csv")
FICHIER_EVAL = os.path.join(RAPPORTS, "evaluation_modele_retenu.csv")
HORIZON = 20

# ------------------------------------------------------------------ chargements
@st.cache_resource(show_spinner="Chargement du modèle NeuralProphet...")
def charger_modele():
    import torch

    if not os.path.exists(FICHIER_MODELE):
        return None
    # Fichier produit localement par le projet, dont l'empreinte est vérifiée
    # dans config_modele_final.json : on peut donc désérialiser l'objet complet.
    modele = torch.load(FICHIER_MODELE, map_location="cpu", weights_only=False)
    modele.restore_trainer(accelerator="cpu")
    return modele


@st.cache_data(show_spinner=False)
def charger_config():
    with open(FICHIER_CONFIG, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def charger_serie():
    df = pd.read_csv(FICHIER_SERIE, parse_dates=["ds"])
    return df.sort_values("ds").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def charger_rapport():
    return pd.read_csv(FICHIER_RAPPORT)


@st.cache_data(show_spinner=False)
def charger_evaluation():
    return pd.read_csv(FICHIER_EVAL)


@st.cache_data(show_spinner="Calcul de la prévision...")
def calculer_prevision():
    """Rejoue la prévision comme dans le notebook : rendements puis prix."""
    modele = charger_modele()
    df = charger_serie()
    source = df[["ds", "ret_log_ko"]].rename(columns={"ret_log_ko": "y"})
    futur = modele.make_future_dataframe(source, periods=HORIZON, n_historic_predictions=True)
    pred = modele.predict(futur)

    derniere_date = df["ds"].max()
    dernier_prix = float(df["y"].iloc[-1])
    ligne = pred[pred["ds"] == derniere_date].iloc[0]
    rendus = np.array([float(ligne[f"yhat{h}"]) for h in range(1, HORIZON + 1)])
    trajectoire = dernier_prix * np.exp(np.cumsum(rendus))
    return dict(date=derniere_date, prix=dernier_prix, trajectoire=trajectoire)


# ------------------------------------------------------------------ graphique
def graphique_prevision(df, rapport, horizon):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = df.tail(180)
    dates = pd.to_datetime(rapport["date_seance_prevue"])[:horizon]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.plot(hist["ds"], hist["y"], color="#1F5C4D", lw=1.3,
            label="Cours réalisé, 180 dernières séances")
    ax.fill_between(dates, rapport["borne_basse_usd"][:horizon],
                    rapport["borne_haute_usd"][:horizon],
                    color="#D9A441", alpha=0.32,
                    label="Intervalle empirique 2,5 % / 97,5 %")
    ax.plot(dates, rapport["prevision_adj_close_usd"][:horizon], color="#A4161A",
            marker="o", ms=3, lw=1.6, label="Prévision centrale")
    ax.axvline(dates.iloc[0], color="#888888", lw=0.8, ls=":")
    ax.set_ylabel("Cours ajusté (USD)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def afficher_figure(nom, legende):
    chemin = os.path.join(FIGURES, nom)
    if os.path.exists(chemin):
        st.image(chemin, caption=legende, width="stretch")


# ------------------------------------------------------------------ page
CSS_ENTETE = """
<style>
.entete-fono {
    background: #FFFFFF;
    border: 1px solid #E3E3E3;
    border-radius: 8px;
    padding: 20px 24px;
    margin: 0 0 18px;
}
.entete-fono h1, .entete-fono.compact h2 {
    margin: 0 0 9px;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-weight: 600;
    color: #1F1F1F;
}
.entete-fono h1 { font-size: clamp(1.4rem, 2.3vw, 1.8rem); line-height: 1.25; }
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
.entete-fono.compact {
    padding: 12px 18px;
    margin-bottom: 14px;
}
.entete-fono.compact h2 { margin: 0 0 2px; font-size: 1.12rem; }
.entete-fono.compact p { font-size: .83rem; line-height: 1.5; color: #6A6A6A; }
</style>
"""


def entete_page(titre, texte, consigne=None, compact=False):
    if compact:
        bloc = (f'<div class="entete-fono compact"><h2>{titre}</h2>'
                f'<p>{texte}</p></div>')
    else:
        consigne_html = f'<p class="consigne">{consigne}</p>' if consigne else ""
        bloc = (f'<div class="entete-fono"><h1>{titre}</h1>'
                f'<p>{texte}</p>{consigne_html}</div>')
    st.markdown(CSS_ENTETE + bloc, unsafe_allow_html=True)


def afficher_page_ko(entete=True):
    if entete:
        entete_page(
            "Le cours de Coca-Cola, vingt séances plus loin",
            "J'ai modélisé les rendements logarithmiques du cours avec "
            "NeuralProphet : 40 retards autorégressifs, 20 séances projetées, "
            "et une perte SmoothL1, moins sensible aux valeurs extrêmes qu'une "
            "erreur au carré. Le modèle chargé ici a été réentraîné sur toutes "
            "les séances disponibles jusqu'au 4 décembre 2026.",
            consigne="La projection et sa lecture détaillée sont dans l'onglet "
                     "Prévision des 20 séances.",
        )
    else:
        entete_page(
            "Cours de Coca-Cola",
            "NeuralProphet, 40 retards autorégressifs, 20 séances projetées.",
            compact=True,
        )

    if not os.path.exists(FICHIER_MODELE):
        st.error("Le modèle Coca-Cola est introuvable. Attendu : sorties/modeles/"
                 "KO_NeuralProphet_modele_final.np.")
        return

    config = charger_config()
    rapport = charger_rapport()
    evaluation = charger_evaluation()
    prevision = calculer_prevision()
    met = config["metriques_modele_evalue"]

    with st.sidebar:
        st.header("Modèle chargé")
        st.write("**NeuralProphet, autorégression**")
        st.write(f"Horizon : **{HORIZON} séances**")
        st.write(f"Perte : **{config['parametres']['loss_func']}**")
        st.write(f"Dernière séance : **{prevision['date'].strftime('%d/%m/%Y')}**")
        st.caption("Modèle final, réentraîné sur toutes les séances disponibles. "
                   "Pas de tendance ni de saisonnalité : une autorégression pure "
                   "sur les rendements logarithmiques.")

    # Écart entre le recalcul à l'ouverture et le rapport enregistré.
    ecart = float(np.max(np.abs(np.round(prevision["trajectoire"], 2)
                                - rapport["prevision_adj_close_usd"].to_numpy())))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dernière clôture", f"{prevision['prix']:.2f} USD",
              prevision["date"].strftime("%d/%m/%Y"))
    c2.metric("RMSE sur le test", f"{met['test_groupee']['RMSE']:.2f} USD",
              f"persistance : {met['test_persistance_RMSE']:.2f}")
    c3.metric("MAPE sur le test", f"{met['test_groupee']['MAPE_pct']:.2f} %",
              "erreur moyenne en %")
    c4.metric("Sens de variation", f"{met['test_groupee']['DIR_pct']:.1f} %",
              "50 % = hasard")

    onglet_prev, onglet_perf, onglet_modele = st.tabs(
        ["Prévision des 20 séances", "Ce que vaut le modèle", "Le modèle et ses réglages"])

    with onglet_prev:
        st.subheader("Les 20 prochaines séances")
        horizon = st.slider("Nombre de séances à afficher", 1, HORIZON, HORIZON)
        tableau = rapport.copy()
        tableau["prevision_adj_close_usd"] = np.round(prevision["trajectoire"], 2)[:HORIZON]
        tableau = tableau.iloc[:horizon]
        st.dataframe(
            tableau.rename(columns={
                "horizon_seances": "séance",
                "date_seance_prevue": "date",
                "prevision_adj_close_usd": "prévision (USD)",
                "borne_basse_usd": "borne basse (USD)",
                "borne_haute_usd": "borne haute (USD)",
                "variation_vs_veille_pct": "variation / veille (%)",
                "variation_cumulee_vs_derniere_cloture_pct": "variation cumulée (%)",
            }),
            hide_index=True, width="stretch",
        )
        st.caption("La prévision centrale est recalculée en chargeant le modèle, "
                   "pas lue dans un fichier. L'intervalle, lui, vient des erreurs "
                   "du modèle évalué sur validation et test, horizon par horizon : "
                   "c'est une fourchette observée, pas une garantie.")
        if ecart <= 0.01:
            st.success(f"Le calcul en direct retombe sur le rapport enregistré "
                       f"(écart maximal {ecart:.2f} USD). Le modèle est donc bien "
                       f"celui qui a produit les prévisions publiées.")
        else:
            st.warning(f"Le calcul en direct s'écarte du rapport enregistré de "
                       f"{ecart:.2f} USD. Vérifiez la version du modèle.")

        st.subheader("Le cours et sa projection")
        st.pyplot(graphique_prevision(charger_serie(), rapport, horizon),
                  width="stretch")
        st.caption("La ligne verticale marque la dernière séance connue. "
                   "L'intervalle s'élargit avec l'horizon, comme l'erreur.")

    with onglet_perf:
        st.subheader("Erreurs mesurées, par horizon")
        st.write(
            "Le modèle est jugé sur deux périodes qu'il n'a pas vues à "
            "l'entraînement : la validation (120 séances) et le test "
            "(60 séances, de septembre à décembre 2026). La colonne persistance "
            "donne l'erreur d'une méthode volontairement bête : répéter la "
            "dernière clôture. Si NeuralProphet ne fait pas mieux, autant "
            "savoir pourquoi."
        )
        st.dataframe(evaluation.rename(columns={
            "jeu": "jeu", "horizon": "horizon", "n_origines": "origines",
            "RMSE_modele": "RMSE modèle", "RMSE_persistance": "RMSE persistance",
            "MAPE_modele_pct": "MAPE modèle (%)", "MAPE_persistance_pct": "MAPE persistance (%)",
            "DIR_modele_pct": "sens (%)",
        }), hide_index=True, width="stretch")

        st.write(
            f"Sur le test, à 20 séances, le RMSE est de "
            f"{met['test_groupee']['RMSE']:.2f} USD contre "
            f"{met['test_persistance_RMSE']:.2f} pour la persistance : le gain est "
            f"mince. À l'horizon 1, les deux se valent presque. Le modèle suit "
            f"correctement le niveau du cours, mais il ne devine pas le sens de la "
            f"séance suivante mieux qu'une pièce de monnaie "
            f"({met['test_groupee']['DIR_pct']:.1f} %). C'est une limite connue de la "
            f"prévision financière."
        )

        afficher_figure("11_evaluation_1pas_val_test.png",
                        "Erreur à un pas, validation et test")
        afficher_figure("12_evaluation_RMSE_horizon.png",
                        "RMSE par horizon, du pas 1 au pas 20")
        afficher_figure("13_residus_test.png", "Résidus sur la période de test")

    with onglet_modele:
        st.subheader("Réglages retenus")
        p = config["parametres"]
        st.dataframe(pd.DataFrame({
            "réglage": ["configuration", "mode de la cible", "retards (n_lags)",
                        "prévisions simultanées", "perte", "époques",
                        "taille de lot", "saisonnalités", "changements de tendance"],
            "valeur": [str(v) for v in [config["configuration_retenue"], config["mode_cible"],
                       p["n_lags"], p["n_forecasts"], p["loss_func"], p["epochs"],
                       p["batch_size"], "aucune", p["n_changepoints"]]],
        }), hide_index=True, width="stretch")
        st.caption("Pas de tendance ni de saisonnalité : sur des rendements "
                   "quotidiens, elles n'ont rien apporté. Le modèle est une "
                   "autorégression pure, ce qui le rend simple à expliquer.")

        st.subheader("Ce que le réseau a appris")
        afficher_figure("16_poids_AR.png", "Poids des 40 retards autorégressifs")
        afficher_figure("15_composantes_modele_retenu.png",
                        "Composantes du modèle : autorégression et tendance")

        st.subheader("Deux formats de sauvegarde")
        st.write(
            "Le fichier .np contient l'objet NeuralProphet complet : "
            "configuration, échelles de normalisation et poids. C'est lui que "
            "charge l'application. Le fichier _checkpoint.pt ne contient que les "
            "tenseurs du module PyTorch interne, utilisable avec weights_only=True "
            "si l'on veut repartir d'un état sûr. Le .np vient d'ici et son "
            "empreinte est vérifiée : c'est la seule raison pour laquelle on "
            "accepte weights_only=False. Un fichier .np reçu d'ailleurs ne doit "
            "jamais être chargé de cette façon."
        )
        st.dataframe(pd.DataFrame({
            "fichier": ["KO_NeuralProphet_modele_final.np",
                        "KO_NeuralProphet_modele_final_checkpoint.pt"],
            "contenu": ["objet complet NeuralProphet",
                        "state_dict PyTorch et configuration simple"],
            "chargement": ["torch.load(weights_only=False), puis restore_trainer",
                           "torch.load(weights_only=True)"],
        }), hide_index=True, width="stretch")


if __name__ == "__main__":
    st.set_page_config(page_title="Cours de Coca-Cola", layout="wide")
    afficher_page_ko()
