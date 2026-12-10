"""Application Streamlit : analyse du cours de Coca-Cola (KO) et prévision par NeuralProphet.

L'application ne fait que LIRE les fichiers produits par le pipeline (data/ et artifacts/) :
ni torch ni NeuralProphet ne sont installés sur Streamlit Community Cloud.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DAGSHUB = "https://dagshub.com/AizG237/deeplearning_neural_prophet.experiments"

# Palette catégorielle validée, ordre fixe : 1 réel, 2 NeuralProphet, 3 naïf, puis autres modèles
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
WASH = "rgba(244,114,48,0.12)"
GRID = "rgba(128,128,128,0.18)"
NP_LABELS = {"np": "NeuralProphet (réglé)", "np_exog": "NeuralProphet + sous-jacents",
             "np_ens": "NeuralProphet (ensemble de 5 graines)", "np_default": "NeuralProphet (non réglé)",
             "np_level": "NeuralProphet sur le cours en niveau (notebook initial)",
             "chronos": "Chronos-Bolt (modèle fondation, zero-shot)", "naive": "Naïf (demain = aujourd'hui)",
             "drift": "Marche aléatoire avec dérive", "ma20": "Moyenne mobile 20 jours",
             "lstm": "LSTM", "nhits": "N-HiTS", "patchtst": "PatchTST", "tft": "TFT (Temporal Fusion Transformer)",
             "tft_exog": "TFT + sous-jacents", "dlinear": "DLinear",
             "chronos2": "Chronos-2 (zero-shot)", "chronos2_exog": "Chronos-2 + sous-jacents (zero-shot)",
             "timesfm": "TimesFM 2.5 (zero-shot)", "tirex": "TiRex (xLSTM, zero-shot)"}
# Famille d'architecture de chaque modèle de moyenne (comparaison « toutes architectures »)
FAMILY = {"naive": "Référence", "drift": "Référence", "ma20": "Référence",
          "np": "AR-Net (NeuralProphet)", "np_exog": "AR-Net (NeuralProphet)", "np_ens": "AR-Net (NeuralProphet)",
          "np_default": "AR-Net (NeuralProphet)", "np_level": "AR-Net (NeuralProphet)",
          "nhits": "MLP", "dlinear": "Linéaire", "lstm": "Récurrent (RNN)",
          "patchtst": "Transformer", "tft": "Transformer", "tft_exog": "Transformer",
          "chronos": "Fondation (zero-shot)", "chronos2": "Fondation (zero-shot)",
          "chronos2_exog": "Fondation (zero-shot)", "timesfm": "Fondation (zero-shot)", "tirex": "Fondation (zero-shot)"}
VOL_LABELS = {"aci": "conforme adaptatif (ACI)", "conformal": "conforme", "ewma": "EWMA", "garch": "GARCH(1,1)",
              "gjr_t": "GJR-GARCH-t", "har": "HAR-RV", "vol_lstm": "LSTM sur la volatilité réalisée"}

st.set_page_config(page_title="KO : prévision par NeuralProphet", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------- lecture
@st.cache_data(ttl=600)
def read_csv(rel: str, dates: tuple[str, ...] = ()) -> pd.DataFrame | None:
    p = ART / rel
    if not p.exists():
        return None
    df = pd.read_csv(p)
    for c in dates:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed")
    return df


@st.cache_data(ttl=600)
def read_json(rel: str) -> dict | None:
    p = ART / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data(ttl=600)
def prices() -> pd.DataFrame | None:
    p = ROOT / "data" / "raw" / "prices.csv"
    return pd.read_csv(p, index_col="date", parse_dates=["date"]) if p.exists() else None


def layout(fig: go.Figure, title: str, ytitle: str, height: int = 420, hover: str = "x unified") -> go.Figure:
    fig.update_layout(title=title, height=height, hovermode=hover, margin=dict(l=10, r=10, t=56, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
                      yaxis_title=ytitle)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch")


def table(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, hide_index=True, width="stretch", **kw)


def missing(what: str, cmd: str) -> None:
    st.info(f"{what} pas encore disponible. Commande : `{cmd}`", icon="ℹ️")


def label(m: str) -> str:
    return NP_LABELS.get(m, m)


px_raw = prices()
champ = read_json("champion.json")
mon = read_json("monitoring.json")
ledger = read_csv("ledger.csv", ("origin",))
ledger_ev = read_csv("ledger_eval.csv", ("origin", "target_date"))
history = read_csv("retrain_history.csv", ("date",))
meta_path = ROOT / "data" / "raw" / "prices.meta.json"
data_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

# --------------------------------------------------------------------------- en-tête
st.title("Coca-Cola (KO) : analyse du cours et prévision par NeuralProphet")
st.caption("Réseau AR-Net (NeuralProphet) sur les log-rendements, réglé par Optuna, intervalles par prédiction "
           "conforme, évalué par backtest glissant contre des références, d'autres architectures neuronales "
           "(LSTM, N-HiTS, PatchTST, TFT, DLinear) et des modèles fondation (Chronos, TimesFM, TiRex). "
           "Projet pédagogique : aucune recommandation d'investissement.")

with st.sidebar:
    st.header("Modèle servi")
    if champ:
        st.metric("Champion", f"{champ['mean']} + {champ['vol']}")
        st.write(f"Entraîné jusqu'au **{champ.get('cutoff', 'n/d')}**")
        st.write(f"Version MLflow : **{champ.get('version') or 'n/d'}** ({champ.get('registry', 'n/d')})")
        st.caption(champ.get("mean_reason", ""))
    if data_meta:
        st.write(f"Dernière séance : **{data_meta.get('last')}**")
        st.caption(f"Empreinte des données : `{data_meta.get('sha256', '')[:12]}`")
    if mon:
        for a in mon["alerts"]:
            st.warning(a, icon="⚠️")
        if not mon["alerts"]:
            st.success("Aucune alerte de surveillance", icon="✅")
    st.link_button("Expériences MLflow (DagsHub)", DAGSHUB)

tabs = st.tabs(["1. Analyse du cours", "2. Prévision NeuralProphet", "3. Dans le modèle", "4. Évaluation",
                "5. Suivi et réentraînement", "6. Compléments : volatilité", "Méthode"])

# =========================================================================== 1. EDA
with tabs[0]:
    eda = read_json("eda/summary.json")
    if eda is None or px_raw is None:
        missing("L'analyse du cours", "ko eda")
    else:
        c = st.columns(4)
        c[0].metric("Période", f"{eda['first'][:4]} – {eda['last'][:4]}", f"{eda['n']} séances", delta_color="off")
        c[1].metric("Cours", f"{eda['price_last']:.2f} $", f"{eda['price_last'] / eda['price_first'] - 1:+.0%} sur la période")
        c[2].metric("Volatilité annualisée", f"{eda['vol_ann']:.1%}")
        c[3].metric("Kurtosis en excès", f"{eda['excess_kurtosis']:.1f}", "loi normale : 0", delta_color="off")

        close = px_raw["KO_Close"].dropna()
        log_scale = st.toggle("Échelle logarithmique", value=False)
        fig = go.Figure(go.Scatter(x=close.index, y=close.values, name="Clôture", line=dict(color=C[0], width=2)))
        fig.update_yaxes(type="log" if log_scale else "linear")
        show(layout(fig, "Cours de clôture de KO (USD)", "USD"))

        col1, col2 = st.columns(2)
        with col1:
            roll = read_csv("eda/rolling_vol.csv", ("date",))
            if roll is not None:
                fig = go.Figure(go.Scatter(x=roll["date"], y=roll["vol21_ann"], name="21 jours",
                                           line=dict(color=C[0], width=2)))
                fig.update_yaxes(tickformat=".0%")
                show(layout(fig, "Volatilité glissante annualisée (21 séances) : grappes de volatilité", "", 360))
        with col2:
            hist = read_csv("eda/hist.csv")
            if hist is not None:
                fig = go.Figure()
                fig.add_trace(go.Bar(x=hist["z"], y=hist["density"], name="Rendements standardisés",
                                     marker_color=C[0], marker_line_width=0))
                fig.add_trace(go.Scatter(x=hist["z"], y=hist["normal"], name="Loi normale",
                                         line=dict(color=C[1], width=2)))
                fig.update_yaxes(type="log", range=[-4, 0])
                fig.update_layout(bargap=0.1)
                show(layout(fig, "Distribution des rendements (échelle log) : queues épaisses", "densité", 360))

        acf = read_csv("eda/acf.csv")
        if acf is not None:
            col1, col2 = st.columns(2)
            for col, key, ttl in [(col1, "acf_r", "ACF des rendements : peu de mémoire de la moyenne"),
                                  (col2, "acf_r2", "ACF des rendements au carré : la volatilité persiste")]:
                fig = go.Figure(go.Bar(x=acf["lag"], y=acf[key], marker_color=C[0], name="ACF", marker_line_width=0))
                band = float(acf["band"].iloc[0])
                for s_ in (band, -band):
                    fig.add_hline(y=s_, line=dict(color="gray", width=1, dash="dash"))
                fig.update_layout(bargap=0.35)
                fig.update_xaxes(title="retard (séances)")
                col.plotly_chart(layout(fig, ttl, "autocorrélation", 330, hover="closest"), width="stretch")

        st.write("**Tests statistiques**")
        tests = pd.DataFrame([
            ("ADF, log-cours (H0 : racine unitaire)", eda["adf_logprice_p"], "non stationnaire : modéliser les rendements"),
            ("KPSS, log-cours (H0 : stationnaire)", eda["kpss_logprice_p"], "confirme la non-stationnarité"),
            ("ADF, rendements", eda["adf_returns_p"], "stationnaires"),
            ("KPSS, rendements", eda["kpss_returns_p"], "stationnaires"),
            ("Jarque-Bera (H0 : normalité)", eda["jarque_bera_p"], "queues épaisses, asymétrie négative"),
            ("Ljung-Box rendements, 10 retards", eda["ljungbox_r_lag10_p"], "autocorrélation faible mais significative"),
            ("Ljung-Box rendements², 10 retards", eda["ljungbox_r2_lag10_p"], "grappes de volatilité"),
        ], columns=["Test", "p-value", "Lecture"])
        table(tests.style.format({"p-value": "{:.2e}"}))
        corr = read_csv("eda/corr.csv")
        if corr is not None:
            st.write("**Sous-jacents** : corrélation des rendements de KO avec ceux de PEP, XLP, S&P 500 et VIX, le même "
                     "jour (forte, mais inutilisable pour prévoir) et avec un jour de retard (ce que le modèle peut exploiter).")
            table(corr.rename(columns={"regressor": "Sous-jacent", "corr_same_day": "Même jour",
                                       "corr_lag1": "Veille"}).round(3))

# =========================================================================== 2. prévision
with tabs[1]:
    if ledger is None or ledger.empty or px_raw is None:
        missing("La prévision du jour", "ko daily")
    else:
        last_origin = ledger["origin"].max()
        today = ledger[ledger["origin"] == last_origin]
        ch = today[today["role"] == "champion"].sort_values("h")
        ref = today[today["model"] == "naive+ewma"].sort_values("h")
        hist = px_raw["KO_Close"].dropna()
        hist = hist[hist.index <= last_origin]
        last = float(hist.iloc[-1])
        h1, hN = ch.iloc[0], ch.iloc[-1]
        c = st.columns(4)
        c[0].metric(f"Clôture du {last_origin:%d/%m/%Y}", f"{last:.2f} $")
        c[1].metric(f"NeuralProphet à {int(hN['h'])} séances", f"{hN['price']:.2f} $", f"{np.expm1(hN['mu']):+.2%}")
        vol_name = VOL_LABELS.get(ch["vol"].iloc[0], ch["vol"].iloc[0])
        c[2].metric(f"Intervalle 90 % ({vol_name})", f"{hN['price_lo']:.2f} – {hN['price_hi']:.2f} $")
        c[3].metric("Perte à 1 jour dépassée 5 % du temps", f"{-np.expm1(h1['lo']):.2%}")

        n_days = st.select_slider("Historique affiché (séances)", options=[60, 120, 250, 500], value=120)
        recent = hist.iloc[-n_days:]
        future = pd.bdate_range(last_origin, periods=len(ch) + 1)[1:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(future) + list(future[::-1]), y=list(ch["price_hi"]) + list(ch["price_lo"][::-1]),
                                 fill="toself", fillcolor=WASH, line=dict(width=0), name=f"Intervalle 90 % ({vol_name})",
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=recent.index, y=recent.values, name="Cours de clôture", line=dict(color=C[0], width=2)))
        fig.add_trace(go.Scatter(x=[last_origin, *future], y=[last, *ch["price"]], name=f"NeuralProphet ({ch['model'].iloc[0]})",
                                 line=dict(color=C[1], width=2), mode="lines+markers", marker=dict(size=8)))
        if not ref.empty:
            fig.add_trace(go.Scatter(x=[last_origin, *future], y=[last, *ref["price"]], name="Référence : naïf",
                                     line=dict(color=C[2], width=2, dash="dot")))
        show(layout(fig, "Cours de KO et prévision de NeuralProphet pour les 5 prochaines séances", "USD"))
        st.caption("Lecture honnête : sur le backtest, NeuralProphet ne bat pas significativement la référence naïve "
                   "pour la moyenne (onglet 4). La prévision centrale est donc proche du dernier cours ; la valeur du "
                   "modèle tient surtout à des intervalles calibrés.")
        tbl = ch[["h", "price", "price_lo", "price_hi", "mu"]].rename(columns={
            "h": "Horizon", "price": "Prévision ($)", "price_lo": "Borne basse 90 %", "price_hi": "Borne haute 90 %",
            "mu": "Log-rendement cumulé prévu"})
        table(tbl.style.format({"Prévision ($)": "{:.2f}", "Borne basse 90 %": "{:.2f}", "Borne haute 90 %": "{:.2f}",
                                "Log-rendement cumulé prévu": "{:+.4f}"}))
        with st.expander("Prévisions du jour de toutes les variantes"):
            table(today[["model", "role", "h", "price", "price_lo", "price_hi"]].round(2))

# =========================================================================== 3. dans le modèle
with tabs[2]:
    npsum = read_json("neuralprophet/summary.json")
    if npsum is None:
        missing("L'analyse du modèle", "ko analyze")
    else:
        st.subheader(f"Modèle servi : {label(npsum['model'])}")
        p = npsum["params"]
        c = st.columns(5)
        c[0].metric("Retards (n_lags)", p.get("n_lags"))
        c[1].metric("Couches AR-Net", p.get("ar_layers"))
        c[2].metric("Learning rate", f"{float(p.get('learning_rate', 0)):.4f}")
        c[3].metric("Régularisation AR", f"{float(p.get('ar_reg', 0) or 0):.4f}")
        c[4].metric("Époques (early stopping)", p.get("epochs_run"))

        lc = read_csv("neuralprophet/learning_curve.csv")
        if lc is not None:
            fig = go.Figure()
            for i, (col, name) in enumerate([("Loss", "Perte d'entraînement"), ("Loss_val", "Perte de validation")]):
                if col in lc:
                    g = lc[lc["seed"] == 0]
                    fig.add_trace(go.Scatter(x=g["epoch"], y=g[col], name=name, line=dict(color=C[i], width=2)))
            fig.update_xaxes(title="époque")
            show(layout(fig, "Courbes d'apprentissage (early stopping sur la validation)", "perte (MAE normalisée)", 340))

        col1, col2 = st.columns(2)
        sal = read_csv("neuralprophet/lag_saliency.csv")
        if sal is not None:
            hsel = col1.radio("Horizon de la saillance", sorted(sal["h"].unique()), horizontal=True)
            g = sal[sal["h"] == hsel].sort_values("lag")
            fig = go.Figure(go.Bar(x=g["lag"], y=g["attribution"], marker_color=C[1], marker_line_width=0, name="saillance"))
            fig.update_xaxes(title="retard (séances avant l'origine)")
            fig.update_layout(bargap=0.3)
            col1.plotly_chart(layout(fig, f"Influence de chaque retard sur la prévision à {hsel} séance(s)",
                                     "saillance", 360, hover="closest"), width="stretch")
        perm = read_csv("neuralprophet/exog_permutation.csv")
        if perm is not None:
            g = perm.sort_values("importance_pct")
            fig = go.Figure(go.Bar(x=g["importance_pct"], y=g["regressor"], orientation="h", marker_color=C[1],
                                   marker_line_width=0, name="importance"))
            fig.update_xaxes(title="hausse de l'erreur quand on mélange le régresseur (%)")
            fig.update_layout(bargap=0.4)
            col2.plotly_chart(layout(fig, "Importance des sous-jacents (permutation sur la validation)", "", 360,
                                     hover="closest"), width="stretch")
            col2.caption("Proche de 0 : le réseau n'en tire presque rien. Négatif : le mélanger ne dégrade pas la prévision.")

        tr = read_csv("tuning/trials_np.csv")
        best = read_json("tuning/best_np.json")
        seeds = read_csv("tuning/seeds_np.csv")
        col1, col2 = st.columns(2)
        if tr is not None:
            fig = go.Figure(go.Scatter(x=tr["number"], y=tr["value"], mode="markers", marker=dict(size=10, color=C[1]),
                                       name="essai", text=tr.filter(like="params_").astype(str).agg(", ".join, axis=1),
                                       hovertemplate="essai %{x}<br>MASE %{y:.3f}<br>%{text}<extra></extra>"))
            fig.add_hline(y=1, line=dict(color="gray", width=1, dash="dash"), annotation_text="naïf",
                          annotation_position="top left")
            fig.update_xaxes(title="essai Optuna")
            col1.plotly_chart(layout(fig, "Recherche d'hyperparamètres (Optuna, fenêtre de validation)", "MASE",
                                     340, hover="closest"), width="stretch")
            if best:
                col1.caption(f"Meilleur essai : MASE {best['best_val_MASE']:.3f} sur la validation "
                             f"({best['validation'][0]} → {best['validation'][1]}), avant la période de test.")
        seeds0 = read_csv("tuning/seeds_np_default.csv")
        if seeds is not None:
            fig = go.Figure()
            for i, (df_, name) in enumerate([(seeds0, "configuration initiale"), (seeds, "configuration réglée")]):
                if df_ is not None:
                    fig.add_trace(go.Scatter(x=[name] * len(df_), y=df_["val_MASE"], mode="markers", name=name,
                                             marker=dict(size=10, color=C[[6, 1][i]]),
                                             text=df_["seed"].astype(str), hovertemplate="graine %{text}<br>MASE %{y:.3f}"))
            fig.add_hline(y=1, line=dict(color="gray", width=1, dash="dash"))
            col2.plotly_chart(layout(fig, "Sensibilité à la graine d'initialisation (5 graines)", "MASE",
                                     340, hover="closest"), width="stretch")
            col2.caption(f"Écart-type entre graines : {seeds['val_MASE'].std():.3f}. Un gain inférieur à cet écart "
                         "n'est pas fiable : d'où l'ensemble de graines (np_ens).")
        vh = read_csv("neuralprophet/validation_h1.csv", ("date",))
        if vh is not None:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=vh["date"], y=vh["actual_r1"], name="Rendement réalisé", line=dict(color=C[0], width=1)))
            fig.add_trace(go.Scatter(x=vh["date"], y=vh["pred_r1"], name="Rendement prévu (h=1)", line=dict(color=C[1], width=2)))
            fig.update_yaxes(tickformat=".1%")
            show(layout(fig, "Validation : rendement prévu à 1 jour contre rendement réalisé", "log-rendement", 340))
            st.caption("Le réseau prévoit des rendements d'amplitude bien plus faible que les rendements réalisés : "
                       "c'est le comportement attendu d'un modèle bien régularisé face à un signal très bruité.")

# =========================================================================== 4. évaluation
with tabs[3]:
    summ = read_csv("backtest/summary.csv")
    meta = read_json("backtest/meta.json")
    if summ is None:
        missing("L'évaluation", "ko backtest")
    else:
        if meta:
            st.caption(f"Backtest glissant du {meta['test_start']} au {meta['test_end']} : {meta['n_origins']} origines, "
                       f"{meta['n_folds']} fenêtres de {meta['test_size']} séances. À chaque origine, le modèle ne voit "
                       "que le passé ; NeuralProphet est ré-entraîné périodiquement. Ces séances n'ont servi à aucun choix.")
        summ["mean"] = summ["model"].str.split("+").str[0]
        summ["vol"] = summ["model"].str.split("+").str[1]
        allh = summ[(summ["h"] == "all") & (summ["vol"] == "ewma")]
        dm = read_csv("backtest/dm.csv")
        tab = allh[["mean", "MASE", "MAE", "RMSE", "DirAcc"]].copy()
        if dm is not None:
            pm = dm[dm["loss"] == "ae"].assign(mean=lambda d: d["a"].str.split("+").str[0])[["mean", "p_a_better"]]
            tab = tab.merge(pm, on="mean", how="left")
        tab.insert(0, "Modèle", tab["mean"].map(label))
        tab.insert(1, "Famille", tab["mean"].map(FAMILY).fillna(""))
        tab = tab.drop(columns="mean").sort_values("MASE").rename(columns={
            "DirAcc": "Exactitude directionnelle", "p_a_better": "p (DM, meilleur que le naïf)"})
        st.subheader("Prévision du rendement cumulé à 1-5 séances")
        table(tab.style.format(precision=4))
        st.caption("MASE = erreur du modèle / erreur du naïf : sous 1, le modèle fait mieux que « demain = aujourd'hui ». "
                   "La p-value du test de Diebold-Mariano indique si l'écart est significatif.")

        per_h = summ[(summ["h"] != "all") & (summ["vol"] == "ewma")].copy()
        per_h["h"] = per_h["h"].astype(int)
        order = ["naive", "np", "np_ens", "np_exog", "chronos", "np_default", "drift", "np_level", "lstm", "nhits",
                 "patchtst", "tft", "tft_exog", "dlinear", "chronos2", "chronos2_exog", "timesfm", "tirex", "ma20"]
        shown = st.multiselect("Modèles affichés", [m for m in order if m in set(per_h["mean"])],
                               default=[m for m in ["naive", "np", "np_ens", "np_exog", "chronos"] if m in set(per_h["mean"])],
                               format_func=label)
        fig = go.Figure()
        for m in shown:
            g = per_h[per_h["mean"] == m].sort_values("h")
            fig.add_trace(go.Scatter(x=g["h"], y=g["MASE"], name=label(m), mode="lines+markers",
                                     line=dict(color=C[order.index(m) % len(C)], width=2), marker=dict(size=8)))
        fig.update_xaxes(dtick=1, title="horizon (séances)")
        show(layout(fig, "MASE par horizon (1 = naïf)", "MASE"))

        fam = tab.dropna(subset=["Famille"])
        fam = fam[fam["Famille"] != ""]
        if fam["Famille"].nunique() > 3:
            st.subheader("Toutes architectures confondues")
            best = (fam.sort_values("MASE").groupby("Famille", as_index=False).first()
                    [["Famille", "Modèle", "MASE", "p (DM, meilleur que le naïf)"]].sort_values("MASE"))
            fig = go.Figure(go.Bar(x=best["MASE"] - 1, y=best["Famille"] + " : " + best["Modèle"], orientation="h",
                                   base=1, marker_color=[C[2] if f == "Référence" else C[1] for f in best["Famille"]],
                                   hovertemplate="%{y}<br>MASE %{x:.4f}<extra></extra>"))
            fig.add_vline(x=1, line=dict(color="gray", dash="dot"))
            fig.update_yaxes(autorange="reversed")
            show(layout(fig, "Meilleur modèle de chaque famille : MASE (1 = naïf, plus bas = mieux)", "", 380,
                        hover="closest"))
            table(best.style.format(precision=4))
            st.caption("Même protocole pour tous : fenêtre de validation commune pour le réglage (Optuna), puis "
                       "backtest glissant sur les mêmes séances. Si aucune architecture (MLP, réseau récurrent, "
                       "Transformer, modèle fondation) ne bat significativement le naïf, la conclusion ne tient pas "
                       "à NeuralProphet : elle tient au caractère quasi imprévisible du rendement moyen.")

        abl = read_csv("backtest/ablation.csv")
        if abl is not None:
            st.subheader("Étude d'ablation : l'effet de chaque choix de conception")
            a = abl[["comparaison", "mean_diff", "stat", "p_a_better", "p_two_sided"]].rename(columns={
                "mean_diff": "écart d'erreur moyen", "stat": "statistique DM",
                "p_a_better": "p (le premier est meilleur)", "p_two_sided": "p bilatérale"})
            table(a.style.format(precision=4))

        st.subheader("Intervalles de prévision à 90 %")
        iv = summ[(summ["h"] == "all") & (summ["mean"] == "np")][["vol", "Coverage", "IntervalScore", "QLIKE"]]
        var = read_csv("backtest/var.csv")
        if var is not None:
            iv = iv.merge(var.assign(vol=var["model"].str.split("+").str[1])[var["model"].str.startswith("np+")]
                          [["vol", "hit_rate", "kupiec_p", "christoffersen_p"]], on="vol", how="left")
        table(iv.rename(columns={"vol": "Intervalle", "Coverage": "Couverture (visée 90 %)",
                                 "hit_rate": "Dépassements VaR 95 % (visé 5 %)"}).sort_values("QLIKE").style.format(precision=4))
        st.caption("« conformal » : intervalle conforme calibré une fois sur la validation (split conformal) ; il "
                   "sous-couvre quand la volatilité change. « aci » : inférence conforme adaptative (Gibbs & Candès, 2021), "
                   "la largeur est corrigée en ligne à chaque échéance réalisée (pas γ = 0,05 fixé a priori). Les autres "
                   "combinent la prévision de NeuralProphet avec un modèle de volatilité.")
        fold = read_csv("backtest/by_fold.csv")
        if fold is not None:
            with st.expander("Stabilité par fenêtre de test (MASE)"):
                f = fold[(fold["h"] == "all") & (fold["model"].str.endswith("+ewma"))]
                pv = f.pivot(index="model", columns="fold", values="MASE")
                pv.index = [label(i.split("+")[0]) for i in pv.index]
                st.dataframe(pv.round(3), width="stretch")

# =========================================================================== 5. suivi
with tabs[4]:
    st.caption("Complément MLOps : prévisions enregistrées chaque jour (registre en ajout seul), comparées aux cours "
               "réalisés ; réentraînement hebdomadaire avec contrôle de promotion entre variantes de NeuralProphet.")
    if ledger_ev is not None and ledger_ev["y"].notna().any():
        hsel = st.radio("Horizon", [1, 2, 3, 4, 5], horizontal=True)
        ev = ledger_ev.dropna(subset=["y"])
        g = ev[(ev["role"] == "champion") & (ev["h"] == hsel)].sort_values("target_date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(g["target_date"]) + list(g["target_date"][::-1]),
                                 y=list(g["price_hi"]) + list(g["price_lo"][::-1]), fill="toself", fillcolor=WASH,
                                 line=dict(width=0), name="Intervalle 90 %", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=g["target_date"], y=g["realized_price"], name="Réalisé", line=dict(color=C[0], width=2)))
        fig.add_trace(go.Scatter(x=g["target_date"], y=g["price"], name="Prévu", line=dict(color=C[1], width=2)))
        show(layout(fig, f"Prévu contre réalisé, horizon {hsel}", "USD"))
        if mon and mon.get("performance"):
            table(pd.DataFrame(mon["performance"]).round(4))
    else:
        missing("Le suivi live (au moins une prévision échue)", "ko daily")
    if mon:
        d = mon["drift"]
        st.write(f"**Dérive des rendements** : KS p = {d['ks_p']:.3f}, volatilité récente / référence = "
                 f"{d['vol_ratio']:.2f} → {'⚠️ dérive' if d['drift'] else '✅ stable'}")
    if history is not None and not history.empty:
        st.write("**Historique des réentraînements**")
        table(history.sort_values("date", ascending=False))

# =========================================================================== 6. volatilité
with tabs[5]:
    st.caption("Complément : la moyenne d'un rendement est peu prévisible, sa variance l'est. Modèles de volatilité "
               "classiques, un LSTM sur la volatilité réalisée, et simulation de la boucle de réentraînement sur 2019-2026.")
    summ = read_csv("backtest/summary.csv")
    var = read_csv("backtest/var.csv")
    if summ is not None:
        v = summ[(summ["h"] == "all") & summ["model"].str.startswith("naive+")][["model", "QLIKE", "Coverage", "IntervalScore"]]
        if var is not None:
            v = v.merge(var[["model", "hit_rate", "kupiec_p", "christoffersen_p"]], on="model", how="left")
        v.insert(0, "Modèle", v["model"].str.split("+").str[1].map(lambda x: VOL_LABELS.get(x, x)))
        table(v.drop(columns="model").sort_values("QLIKE").round(4))
        abl = read_csv("backtest/ablation.csv")
        if abl is not None and abl["loss"].eq("qlike").any():
            st.write("**Le réseau bat-il les modèles économétriques ?** (Diebold-Mariano sur la QLIKE)")
            q = abl[abl["loss"] == "qlike"][["comparaison", "mean_diff", "stat", "p_a_better", "p_two_sided"]]
            table(q.rename(columns={"mean_diff": "écart de QLIKE", "stat": "statistique DM",
                                    "p_a_better": "p (le LSTM est meilleur)", "p_two_sided": "p bilatérale"}).round(4))
    monthly = read_csv("replay/monthly.csv")
    tests = read_csv("replay/tests.csv")
    if monthly is not None:
        mk = monthly[monthly["kind"] == "vol"]
        fam = st.selectbox("Modèle de volatilité", sorted({m.split("|")[0] for m in mk["model"] if "|" in m}))
        keep = [m for m in sorted(mk["model"].unique()) if m.startswith(fam + "|")] + ["vol:gate"]
        roll = st.slider("Lissage (mois)", 1, 24, 12)
        fig = go.Figure()
        for i, name in enumerate(keep):
            g = mk[mk["model"] == name].sort_values("month")
            fig.add_trace(go.Scatter(x=pd.to_datetime(g["month"]), y=g["QLIKE"].rolling(roll, min_periods=1).mean(),
                                     name=name, line=dict(color=C[i % len(C)], width=2)))
        show(layout(fig, "Simulation : QLIKE mensuelle selon la politique de réentraînement (plus bas = mieux)", "QLIKE"))
        if tests is not None:
            table(tests.round(4))

# =========================================================================== méthode
with tabs[6]:
    doc = ROOT / "docs" / "METHODE.md"
    st.markdown(doc.read_text(encoding="utf-8") if doc.exists() else "Voir README.md.")
