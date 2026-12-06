"""Tableau de bord Streamlit : prévision du jour, suivi live, réentraînements, backtest, simulation.

L'application ne fait que LIRE les fichiers produits par le pipeline (data/ et artifacts/).
Elle ne dépend ni de torch ni de NeuralProphet : elle reste légère pour Streamlit Community Cloud.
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

# Palette catégorielle validée (ordre fixe) et couleurs d'état
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
WASH = "rgba(244,114,48,0.12)"  # orange (prévision) à ~10 % d'opacité
GRID = "rgba(128,128,128,0.18)"

st.set_page_config(page_title="KO : prévision et suivi du modèle", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------- lecture
@st.cache_data(ttl=600)
def read_csv(rel: str, dates: tuple[str, ...] = ()) -> pd.DataFrame | None:
    p = ART / rel
    if not p.exists():
        return None
    df = pd.read_csv(p)
    for c in dates:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce", utc=False, format="mixed")
    return df


@st.cache_data(ttl=600)
def read_json(rel: str) -> dict | None:
    p = ART / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data(ttl=600)
def prices() -> pd.DataFrame | None:
    p = ROOT / "data" / "raw" / "prices.csv"
    return pd.read_csv(p, index_col="date", parse_dates=["date"]) if p.exists() else None


def fig_layout(fig: go.Figure, title: str, ytitle: str, height: int = 420) -> go.Figure:
    fig.update_layout(title=title, height=height, hovermode="x unified", margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
                      yaxis_title=ytitle)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def missing(what: str, cmd: str) -> None:
    st.info(f"{what} pas encore disponible. Commande à lancer : `{cmd}`", icon="ℹ️")


px_raw = prices()
champ = read_json("champion.json")
mon = read_json("monitoring.json")
ledger = read_csv("ledger.csv", ("origin",))
ledger_ev = read_csv("ledger_eval.csv", ("origin", "target_date"))
history = read_csv("retrain_history.csv", ("date",))
data_meta = json.loads((ROOT / "data" / "raw" / "prices.meta.json").read_text()) \
    if (ROOT / "data" / "raw" / "prices.meta.json").exists() else {}

# --------------------------------------------------------------------------- en-tête
st.title("Coca-Cola (KO) : prévision du cours et de la volatilité")
st.caption("Prévisions à 1-5 séances : modèle champion choisi automatiquement parmi des baselines, "
           "NeuralProphet et des modèles GARCH ; contrôle de promotion par test de Diebold-Mariano. "
           "Outil pédagogique, pas un conseil en investissement.")

with st.sidebar:
    st.header("État du système")
    if champ:
        st.metric("Champion", f"{champ['mean']} + {champ['vol']}")
        st.write(f"Données jusqu'au : **{champ.get('cutoff', 'n/d')}** (coupure du dernier réentraînement)")
        st.write(f"Version MLflow : **{champ.get('version') or 'n/d'}**")
        st.caption(f"Moyenne : {champ.get('mean_reason', '')}")
        st.caption(f"Volatilité : {champ.get('vol_reason', '')}")
    else:
        st.write("Aucun champion : lancer `ko retrain`.")
    if data_meta:
        st.write(f"Dernière séance : **{data_meta.get('last')}**")
        st.caption(f"Empreinte des données : `{data_meta.get('sha256', '')[:12]}`")
    if mon:
        if mon["alerts"]:
            for a in mon["alerts"]:
                st.warning(a, icon="⚠️")
        else:
            st.success("Aucune alerte de surveillance", icon="✅")
    st.link_button("Expériences MLflow (DagsHub)", DAGSHUB)

tabs = st.tabs(["Prévision du jour", "Suivi live", "Réentraînements", "Backtest",
                "Le modèle s'améliore-t-il ?", "Méthode"])

# --------------------------------------------------------------------------- 1. prévision du jour
with tabs[0]:
    if ledger is None or ledger.empty or px_raw is None:
        missing("La prévision du jour", "ko daily")
    else:
        last_origin = ledger["origin"].max()
        today = ledger[ledger["origin"] == last_origin]
        ch = today[today["role"] == "champion"].sort_values("h")
        hist = px_raw["KO_Close"].dropna()
        hist = hist[hist.index <= last_origin]
        last = float(hist.iloc[-1])
        h1, hN = ch.iloc[0], ch.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Clôture du {last_origin:%d/%m/%Y}", f"{last:.2f} $")
        c2.metric(f"Prévision à {int(hN['h'])} séances", f"{hN['price']:.2f} $", f"{np.expm1(hN['mu']):+.2%}")
        c3.metric(f"Intervalle 90 % à {int(hN['h'])} séances", f"{hN['price_lo']:.2f} – {hN['price_hi']:.2f} $")
        c4.metric("VaR 95 % à 1 jour", f"{-np.expm1(h1['lo']):.2%}",
                  help="Perte journalière dépassée avec une probabilité de 5 % selon le modèle de volatilité.")

        n_days = st.select_slider("Historique affiché", options=[60, 120, 250, 500], value=120)
        recent = hist.iloc[-n_days:]
        future = pd.bdate_range(last_origin, periods=len(ch) + 1)[1:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(future) + list(future[::-1]),
                                 y=list(ch["price_hi"]) + list(ch["price_lo"][::-1]), fill="toself",
                                 fillcolor=WASH, line=dict(width=0), name="Intervalle 90 %", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=recent.index, y=recent.values, name="Cours de clôture",
                                 line=dict(color=C[0], width=2)))
        fig.add_trace(go.Scatter(x=[last_origin, *future], y=[last, *ch["price"]], name=f"Prévision ({ch['model'].iloc[0]})",
                                 line=dict(color=C[1], width=2, dash="dot"), mode="lines+markers",
                                 marker=dict(size=8)))
        st.plotly_chart(fig_layout(fig, "Cours de KO et prévision du champion", "USD"), width="stretch")
        show = ch[["h", "price", "price_lo", "price_hi", "mu", "sd"]].rename(columns={
            "h": "Horizon (séances)", "price": "Prévision ($)", "price_lo": "Borne basse 90 %",
            "price_hi": "Borne haute 90 %", "mu": "Log-rendement prévu", "sd": "Écart-type prévu"})
        st.dataframe(show.style.format({c: "{:.2f}" for c in show.columns[1:4]} |
                                       {"Log-rendement prévu": "{:+.4f}", "Écart-type prévu": "{:.4f}"}),
                     hide_index=True, width="stretch")
        with st.expander("Toutes les prévisions du jour (champion, baseline, challengers)"):
            st.dataframe(today[["model", "role", "h", "price", "price_lo", "price_hi"]].round(2),
                         hide_index=True, width="stretch")

# --------------------------------------------------------------------------- 2. suivi live
with tabs[1]:
    st.subheader("Prévisions enregistrées au jour le jour, comparées aux cours réalisés")
    st.caption("Chaque prévision est écrite dans le registre (artifacts/ledger.csv) au moment où elle est faite, "
               "puis jamais modifiée : c'est l'évaluation hors échantillon la plus honnête.")
    if ledger_ev is None or ledger_ev["y"].notna().sum() == 0:
        missing("Le suivi live (au moins une prévision échue)", "ko daily")
    else:
        hsel = st.radio("Horizon", [1, 2, 3, 4, 5], horizontal=True, index=0)
        ev = ledger_ev.dropna(subset=["y"])
        g = ev[(ev["role"] == "champion") & (ev["h"] == hsel)].sort_values("target_date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(g["target_date"]) + list(g["target_date"][::-1]),
                                 y=list(g["price_hi"]) + list(g["price_lo"][::-1]), fill="toself",
                                 fillcolor=WASH, line=dict(width=0), name="Intervalle 90 %", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=g["target_date"], y=g["realized_price"], name="Réalisé",
                                 line=dict(color=C[0], width=2)))
        fig.add_trace(go.Scatter(x=g["target_date"], y=g["price"], name="Prévu (champion)",
                                 line=dict(color=C[1], width=2, dash="dot")))
        st.plotly_chart(fig_layout(fig, f"Prévu vs réalisé, horizon {hsel} séance(s)", "USD"),
                        width="stretch")
        if mon and mon.get("performance"):
            perf = pd.DataFrame(mon["performance"])
            st.write("**Performance glissante** (MASE < 1 : meilleur que le naïf ; couverture visée 90 % ; "
                     "taux de dépassement VaR visé 5 %)")
            st.dataframe(perf.round(4), hide_index=True, width="stretch")
        if mon:
            d = mon["drift"]
            st.write(f"**Dérive des données** : test KS p = {d['ks_p']:.3f}, ratio de volatilité récente / "
                     f"référence = {d['vol_ratio']:.2f} → {'⚠️ dérive détectée' if d['drift'] else '✅ stable'}")

# --------------------------------------------------------------------------- 3. réentraînements
with tabs[2]:
    st.subheader("Historique des réentraînements et des décisions de promotion")
    if history is None or history.empty:
        missing("L'historique des réentraînements", "ko retrain")
    else:
        st.dataframe(history.sort_values("date", ascending=False), hide_index=True, width="stretch")
        if len(history) > 1:
            fig = go.Figure(go.Scatter(x=history["date"], y=history["champion_QLIKE"], mode="lines+markers",
                                       line=dict(color=C[0], width=2), marker=dict(size=8), name="QLIKE"))
            st.plotly_chart(fig_layout(fig, "QLIKE du champion de volatilité à chaque réentraînement (plus bas = mieux)",
                                       "QLIKE", 320), width="stretch")

# --------------------------------------------------------------------------- 4. backtest
with tabs[3]:
    summ = read_csv("backtest/summary.csv")
    meta = read_json("backtest/meta.json")
    if summ is None:
        missing("Le backtest", "ko backtest")
    else:
        st.subheader("Backtest glissant (rolling-origin) sur les dernières séances")
        if meta:
            st.caption(f"Test du {meta['test_start']} au {meta['test_end']} : {meta['n_folds']} fenêtres de "
                       f"{meta['test_size']} séances, {meta['n_origins']} origines, réestimation périodique, "
                       "aucune donnée future utilisée.")
        summ["mean"] = summ["model"].str.split("+").str[0]
        summ["vol"] = summ["model"].str.split("+").str[1]
        allh = summ[summ["h"] == "all"]
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Modèles de moyenne** (avec volatilité EWMA)")
            m = allh[allh["vol"] == "ewma"][["mean", "MASE", "MAE", "DirAcc"]].sort_values("MASE")
            st.dataframe(m.round(4), hide_index=True, width="stretch")
        with col2:
            st.write("**Modèles de volatilité** (avec moyenne nulle)")
            v = allh[allh["mean"] == "naive"][["vol", "QLIKE", "Coverage", "IntervalScore"]].sort_values("QLIKE")
            st.dataframe(v.round(4), hide_index=True, width="stretch")
        per_h = summ[(summ["h"] != "all") & (summ["vol"] == "ewma")].copy()
        per_h["h"] = per_h["h"].astype(int)
        fig = go.Figure()
        for i, (name, g) in enumerate(per_h.groupby("mean", sort=False)):
            fig.add_trace(go.Scatter(x=g["h"], y=g["MASE"], name=name, mode="lines+markers",
                                     line=dict(color=C[i % len(C)], width=2), marker=dict(size=8)))
        fig.add_hline(y=1, line=dict(color="gray", width=1, dash="dash"),
                      annotation_text="naïf (MASE = 1)", annotation_position="top left")
        fig.update_xaxes(dtick=1, title="Horizon (séances)")
        st.plotly_chart(fig_layout(fig, "MASE par horizon : sous 1 = meilleur que « demain = aujourd'hui »", "MASE"),
                        width="stretch")
        var = read_csv("backtest/var.csv")
        dm = read_csv("backtest/dm.csv")
        c1, c2 = st.columns(2)
        if var is not None:
            c1.write("**Backtest de la VaR 95 % à 1 jour** (Kupiec : fréquence ; Christoffersen : indépendance)")
            c1.dataframe(var[var["model"].str.startswith("naive+")].round(4), hide_index=True, width="stretch")
        if dm is not None:
            c2.write("**Tests de Diebold-Mariano** contre la référence (naïf pour la moyenne, EWMA pour la volatilité)")
            c2.dataframe(dm.round(4), hide_index=True, width="stretch")
        fold = read_csv("backtest/by_fold.csv")
        if fold is not None:
            with st.expander("Stabilité par fenêtre de test"):
                f = fold[(fold["h"] == "all") & (fold["model"].str.endswith("+ewma"))]
                st.dataframe(f.pivot(index="model", columns="fold", values="MASE").round(4), width="stretch")

# --------------------------------------------------------------------------- 5. simulation
with tabs[4]:
    st.subheader("Rejouer la boucle de réentraînement sur l'historique")
    st.caption("Chaque politique est rejouée séance par séance depuis 2019, sans données futures. "
               "On compare : jamais réentraîné (static), mensuel, hebdomadaire, hebdomadaire sur fenêtre "
               "glissante de 3 ans, et sélection champion / challenger (gate).")
    monthly = read_csv("replay/monthly.csv")
    rsum = read_csv("replay/summary.csv")
    tl = read_csv("replay/timeline.csv", ("date",))
    if monthly is None:
        missing("La simulation", "ko replay")
    else:
        kind = st.radio("Composant", ["vol", "mean"], horizontal=True,
                        format_func=lambda k: "Volatilité (QLIKE)" if k == "vol" else "Moyenne (MASE)")
        metric = "QLIKE" if kind == "vol" else "MASE"
        mk = monthly[monthly["kind"] == kind].copy()
        models = sorted(mk["model"].unique())
        if kind == "vol":
            fam = st.selectbox("Modèle", sorted({m.split("|")[0] for m in models if "|" in m}), index=0)
            keep = [m for m in models if m.startswith(fam + "|")] + ["vol:gate"]
        else:
            keep = st.multiselect("Modèles", models, default=[m for m in models if m.endswith("|weekly")][:3] + ["mean:gate"])
        roll = st.slider("Lissage (moyenne glissante, mois)", 1, 24, 12)
        fig = go.Figure()
        for i, name in enumerate(keep):
            g = mk[mk["model"] == name].sort_values("month")
            if g.empty:
                continue
            y = g[metric].rolling(roll, min_periods=max(1, roll // 2)).mean()
            fig.add_trace(go.Scatter(x=pd.to_datetime(g["month"]), y=y, name=name, mode="lines",
                                     line=dict(color=C[i % len(C)], width=2)))
        if kind == "mean":
            fig.add_hline(y=1, line=dict(color="gray", width=1, dash="dash"))
        st.plotly_chart(fig_layout(fig, f"{metric} mensuel, moyenne glissante sur {roll} mois (plus bas = mieux)",
                                   metric), width="stretch")
        if rsum is not None:
            st.write("**Sur toute la période**")
            cols = ["model", "QLIKE", "Coverage", "var_hit_rate", "kupiec_p", "christoffersen_p"] if kind == "vol" \
                else ["model", "MASE", "MAE"]
            st.dataframe(rsum[rsum["kind"] == kind][cols].sort_values(cols[1]).round(4), hide_index=True,
                         width="stretch")
        tests = read_csv("replay/tests.csv")
        if tests is not None:
            st.write("**Tests de Diebold-Mariano entre politiques** (p_a_better < 0,05 : la politique a fait "
                     "significativement mieux que b)")
            st.dataframe(tests[tests["kind"] == kind].round(4), hide_index=True, width="stretch")
        if tl is not None and not tl.empty:
            st.write("**Changements de champion décidés par le contrôle de promotion**")
            st.dataframe(tl[tl["kind"] == kind], hide_index=True, width="stretch")

# --------------------------------------------------------------------------- 6. méthode
with tabs[5]:
    readme = ROOT / "docs" / "METHODE.md"
    st.markdown(readme.read_text(encoding="utf-8") if readme.exists() else "Voir README.md.")
