"""Surveillance : performance glissante des prévisions live et dérive des données.

Performance : MASE, couverture, QLIKE et dépassements de VaR sur les 20 / 60 dernières origines.
Dérive des données : test de Kolmogorov-Smirnov entre les rendements récents et une référence
(~3 ans), et ratio de volatilité récente / volatilité de référence (changement de régime).
Une alerte demande un réentraînement anticipé.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
from scipy import stats

from .config import ARTIFACTS
from .evaluation import add_losses, compare, kupiec

MONITORING = ARTIFACTS / "monitoring.json"


def data_drift(data: pd.DataFrame, cfg: dict) -> dict:
    m = cfg["monitoring"]
    recent = data["r"].iloc[-m["drift_recent_days"]:]
    ref = data["r"].iloc[-(m["drift_ref_days"] + m["drift_recent_days"]): -m["drift_recent_days"]]
    ks = stats.ks_2samp(recent, ref)
    vol_ratio = float(recent.std() / ref.std())
    return {"ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue), "vol_ratio": vol_ratio,
            "drift": bool(ks.pvalue < m["drift_alpha"] or vol_ratio > 1.5 or vol_ratio < 0.5)}


def live_performance(ev: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    alpha = float(cfg["forecast"]["alpha"])
    ev = add_losses(ev.dropna(subset=["y"]), alpha)
    rows = []
    for model, g in ev.groupby("model"):
        origins = np.sort(g["origin"].unique())
        for w in cfg["monitoring"]["windows"]:
            gw = g[g["origin"].isin(origins[-w:])]
            h1 = gw[gw["h"] == 1]
            k = kupiec((h1["y"] < h1["lo"]).to_numpy(), alpha / 2)
            rows.append({"model": model, "role": g["role"].iloc[-1], "window": w,
                         "n_origins": int(gw["origin"].nunique()),
                         "MASE": gw["ae"].mean() / gw["y"].abs().mean() if gw["y"].abs().sum() else np.nan,
                         "Coverage": gw["inside"].mean(), "QLIKE": gw["qlike"].mean(),
                         "var_hit_rate": k["rate"], "kupiec_p": k["p_value"]})
    return pd.DataFrame(rows)


def check(data: pd.DataFrame, ev: pd.DataFrame, cfg: dict) -> dict:
    alpha_dm = cfg["promotion"]["dm_alpha"]
    perf = live_performance(ev, cfg) if not ev.empty and ev["y"].notna().any() else pd.DataFrame()
    drift = data_drift(data, cfg)
    alerts = []
    if drift["drift"]:
        alerts.append(f"dérive des données (KS p={drift['ks_p']:.4f}, ratio de volatilité {drift['vol_ratio']:.2f})")
    if not perf.empty:
        champ = perf[(perf["role"] == "champion") & (perf["window"] == max(cfg["monitoring"]["windows"]))]
        for _, r in champ.iterrows():
            if r["n_origins"] >= 20 and r["Coverage"] < 0.8:
                alerts.append(f"couverture du champion {r['Coverage']:.0%} < 80 %")
            if r["n_origins"] >= 20 and pd.notna(r["kupiec_p"]) and r["kupiec_p"] < 0.05:
                alerts.append(f"VaR du champion mal calibrée (Kupiec p={r['kupiec_p']:.3f})")
        ev_ok = add_losses(ev.dropna(subset=["y"]), float(cfg["forecast"]["alpha"]))
        champs = ev_ok.loc[ev_ok["role"] == "champion", "model"].unique()
        ref_spec = f"{cfg['promotion'].get('reference', 'naive')}+ewma"
        if len(champs) and (ev_ok["model"] == ref_spec).any():
            sub = ev_ok[(ev_ok["role"] == "champion") | (ev_ok["model"] == ref_spec)].copy()
            sub["model"] = np.where(sub["role"] == "champion", "champion", "reference")
            t = compare(sub, "reference", "champion", "ae", int(cfg["forecast"]["horizon"]), 1)
            if pd.notna(t["p_a_better"]) and t["p_a_better"] < alpha_dm:
                alerts.append(f"le naïf bat significativement le champion (DM p={t['p_a_better']:.3f})")
    report = {"checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "last_data": str(data.index[-1].date()), "drift": drift, "alerts": alerts,
              "retrain_now": bool(alerts), "performance": perf.to_dict(orient="records")}
    MONITORING.parent.mkdir(parents=True, exist_ok=True)
    MONITORING.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return report
