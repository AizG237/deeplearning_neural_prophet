"""Analyse exploratoire du cours de KO : ce que les données disent avant toute modélisation.

- stationnarité : ADF et KPSS sur le log-cours et sur les log-rendements ;
- distribution des rendements : moments, queues épaisses (kurtosis), test de Jarque-Bera ;
- dépendance : ACF des rendements (prévisibilité de la moyenne) et des rendements au carré
  (grappes de volatilité), tests de Ljung-Box ;
- volatilité glissante annualisée ;
- corrélation avec les sous-jacents, le jour même et avec un jour de retard (seul le passé est utilisable).
Les résultats sont écrits dans artifacts/eda/ et affichés par l'application.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .config import ARTIFACTS, load_config
from .data import build_dataset, clean_symbol

EDA_DIR = ARTIFACTS / "eda"


def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    x = np.asarray(x, float) - np.mean(x)
    denom = np.dot(x, x)
    return np.array([np.dot(x[k:], x[: len(x) - k]) / denom for k in range(nlags + 1)])


def run(cfg: dict | None = None) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller, kpss

    cfg = cfg or load_config()
    d = build_dataset(cfg=cfg)
    r = d["r"]
    logp = np.log(d["adj"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS avertit quand la p-value sort de sa table
        tests = {
            "adf_logprice_p": float(adfuller(logp, autolag="AIC")[1]),
            "kpss_logprice_p": float(kpss(logp, regression="ct", nlags="auto")[1]),
            "adf_returns_p": float(adfuller(r, autolag="AIC")[1]),
            "kpss_returns_p": float(kpss(r, regression="c", nlags="auto")[1]),
        }
    lb_r = acorr_ljungbox(r, lags=[5, 10, 20], return_df=True)["lb_pvalue"]
    lb_r2 = acorr_ljungbox(r ** 2, lags=[5, 10, 20], return_df=True)["lb_pvalue"]
    jb = stats.jarque_bera(r)
    summary = {
        "first": str(d.index[0].date()), "last": str(d.index[-1].date()), "n": int(len(d)),
        "price_first": float(d["close"].iloc[0]), "price_last": float(d["close"].iloc[-1]),
        "return_mean_ann": float(r.mean() * 252), "vol_ann": float(r.std() * np.sqrt(252)),
        "skew": float(stats.skew(r)), "excess_kurtosis": float(stats.kurtosis(r)),
        "jarque_bera_p": float(jb.pvalue), "worst_day": float(r.min()), "best_day": float(r.max()),
        "worst_day_date": str(r.idxmin().date()), "best_day_date": str(r.idxmax().date()),
        **tests,
        **{f"ljungbox_r_lag{k}_p": float(v) for k, v in lb_r.items()},
        **{f"ljungbox_r2_lag{k}_p": float(v) for k, v in lb_r2.items()},
    }
    nlags = 30
    band = 1.96 / np.sqrt(len(r))
    acf_df = pd.DataFrame({"lag": np.arange(1, nlags + 1), "acf_r": acf(r, nlags)[1:],
                           "acf_r2": acf(r ** 2, nlags)[1:], "band": band})
    roll = pd.DataFrame({"vol21_ann": r.rolling(21).std() * np.sqrt(252),
                         "vol63_ann": r.rolling(63).std() * np.sqrt(252)}).dropna()
    # histogramme des rendements standardisés vs loi normale
    z = (r - r.mean()) / r.std()
    edges = np.linspace(-6, 6, 61)
    counts, _ = np.histogram(z.clip(-6, 6), bins=edges)
    centers = (edges[1:] + edges[:-1]) / 2
    hist = pd.DataFrame({"z": centers, "density": counts / counts.sum() / np.diff(edges),
                         "normal": stats.norm.pdf(centers)})
    exog = [f"r_{clean_symbol(s)}" for s in cfg["data"]["exog"]]
    corr = pd.DataFrame({"regressor": [c[2:] for c in exog],
                         "corr_same_day": [float(r.corr(d[c])) for c in exog],
                         "corr_lag1": [float(r.corr(d[c].shift(1))) for c in exog]})
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    (EDA_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    acf_df.to_csv(EDA_DIR / "acf.csv", index=False)
    roll.to_csv(EDA_DIR / "rolling_vol.csv")
    hist.to_csv(EDA_DIR / "hist.csv", index=False)
    corr.to_csv(EDA_DIR / "corr.csv", index=False)
    print(json.dumps(summary, indent=2))
    return summary
