"""Collecte, instantané reproductible et préparation des données.

Les cours sont téléchargés une fois (`ko update-data`) puis figés dans data/raw/prices.csv,
avec une empreinte SHA-256 dans prices.meta.json. Aucun calcul ne relit Yahoo directement :
chaque expérience MLflow enregistre l'empreinte des données utilisées.

Tout est modélisé en log-rendements des cours ajustés (dividendes inclus). Le cours brut
(`close`) sert seulement à afficher les prévisions en dollars : les cours ajustés passés
changent à chaque dividende, les rendements non.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from .config import DATA_DIR, load_config

RAW_DIR = DATA_DIR / "raw"
PRICES = RAW_DIR / "prices.csv"  # texte : git ne stocke que les lignes modifiées
META = RAW_DIR / "prices.meta.json"
SNAPSHOTS = DATA_DIR / "snapshots"


def clean_symbol(symbol: str) -> str:
    return symbol.replace("^", "")


def download(cfg: dict | None = None) -> pd.DataFrame:
    import yfinance as yf

    cfg = cfg or load_config()
    ticker, exog = cfg["data"]["ticker"], list(cfg["data"]["exog"])
    raw = yf.download([ticker, *exog], start=cfg["data"]["start"], auto_adjust=False,
                      progress=False, threads=False)
    if raw is None or raw.empty:
        raise RuntimeError("Téléchargement Yahoo Finance vide")
    out = pd.DataFrame(index=pd.DatetimeIndex(pd.to_datetime(raw.index).tz_localize(None), name="date"))
    for field in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        out[f"{ticker}_{field.replace(' ', '')}"] = raw[(field, ticker)].to_numpy()
    for sym in exog:
        out[f"{clean_symbol(sym)}_AdjClose"] = raw[("Adj Close", sym)].to_numpy()
    out = out.dropna(subset=[f"{ticker}_AdjClose"]).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    exog_cols = [f"{clean_symbol(s)}_AdjClose" for s in exog]
    out[exog_cols] = out[exog_cols].ffill()
    return out


def fingerprint(df: pd.DataFrame) -> str:
    canon = df.round(6).to_csv(lineterminator="\n").encode()
    return hashlib.sha256(canon).hexdigest()


def save_snapshot(df: pd.DataFrame) -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    sha = fingerprint(df)
    meta = {
        "sha256": sha,
        "rows": int(len(df)),
        "first": str(df.index.min().date()),
        "last": str(df.index.max().date()),
        "columns": list(df.columns),
        "downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    df.to_csv(PRICES, float_format="%.6f", lineterminator="\n")
    df.to_parquet(SNAPSHOTS / f"{meta['last']}_{sha[:8]}.parquet")  # historique local, non versionné
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def update_data(cfg: dict | None = None) -> dict:
    return save_snapshot(download(cfg))


def load_raw() -> pd.DataFrame:
    if not PRICES.exists():
        raise FileNotFoundError(f"{PRICES} absent : lancez `ko update-data`")
    return pd.read_csv(PRICES, index_col="date", parse_dates=["date"])


def data_meta() -> dict:
    return json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}


def build_dataset(raw: pd.DataFrame | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Table de modélisation : une ligne par séance, rendements et volatilité réalisée."""
    cfg = cfg or load_config()
    raw = load_raw() if raw is None else raw
    t = cfg["data"]["ticker"]
    o, h, l, c = (raw[f"{t}_{f}"] for f in ["Open", "High", "Low", "Close"])
    out = pd.DataFrame(index=raw.index)
    out["close"] = c                      # cours brut, pour l'affichage en dollars
    out["adj"] = raw[f"{t}_AdjClose"]
    out["r"] = np.log(out["adj"]).diff()  # log-rendement (dividendes inclus)
    # Variance intrajournalière de Garman-Klass (proxy de volatilité réalisée)
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    out["gk"] = gk.clip(lower=1e-8)
    out["volume"] = raw[f"{t}_Volume"]
    for sym in cfg["data"]["exog"]:
        name = clean_symbol(sym)
        out[f"r_{name}"] = np.log(raw[f"{name}_AdjClose"]).diff()
    return out.iloc[1:].ffill().fillna(0.0)
