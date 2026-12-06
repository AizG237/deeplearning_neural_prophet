"""Registre des prévisions : chaque prévision est écrite au moment où elle est faite, puis jamais modifiée.

C'est la seule évaluation honnête en conditions réelles : rien n'est recalculé après coup.
L'évaluation (valeurs réalisées) est produite à part, dans ledger_eval.csv, à partir des données.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ARTIFACTS

LEDGER = ARTIFACTS / "ledger.csv"
LEDGER_EVAL = ARTIFACTS / "ledger_eval.csv"
COLUMNS = ["issued_at", "origin", "model", "role", "mean", "vol", "model_version", "cutoff",
           "h", "mu", "sd", "lo", "hi", "last_close", "price", "price_lo", "price_hi"]


def read() -> pd.DataFrame:
    if not LEDGER.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(LEDGER, parse_dates=["origin"])


def append(rows: pd.DataFrame) -> int:
    """Ajoute des prévisions ; ignore celles déjà présentes (même origine, même modèle)."""
    current = read()
    if not current.empty:
        done = set(zip(current["origin"].dt.strftime("%Y-%m-%d"), current["model"]))
        key = list(zip(pd.to_datetime(rows["origin"]).dt.strftime("%Y-%m-%d"), rows["model"]))
        rows = rows[[k not in done for k in key]]
    if rows.empty:
        return 0
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    out = rows[COLUMNS].copy()
    out["origin"] = pd.to_datetime(out["origin"]).dt.strftime("%Y-%m-%d")
    out.to_csv(LEDGER, mode="a", header=not LEDGER.exists(), index=False)
    return len(out)


def evaluate(data: pd.DataFrame) -> pd.DataFrame:
    """Associe à chaque prévision échue le rendement cumulé réalisé (en séances de bourse)."""
    led = read()
    if led.empty:
        return led
    pos = pd.Series(np.arange(len(data)), index=data.index)
    cum = np.concatenate([[0.0], np.cumsum(data["r"].to_numpy())])
    o = pos.reindex(led["origin"]).to_numpy()
    target = o + led["h"].to_numpy()
    ok = ~np.isnan(o) & (target < len(data))
    led["y"] = np.nan
    led["target_date"] = pd.NaT
    t_ok, o_ok = target[ok].astype(int), o[ok].astype(int)
    led.loc[ok, "y"] = cum[t_ok + 1] - cum[o_ok + 1]
    led.loc[ok, "target_date"] = data.index[t_ok]
    led["realized_price"] = np.where(ok, led["last_close"] * np.exp(led["y"]), np.nan)
    led.to_csv(LEDGER_EVAL, index=False)
    return led
