"""Interface commune : une prévision = moyenne (modèle de moyenne) + variance (modèle de volatilité).

Tout est exprimé en log-rendements. Pour l'horizon k (1..h) :
    rendement cumulé prévu   = somme des mu[:k]
    écart-type cumulé prévu  = racine de la somme des var[:k]
L'intervalle à (1 - alpha) est gaussien autour de la moyenne cumulée ; sa borne basse à h=1
est la VaR à alpha/2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Forecast:
    mu: np.ndarray   # (h,) log-rendement moyen prévu à chaque pas
    var: np.ndarray  # (h,) variance prévue de chaque pas

    @property
    def cum_mu(self) -> np.ndarray:
        return np.cumsum(self.mu)

    @property
    def cum_sd(self) -> np.ndarray:
        return np.sqrt(np.cumsum(self.var))

    def interval(self, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        z = stats.norm.ppf(1 - alpha / 2)
        return self.cum_mu - z * self.cum_sd, self.cum_mu + z * self.cum_sd


class Component:
    """Modèle de moyenne ou de volatilité. `fit` estime sur l'historique d'entraînement ;
    `predict` conditionne sur l'historique disponible à l'origine, paramètres figés."""

    name: str = "component"
    refit_every: int = 5  # jours entre deux ré-estimations en backtest

    def fit(self, data: pd.DataFrame) -> "Component":
        return self

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        raise NotImplementedError

    def params(self) -> dict:
        return {}


class Forecaster:
    """Combinaison moyenne + volatilité, nommée « moyenne+volatilité » (ex. naive+gjr_t)."""

    def __init__(self, mean: Component, vol: Component):
        self.mean, self.vol = mean, vol
        if hasattr(vol, "mean"):  # intervalle conforme : lié au modèle de moyenne
            vol.mean = mean

    @property
    def name(self) -> str:
        return f"{self.mean.name}+{self.vol.name}"

    def fit(self, data: pd.DataFrame) -> "Forecaster":
        self.mean.fit(data)
        self.vol.fit(data)
        return self

    def forecast(self, data: pd.DataFrame, h: int) -> Forecast:
        return Forecast(np.asarray(self.mean.predict(data, h), float),
                        np.asarray(self.vol.predict(data, h), float))

    def params(self) -> dict:
        p = {f"mean.{k}": v for k, v in self.mean.params().items()}
        p.update({f"vol.{k}": v for k, v in self.vol.params().items()})
        return p
