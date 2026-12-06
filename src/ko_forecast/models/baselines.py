"""Modèles de moyenne de référence. Un modèle candidat n'a de valeur que s'il les bat."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Component


class Naive(Component):
    """Marche aléatoire : rendement attendu nul (« demain = aujourd'hui »)."""

    name = "naive"

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        return np.zeros(h)


class Drift(Component):
    """Marche aléatoire avec dérive : rendement moyen historique de la fenêtre d'entraînement."""

    name = "drift"

    def __init__(self):
        self.mu = 0.0

    def fit(self, data: pd.DataFrame) -> "Drift":
        self.mu = float(data["r"].mean())
        return self

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        return np.full(h, self.mu)

    def params(self) -> dict:
        return {"mu": self.mu}


class MovingAverage(Component):
    """Retour vers la moyenne mobile des `window` derniers cours ajustés, atteint au pas 1."""

    def __init__(self, window: int = 20):
        self.window = window
        self.name = f"ma{window}"

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        adj = data["adj"].to_numpy()
        mu = np.zeros(h)
        mu[0] = np.log(adj[-self.window:].mean() / adj[-1])
        return mu

    def params(self) -> dict:
        return {"window": self.window}
