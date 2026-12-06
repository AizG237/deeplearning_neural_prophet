"""Modèles de volatilité : EWMA (RiskMetrics), GARCH(1,1), GJR-GARCH(1,1)-t, HAR-RV.

Ils prévoient la variance des log-rendements quotidiens sur h pas. Les rendements sont peu
prévisibles, leur variance l'est : c'est là qu'un modèle peut apporter un gain mesurable
(intervalles adaptatifs, VaR).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .base import Component

SCALE = 100.0  # arch converge mieux sur des rendements en %


class EWMA(Component):
    name = "ewma"

    def __init__(self, lam: float = 0.94):
        self.lam = lam

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        r2 = data["r"].iloc[-500:] ** 2  # lam^500 est négligeable
        var = r2.ewm(alpha=1 - self.lam, adjust=False).mean().iloc[-1]
        return np.full(h, float(var))

    def params(self) -> dict:
        return {"lambda": self.lam}


class ArchVol(Component):
    """GARCH(1,1) gaussien ou GJR-GARCH(1,1) Student-t (effet de levier, queues épaisses)."""

    def __init__(self, kind: str = "garch"):
        self.kind = kind
        self.name = kind
        self.o = 1 if kind == "gjr_t" else 0
        self.dist = "t" if kind == "gjr_t" else "normal"
        self._params: pd.Series | None = None

    def _model(self, r: pd.Series):
        from arch import arch_model

        return arch_model(SCALE * r.to_numpy(), mean="Zero", vol="GARCH", p=1, o=self.o, q=1,
                          dist=self.dist, rescale=False)

    def fit(self, data: pd.DataFrame) -> "ArchVol":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._model(data["r"]).fit(disp="off", show_warning=False)
        self._params = res.params
        return self

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        if self._params is None:
            self.fit(data)
        fixed = self._model(data["r"].iloc[-1000:]).fix(self._params.to_numpy())
        var = fixed.forecast(horizon=h, reindex=False).variance.to_numpy()[-1]
        return var / SCALE**2

    def params(self) -> dict:
        return {} if self._params is None else {k: round(float(v), 6) for k, v in self._params.items()}


class HAR(Component):
    """HAR-RV (Corsi, 2009) en logarithme, sur la variance de Garman-Klass recalée sur la
    variance close-to-close (facteur c, nuits et week-ends inclus). Prévision récursive."""

    name = "har"

    def __init__(self):
        self.coef: np.ndarray | None = None
        self.c = 1.0
        self.s2 = 0.0

    @staticmethod
    def _features(lrv: np.ndarray) -> np.ndarray:
        s = pd.Series(lrv)
        return np.column_stack([np.ones(len(s)), s, s.rolling(5).mean(), s.rolling(22).mean()])

    def fit(self, data: pd.DataFrame) -> "HAR":
        self.c = float((data["r"] ** 2).mean() / data["gk"].mean())
        lrv = np.log(self.c * data["gk"].to_numpy())
        X, y = self._features(lrv)[:-1], lrv[1:]
        ok = ~np.isnan(X).any(axis=1)
        self.coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        self.s2 = float(np.var(y[ok] - X[ok] @ self.coef))
        return self

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        if self.coef is None:
            self.fit(data)
        lrv = list(np.log(self.c * data["gk"].to_numpy()[-22:]))
        out = []
        for _ in range(h):
            x = np.array([1.0, lrv[-1], np.mean(lrv[-5:]), np.mean(lrv[-22:])])
            nxt = float(x @ self.coef)
            lrv.append(nxt)
            out.append(np.exp(nxt + 0.5 * self.s2))  # correction de biais log-normale
        return np.array(out)

    def params(self) -> dict:
        if self.coef is None:
            return {}
        return {"c": round(self.c, 4), **{f"b{i}": round(float(b), 4) for i, b in enumerate(self.coef)}}
