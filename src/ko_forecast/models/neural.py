"""NeuralProphet : modèle central du projet.

Variantes (toutes évaluées dans la même étude d'ablation) :

- ``np``        AR-Net sur les log-rendements, hyperparamètres choisis par Optuna sur la validation ;
- ``np_exog``   idem + sous-jacents en régresseurs retardés (PEP, XLP, S&P 500, VIX) ;
- ``np_ens``    ensemble de graines (moyenne des prévisions) : réduit la variance d'initialisation ;
- ``np_level``  reproduction de l'approche du notebook initial (fono.ipynb) : cours en niveau,
                tendance et saisonnalités par défaut, jours fériés imputés. Sert de point de comparaison.

Choix de conception :
- cible stationnaire (log-rendement) : un réseau extrapole mal un niveau de cours jamais vu ;
- pas de tendance ni de saisonnalité sur les rendements (non pertinentes) ;
- pas de jours fériés imputés : le pas de temps est la séance de bourse ;
- graine fixée : un même (spécification, coupure) redonne le même modèle, ce qui permet de le
  reconstruire sans sérialiser torch ;
- incertitude par **prédiction conforme** (split conformal) : les résidus absolus du rendement
  cumulé sur la fenêtre de validation donnent, pour chaque horizon, la demi-largeur d'intervalle
  qui garantit la couverture visée sous échangeabilité. La couverture réelle est mesurée en backtest.
"""
from __future__ import annotations

import logging
import math
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .base import Component

_EPOCH0 = "2000-01-03"


def _quiet() -> None:
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    for name in ["NP", "pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric"]:
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", module="neuralprophet")
    warnings.filterwarnings("ignore", module="pytorch_lightning")
    warnings.filterwarnings("ignore", category=FutureWarning)


class NeuralProphetMean(Component):
    def __init__(self, cfg: dict, horizon: int, name: str = "np", exog: list[str] | None = None,
                 target: str = "returns", n_seeds: int = 1, section: str = "neuralprophet", **overrides):
        self.npc = {**cfg[section], **overrides}
        self.horizon = horizon
        self.alpha = float(cfg["forecast"]["alpha"])
        self.exog = list(exog or [])
        self.target = target
        self.n_seeds = int(n_seeds)
        self.name = name
        self.refit_every = int(cfg["models"]["refit_every_np"])
        self.models: list = []
        self.histories: list[pd.DataFrame] = []
        self.conf_q: np.ndarray | None = None
        self.val_metrics: dict = {}

    # ------------------------------------------------------------------ données
    def _frame(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.target == "level":  # approche du notebook initial : vraies dates, cours en niveau
            df = pd.DataFrame({"ds": data.index, "y": data["adj"].to_numpy()})
        else:
            df = pd.DataFrame({"ds": pd.bdate_range(_EPOCH0, periods=len(data)), "y": data["r"].to_numpy()})
        for col in self.exog:
            df[col] = data[col].to_numpy()
        return df.reset_index(drop=True)

    def _new_model(self):
        from neuralprophet import NeuralProphet

        c = self.npc
        lr = c.get("learning_rate")
        kw = dict(n_lags=int(c["n_lags"]), n_forecasts=self.horizon, ar_layers=list(c["ar_layers"]),
                  epochs=int(c["epochs"]), batch_size=int(c["batch_size"]),
                  learning_rate=None if lr in (None, "auto", 0) else float(lr),
                  loss_func=c["loss_func"], normalize="standardize", ar_reg=c.get("ar_reg"), accelerator="cpu")
        if self.target != "level":
            kw.update(growth="off", yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
        m = NeuralProphet(**kw)
        if self.exog:
            m.add_lagged_regressor(self.exog, n_lags=int(c["exog_lags"]))
        return m

    # ------------------------------------------------------------------ prévisions brutes
    def _raw(self, df: pd.DataFrame) -> np.ndarray:
        """Prévisions de toutes les origines de df ayant n_lags d'historique et h valeurs futures
        (ligne i : origine à la position n_lags - 1 + i). Moyenne de l'ensemble."""
        cols = [f"step{i}" for i in range(self.horizon)]
        return np.mean([m.predict(df, raw=True, decompose=False)[cols].to_numpy(float) for m in self.models], axis=0)

    def _to_cum_returns(self, steps: np.ndarray, last_y: np.ndarray) -> np.ndarray:
        """Prévisions brutes -> rendements cumulés prévus (n, h)."""
        if self.target == "level":
            return np.log(np.maximum(steps, 1e-8) / last_y[:, None])
        return np.cumsum(steps, axis=1)

    # ------------------------------------------------------------------ entraînement
    def fit(self, data: pd.DataFrame) -> "NeuralProphetMean":
        from neuralprophet import set_random_seed

        _quiet()  # après l'import : NeuralProphet règle ses propres niveaux de log
        df = self._frame(data)
        n_lags = int(self.npc["n_lags"])
        split = int(len(df) * (1 - float(self.npc["val_share"])))
        train, val = df.iloc[:split], df.iloc[split - n_lags:]
        self.models, self.histories = [], []
        for k in range(self.n_seeds):
            set_random_seed(int(self.npc["seed"]) + k)
            m = self._new_model()
            hist = m.fit(train, freq="B", validation_df=val, early_stopping=True, progress=None, checkpointing=False)
            self.models.append(m)
            self.histories.append(hist.reset_index(drop=True))
        last = self.histories[0].iloc[-1]
        self.val_metrics = {"epochs_run": int(np.mean([len(h) for h in self.histories])),
                            **{k: float(last[k]) for k in ("MAE_val", "RMSE_val", "Loss_val") if k in last}}
        if self.target != "level":  # en niveau, NeuralProphet insère des jours fériés : positions décalées
            self._calibrate(val.reset_index(drop=True))
        return self

    def _calibrate(self, val: pd.DataFrame) -> None:
        """Split conformal sur la validation : quantile corrigé des |erreurs| du rendement cumulé."""
        n_lags, h = int(self.npc["n_lags"]), self.horizon
        try:
            steps = self._raw(val)
        except Exception:  # validation trop courte : pas d'intervalle conforme
            self.conf_q = None
            return
        y = val["y"].to_numpy(float)
        n = len(steps)
        origins = np.arange(n_lags - 1, n_lags - 1 + n)
        if self.target == "level":
            actual = np.log(np.stack([y[o + 1: o + 1 + h] for o in origins]) / y[origins][:, None])
        else:
            actual = np.cumsum(np.stack([y[o + 1: o + 1 + h] for o in origins]), axis=1)
        err = np.abs(actual - self._to_cum_returns(steps, y[origins]))
        level = min(1.0, math.ceil((n + 1) * (1 - self.alpha)) / n)
        self.conf_q = np.maximum.accumulate(np.quantile(err, level, axis=0, method="higher"))
        self.val_metrics["conformal_n"] = n

    # ------------------------------------------------------------------ prévision
    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        if not self.models:
            self.fit(data)
        _quiet()
        n_lags = int(self.npc["n_lags"])
        ctx = data.iloc[-(n_lags + 1):]
        df = self._frame(ctx)
        cols = [f"step{i}" for i in range(self.horizon)]
        preds = []
        for m in self.models:
            fut = m.make_future_dataframe(df, n_historic_predictions=False)
            preds.append(m.predict(fut, raw=True, decompose=False)[cols].iloc[-1].to_numpy(float))
        steps = np.mean(preds, axis=0)[None, :]
        last_y = np.array([df["y"].iloc[-1]])
        cum = self._to_cum_returns(steps, last_y)[0][:h]
        return np.diff(np.r_[0.0, cum])

    def conformal_var(self, h: int) -> np.ndarray | None:
        """Variance par pas équivalente à l'intervalle conforme (pour le format moyenne + variance)."""
        if self.conf_q is None:
            return None
        sd = self.conf_q[:h] / stats.norm.ppf(1 - self.alpha / 2)
        return np.maximum(np.diff(np.r_[0.0, sd ** 2]), 1e-12)

    def params(self) -> dict:
        c = self.npc
        p = {k: c[k] for k in ("n_lags", "epochs", "batch_size", "learning_rate", "loss_func", "seed") if k in c}
        p.update(ar_layers=str(list(c["ar_layers"])), target=self.target, n_seeds=self.n_seeds)
        if c.get("ar_reg") is not None:
            p["ar_reg"] = c["ar_reg"]
        if self.exog:
            p.update(exog=",".join(self.exog), exog_lags=c["exog_lags"])
        return {**p, **self.val_metrics}


class ConformalVol(Component):
    """« Modèle de volatilité » des intervalles conformes de NeuralProphet : il lit la demi-largeur
    calibrée du composant de moyenne associé (voir Forecaster).

    ``aci`` : variante adaptative. La demi-largeur est multipliée par `scale` (un facteur par horizon),
    mis à jour en ligne à partir des échéances réalisées (voir evaluation.aci_log_scales)."""

    def __init__(self, name: str = "conformal"):
        self.name = name
        self.mean: NeuralProphetMean | None = None
        self.scale: np.ndarray | None = None

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        var = self.mean.conformal_var(h) if self.mean is not None else None
        if var is None:
            raise ValueError("Intervalle conforme indisponible : le modèle de moyenne n'est pas NeuralProphet")
        if self.scale is None:
            return var
        cum = np.cumsum(var) * np.asarray(self.scale[:h]) ** 2  # échelle appliquée à l'écart-type cumulé
        return np.maximum(np.diff(np.r_[0.0, np.maximum.accumulate(cum)]), 1e-12)
