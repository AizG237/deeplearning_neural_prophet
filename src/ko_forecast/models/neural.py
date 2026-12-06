"""NeuralProphet (AR-Net) sur les log-rendements, avec ou sans sous-jacents en régresseurs retardés.

Différences avec le notebook initial (fono.ipynb) :
- cible stationnaire (log-rendement) au lieu du niveau de cours ;
- pas de tendance ni de saisonnalité (non pertinentes sur des rendements) ;
- pas de jours fériés imputés : le pas de temps est la séance de bourse (dates fictives
  consécutives en jours ouvrés, sans trou) ;
- graine fixée avant chaque entraînement : un même (spécification, date de coupure)
  redonne le même modèle, ce qui permet de le reconstruire sans sérialiser torch.
"""
from __future__ import annotations

import logging
import os
import warnings

import numpy as np
import pandas as pd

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
    def __init__(self, cfg: dict, horizon: int, exog: list[str] | None = None, **overrides):
        self.npc = {**cfg["neuralprophet"], **overrides}
        self.horizon = horizon
        self.exog = list(exog or [])
        self.name = "np_exog" if self.exog else "np"
        self.refit_every = int(cfg["models"]["refit_every_np"])
        self.model = None
        self.val_metrics: dict = {}

    def _frame(self, data: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame({"ds": pd.bdate_range(_EPOCH0, periods=len(data)), "y": data["r"].to_numpy()})
        for col in self.exog:
            df[col] = data[col].to_numpy()
        return df

    def _new_model(self):
        from neuralprophet import NeuralProphet

        c = self.npc
        lr = c.get("learning_rate")
        m = NeuralProphet(
            growth="off", yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
            n_lags=int(c["n_lags"]), n_forecasts=self.horizon, ar_layers=list(c["ar_layers"]),
            epochs=int(c["epochs"]), batch_size=int(c["batch_size"]),
            learning_rate=None if lr in (None, "auto", 0) else float(lr),
            loss_func=c["loss_func"], normalize="standardize",
            ar_reg=c.get("ar_reg"), accelerator="cpu",
        )
        if self.exog:
            m.add_lagged_regressor(self.exog, n_lags=int(c["exog_lags"]))
        return m

    def fit(self, data: pd.DataFrame) -> "NeuralProphetMean":
        from neuralprophet import set_random_seed

        _quiet()  # après l'import : NeuralProphet règle ses propres niveaux de log
        set_random_seed(int(self.npc["seed"]))
        df = self._frame(data)
        n_lags = int(self.npc["n_lags"])
        split = int(len(df) * (1 - float(self.npc["val_share"])))
        self.model = self._new_model()
        hist = self.model.fit(df.iloc[:split], freq="B", validation_df=df.iloc[split - n_lags:],
                              early_stopping=True, progress=None, checkpointing=False)
        last = hist.iloc[-1]
        self.val_metrics = {"epochs_run": int(len(hist)),
                            **{k: float(last[k]) for k in ("MAE_val", "RMSE_val", "Loss_val") if k in hist}}
        return self

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        if self.model is None:
            self.fit(data)
        _quiet()
        n_lags = int(self.npc["n_lags"])
        df = self._frame(data.iloc[-(n_lags + 1):])
        fut = self.model.make_future_dataframe(df, n_historic_predictions=False)
        raw = self.model.predict(fut, raw=True, decompose=False)
        steps = raw[[f"step{i}" for i in range(self.horizon)]].iloc[-1].to_numpy(float)
        return steps[:h]

    def params(self) -> dict:
        c = self.npc
        p = {k: c[k] for k in ("n_lags", "epochs", "batch_size", "learning_rate", "loss_func", "seed")}
        p["ar_layers"] = str(list(c["ar_layers"]))
        if c.get("ar_reg") is not None:
            p["ar_reg"] = c["ar_reg"]
        if self.exog:
            p["exog"] = ",".join(self.exog)
            p["exog_lags"] = c["exog_lags"]
        return {**p, **self.val_metrics}
