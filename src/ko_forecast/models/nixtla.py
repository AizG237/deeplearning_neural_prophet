"""Architectures neuronales entraînées sur KO, via neuralforecast (Nixtla).

Même protocole que NeuralProphet : cible = log-rendements, perte MAE, part finale du train pour
l'early stopping, graine fixée, ré-estimation tous les `refit_every_nn` jours en backtest. Les
hyperparamètres viennent de la recherche Optuna sur la fenêtre de validation (avant le test),
voir ``experiments.tune`` et ``artifacts/tuning/best_<modèle>.json`` ; à défaut, ceux de config.toml.

- ``lstm``      réseau récurrent (référence classique) ;
- ``nhits``     MLP hiérarchique (Challu et al., 2023), descendant de N-BEATS : concurrent direct d'AR-Net ;
- ``patchtst``  Transformer sur des patchs (Nie et al., 2023) ;
- ``tft``       Temporal Fusion Transformer (Lim et al., 2021) ; ``tft_exog`` : idem + sous-jacents retardés ;
- ``dlinear``   modèle linéaire décomposé (Zeng et al., 2023) : garde-fou contre la complexité inutile.

``LSTMVol`` applique un LSTM à la log-variance réalisée (Garman-Klass) : c'est sur la volatilité,
prévisible, qu'un réseau a le plus de chances d'apporter un gain mesurable (face à HAR et GARCH).
"""
from __future__ import annotations

import json
import logging
import os
import warnings

import numpy as np
import pandas as pd

from .base import Component

CLASSES = {"lstm": "LSTM", "nhits": "NHITS", "patchtst": "PatchTST", "tft": "TFT", "tft_exog": "TFT",
           "dlinear": "DLinear", "vol_lstm": "LSTM"}
NIXTLA = tuple(k for k in CLASSES if k != "vol_lstm")


def _quiet() -> None:
    os.environ.setdefault("NIXTLA_ID_AS_COL", "1")
    for name in ["pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric", "neuralforecast", "ray"]:
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")


def nn_params(cfg: dict, kind: str) -> dict:
    """Hyperparamètres : config.toml, remplacés par ceux d'Optuna s'ils existent et `use_tuned`."""
    from ..config import ARTIFACTS

    nc = cfg["nixtla"]
    p = {**nc["common"], **nc.get(kind, {})}
    best = ARTIFACTS / "tuning" / f"best_{kind}.json"
    if nc.get("use_tuned", True) and best.exists():
        p.update(json.loads(best.read_text(encoding="utf-8"))["params"])
    return p


def _hidden(kind: str, size: int) -> dict:
    size = int(size)
    return {"lstm": dict(encoder_hidden_size=size, decoder_hidden_size=size),
            "vol_lstm": dict(encoder_hidden_size=size, decoder_hidden_size=size),
            "nhits": dict(mlp_units=[[size, size]] * 3),
            "patchtst": dict(hidden_size=size, linear_hidden_size=2 * size),
            "tft": dict(hidden_size=size), "tft_exog": dict(hidden_size=size),
            "dlinear": dict()}[kind]


def make_model(kind: str, h: int, p: dict, exog: list[str], seed: int, loss: str = "MAE"):
    from neuralforecast import models as M
    from neuralforecast.losses import pytorch as L

    L_ = int(p["input_size"])
    kw = dict(h=h, input_size=L_, loss=getattr(L, loss)(), max_steps=int(p["max_steps"]),
              learning_rate=float(p["learning_rate"]), scaler_type=p.get("scaler_type", "robust"),
              early_stop_patience_steps=int(p.get("patience", 5)), val_check_steps=int(p.get("val_check_steps", 50)),
              windows_batch_size=int(p.get("windows_batch_size", 256)), random_seed=seed, alias=kind,
              enable_progress_bar=False, enable_model_summary=False, logger=False, enable_checkpointing=False,
              accelerator="cpu", devices=1)
    kw.update(_hidden(kind, p.get("hidden_size", 64)))
    if "dropout" in p and kind in ("tft", "tft_exog", "patchtst"):
        kw["dropout"] = float(p["dropout"])
    if "dropout" in p and kind == "nhits":
        kw["dropout_prob_theta"] = float(p["dropout"])
    if kind in ("lstm", "vol_lstm"):
        kw["encoder_n_layers"] = int(p.get("n_layers", 1))
    if kind == "patchtst":
        kw.update(patch_len=int(p.get("patch_len", 8)), stride=int(p.get("patch_len", 8)) // 2,
                  n_heads=int(p.get("n_heads", 4)), encoder_layers=int(p.get("n_layers", 2)))
    if kind == "dlinear":
        kw["moving_avg_window"] = min(int(p.get("moving_avg_window", 5)), L_ - (1 - L_ % 2))
    if kind == "nhits":
        kw.update(n_pool_kernel_size=[2, 2, 1], n_freq_downsample=[2, 1, 1])
    if exog:
        kw["hist_exog_list"] = list(exog)
    return getattr(M, CLASSES[kind])(**kw)


class _NixtlaBase(Component):
    """Partie commune : entraînement sur une série, puis prévision groupée de plusieurs origines
    (une fenêtre de contexte par origine, toutes passées en un seul appel)."""

    target_col = "r"
    loss = "MAE"

    def __init__(self, cfg: dict, horizon: int, kind: str, exog: list[str] | None = None, **overrides):
        self.kind, self.name, self.horizon = kind, kind, horizon
        self.p = {**nn_params(cfg, kind), **overrides}
        self.exog = list(exog or [])
        self.seed = int(cfg["nixtla"]["seed"])
        self.val_share = float(cfg["nixtla"]["val_share"])
        self.refit_every = int(cfg["models"]["refit_every_nn"])
        self.nf = None
        self.val_metrics: dict = {}

    # ------------------------------------------------------------------ données
    def _y(self, data: pd.DataFrame) -> np.ndarray:
        return data[self.target_col].to_numpy(float)

    def _frame(self, data: pd.DataFrame, uid: str = "KO", end: int | None = None, length: int | None = None) -> pd.DataFrame:
        end = len(data) - 1 if end is None else end
        start = 0 if length is None else max(0, end + 1 - length)
        y = self._y(data)[start: end + 1]
        df = pd.DataFrame({"unique_id": uid, "ds": np.arange(start, end + 1), "y": y})
        for c in self.exog:
            df[c] = data[c].to_numpy(float)[start: end + 1]
        return df

    # ------------------------------------------------------------------ entraînement
    def fit(self, data: pd.DataFrame) -> "_NixtlaBase":
        _quiet()
        import torch
        from neuralforecast import NeuralForecast

        torch.manual_seed(self.seed)
        model = make_model(self.kind, self.horizon, self.p, self.exog, self.seed, self.loss)
        self.nf = NeuralForecast(models=[model], freq=1)
        df = self._frame(data)
        self.nf.fit(df, val_size=max(self.horizon, int(len(df) * self.val_share)))
        try:
            self.val_metrics = {"train_steps": int(self.nf.models[0].trainer.global_step)}
        except Exception:  # trainer détaché après l'entraînement selon la version
            self.val_metrics = {}
        return self

    def _predict_raw(self, data: pd.DataFrame, positions: list[int]) -> dict[int, np.ndarray]:
        _quiet()
        L_ = int(self.p["input_size"]) + 1
        df = pd.concat([self._frame(data, f"o{p}", end=p, length=L_) for p in positions], ignore_index=True)
        fc = self.nf.predict(df=df)
        fc = fc.sort_values(["unique_id", "ds"])
        out = {}
        for p in positions:
            out[p] = fc.loc[fc["unique_id"] == f"o{p}", self.kind].to_numpy(float)[: self.horizon]
        return out

    def params(self) -> dict:
        p = {k: (str(v) if isinstance(v, (list, dict)) else v) for k, v in self.p.items()}
        if self.exog:
            p["exog"] = ",".join(self.exog)
        return {**p, "seed": self.seed, **self.val_metrics}


class NixtlaMean(_NixtlaBase):
    """Prévision des log-rendements des h prochaines séances."""

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        return self.predict_many(data, [len(data) - 1], h)[len(data) - 1]

    def predict_many(self, data: pd.DataFrame, positions: list[int], h: int) -> dict[int, np.ndarray]:
        if self.nf is None:
            self.fit(data.iloc[: positions[0] + 1])
        return {p: v[:h] for p, v in self._predict_raw(data, list(positions)).items()}


class LSTMVol(_NixtlaBase):
    """LSTM sur la log-variance réalisée (Garman-Klass recalée sur la variance close-to-close,
    comme HAR), perte MSE. Variance prévue = exp(prévision + s²/2), s² estimé par horizon sur la
    partie validation (correction de biais log-normale)."""

    loss = "MSE"

    def __init__(self, cfg: dict, horizon: int, **overrides):
        super().__init__(cfg, horizon, "vol_lstm", **overrides)
        self.c = 1.0
        self.s2 = np.zeros(horizon)

    def _y(self, data: pd.DataFrame) -> np.ndarray:
        return np.log(self.c * data["gk"].to_numpy(float))

    def fit(self, data: pd.DataFrame) -> "LSTMVol":
        self.c = float((data["r"] ** 2).mean() / data["gk"].mean())
        super().fit(data)
        n, h = len(data), self.horizon
        n_val = max(h, int(n * self.val_share))
        pos = list(range(n - n_val - 1, n - h - 1, 5))
        y = self._y(data)
        if pos:
            pred = self._predict_raw(data, pos)
            res = np.stack([y[p + 1: p + 1 + h] - pred[p] for p in pos])
            self.s2 = res.var(axis=0)
        return self

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        return self.predict_many(data, [len(data) - 1], h)[len(data) - 1]

    def predict_many(self, data: pd.DataFrame, positions: list[int], h: int) -> dict[int, np.ndarray]:
        if self.nf is None:
            self.fit(data.iloc[: positions[0] + 1])
        raw = self._predict_raw(data, list(positions))
        return {p: np.exp(v[:h] + 0.5 * self.s2[:h]) for p, v in raw.items()}

    def params(self) -> dict:
        return {**super().params(), "c": round(self.c, 4)}
