"""Benchmarks « état de l'art » : modèles fondation, utilisés en zero-shot.

Ils sont pré-entraînés sur de très grands corpus de séries temporelles ; on les applique tels quels
aux log-rendements de KO, sans aucun entraînement. S'ils font mieux que NeuralProphet entraîné sur
KO, c'est qu'il reste de la marge ; s'ils ne battent pas non plus le naïf, c'est la limite du
problème (une action liquide est quasi une marche aléatoire), pas celle du modèle.

- ``chronos``        Chronos-Bolt small (Amazon, 2024) ;
- ``chronos2``       Chronos-2 (Amazon, 2025), univarié ;
- ``chronos2_exog``  Chronos-2 avec les rendements des sous-jacents en covariables passées ;
- ``timesfm``        TimesFM 2.5 200M (Google, 2025) ;
- ``tirex``          TiRex 35M (NX-AI, 2025, architecture xLSTM).

Prévision ponctuelle = médiane (optimale pour la perte absolue), même contexte pour tous.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Component

ZERO_SHOT = ("chronos", "chronos2", "chronos2_exog", "timesfm", "tirex")
_CACHE: dict = {}


class ZeroShotMean(Component):
    """Prévision groupée : toutes les origines d'un backtest passent par lots (aucun entraînement,
    donc aucune ré-estimation)."""

    batch = 64

    def __init__(self, name: str, model_id: str, context: int = 512, exog: list[str] | None = None):
        self.name, self.model_id, self.context = name, model_id, int(context)
        self.exog = list(exog or [])
        self.refit_every = 10**9

    def _contexts(self, data: pd.DataFrame, positions: list[int]) -> list:
        r = data["r"].to_numpy(float)
        return [r[max(0, p + 1 - self.context): p + 1] for p in positions]

    def _forecast(self, data: pd.DataFrame, positions: list[int], h: int) -> np.ndarray:
        raise NotImplementedError

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        return self.predict_many(data, [len(data) - 1], h)[len(data) - 1]

    def predict_many(self, data: pd.DataFrame, positions: list[int], h: int) -> dict[int, np.ndarray]:
        positions = list(positions)
        out = {}
        for i in range(0, len(positions), self.batch):
            chunk = positions[i: i + self.batch]
            med = np.asarray(self._forecast(data, chunk, h), float)
            out.update({p: med[j, :h] for j, p in enumerate(chunk)})
        return out

    def params(self) -> dict:
        p = {"model_id": self.model_id, "context": self.context}
        if self.exog:
            p["exog"] = ",".join(self.exog)
        return p


class ChronosMean(ZeroShotMean):
    """Chronos-Bolt et Chronos-2 (même interface `predict_quantiles`)."""

    def __init__(self, model_id: str = "amazon/chronos-bolt-small", context: int = 512, name: str = "chronos",
                 exog: list[str] | None = None):
        super().__init__(name, model_id, context, exog)

    def _pipe(self):
        if self.model_id not in _CACHE:
            import torch
            from chronos import BaseChronosPipeline

            _CACHE[self.model_id] = BaseChronosPipeline.from_pretrained(
                self.model_id, device_map="cpu", torch_dtype=torch.float32)
        return _CACHE[self.model_id]

    def _forecast(self, data, positions, h):
        import torch

        ctx = self._contexts(data, positions)
        if self.exog:  # Chronos-2 : covariables passées (non connues dans le futur)
            cols = {c: data[c].to_numpy(float) for c in self.exog}
            inputs = [{"target": x, "past_covariates": {c: v[p + 1 - len(x): p + 1] for c, v in cols.items()}}
                      for x, p in zip(ctx, positions)]
        else:
            inputs = [torch.tensor(x, dtype=torch.float32) for x in ctx]
        q, _ = self._pipe().predict_quantiles(inputs, prediction_length=h, quantile_levels=[0.5])
        return np.stack([np.asarray(qi, float).reshape(-1)[:h] for qi in q])


class TimesFMMean(ZeroShotMean):
    def __init__(self, model_id: str = "google/timesfm-2.5-200m-pytorch", context: int = 512):
        super().__init__("timesfm", model_id, context)

    def _model(self):
        key = (self.model_id, self.context)
        if key not in _CACHE:
            import timesfm

            m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.model_id)
            m.compile(timesfm.ForecastConfig(max_context=self.context, max_horizon=128, normalize_inputs=True,
                                             use_continuous_quantile_head=True, force_flip_invariance=True,
                                             infer_is_positive=False, fix_quantile_crossing=True))
            _CACHE[key] = m
        return _CACHE[key]

    def _forecast(self, data, positions, h):
        _, quant = self._model().forecast(horizon=h, inputs=self._contexts(data, positions))
        return np.asarray(quant)[:, :h, 5]  # colonnes : moyenne puis déciles 0,1..0,9 -> médiane = 5


class TiRexMean(ZeroShotMean):
    def __init__(self, model_id: str = "NX-AI/TiRex", context: int = 512):
        super().__init__("tirex", model_id, context)

    def _model(self):
        if self.model_id not in _CACHE:
            from tirex import load_model

            _CACHE[self.model_id] = load_model(self.model_id, device="cpu", backend="torch")
        return _CACHE[self.model_id]

    def _forecast(self, data, positions, h):
        import torch

        ctx = [torch.tensor(x, dtype=torch.float32) for x in self._contexts(data, positions)]
        quant, _ = self._model().forecast(context=ctx, prediction_length=h, output_type="numpy")
        return np.asarray(quant)[:, :h, 4]  # déciles 0,1..0,9 -> médiane = 4
