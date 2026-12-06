"""Benchmark « état de l'art » : modèle fondation Chronos (Amazon), utilisé en zero-shot.

Chronos est pré-entraîné sur un très grand corpus de séries temporelles ; on l'applique tel quel
aux log-rendements de KO, sans aucun entraînement. S'il fait mieux que NeuralProphet entraîné sur
KO, c'est qu'il reste de la marge ; s'il ne bat pas non plus le naïf, c'est la limite du problème
(une action liquide est quasi une marche aléatoire), pas celle du modèle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Component


class ChronosMean(Component):
    name = "chronos"
    _pipelines: dict = {}

    def __init__(self, model_id: str = "amazon/chronos-bolt-small", context: int = 512):
        self.model_id, self.context = model_id, context
        self.refit_every = 10**9  # zero-shot : jamais entraîné

    def _pipe(self):
        if self.model_id not in self._pipelines:
            import torch
            from chronos import BaseChronosPipeline

            torch.set_num_threads(max(1, torch.get_num_threads()))
            self._pipelines[self.model_id] = BaseChronosPipeline.from_pretrained(
                self.model_id, device_map="cpu", torch_dtype=torch.float32)
        return self._pipelines[self.model_id]

    def predict(self, data: pd.DataFrame, h: int) -> np.ndarray:
        import torch

        ctx = torch.tensor(data["r"].to_numpy()[-self.context:], dtype=torch.float32)
        _, mean = self._pipe().predict_quantiles(ctx[None, :], prediction_length=h, quantile_levels=[0.5])
        return np.asarray(mean[0][:h], dtype=float)

    def params(self) -> dict:
        return {"model_id": self.model_id, "context": self.context}
