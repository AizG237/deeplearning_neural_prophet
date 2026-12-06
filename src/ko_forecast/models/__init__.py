"""Fabrique de modèles : une spécification « moyenne+volatilité » (ex. ``np+gjr_t``) donne un Forecaster."""
from __future__ import annotations

from ..config import load_config
from ..data import clean_symbol
from .base import Component, Forecast, Forecaster
from .baselines import Drift, MovingAverage, Naive
from .volatility import EWMA, HAR, ArchVol

__all__ = ["Forecast", "Forecaster", "build", "build_mean", "build_vol", "split_spec"]


def split_spec(spec: str) -> tuple[str, str]:
    mean, _, vol = spec.partition("+")
    if not vol:
        raise ValueError(f"Spécification « {spec} » invalide : attendu moyenne+volatilité")
    return mean, vol


def build_mean(name: str, cfg: dict | None = None, **overrides) -> Component:
    cfg = cfg or load_config()
    fast = int(cfg["models"]["refit_every_fast"])
    if name in ("np", "np_exog"):
        from .neural import NeuralProphetMean  # import paresseux : torch n'est pas requis ailleurs

        exog = [f"r_{clean_symbol(s)}" for s in cfg["data"]["exog"]] if name == "np_exog" else None
        return NeuralProphetMean(cfg, int(cfg["forecast"]["horizon"]), exog=exog, **overrides)
    comp = {"naive": Naive, "drift": Drift}.get(name)
    comp = comp() if comp else MovingAverage(int(name[2:])) if name.startswith("ma") else None
    if comp is None:
        raise ValueError(f"Modèle de moyenne inconnu : {name}")
    comp.refit_every = fast
    return comp


def build_vol(name: str, cfg: dict | None = None) -> Component:
    cfg = cfg or load_config()
    if name == "ewma":
        comp = EWMA(float(cfg["models"]["ewma_lambda"]))
    elif name in ("garch", "gjr_t"):
        comp = ArchVol(name)
    elif name == "har":
        comp = HAR()
    else:
        raise ValueError(f"Modèle de volatilité inconnu : {name}")
    comp.refit_every = int(cfg["models"]["refit_every_fast"])
    return comp


def build(spec: str, cfg: dict | None = None, **mean_overrides) -> Forecaster:
    mean, vol = split_spec(spec)
    return Forecaster(build_mean(mean, cfg, **mean_overrides), build_vol(vol, cfg))
