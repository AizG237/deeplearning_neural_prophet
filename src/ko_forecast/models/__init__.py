"""Fabrique de modèles : une spécification « moyenne+volatilité » (ex. ``np+conformal``) donne un Forecaster.

Moyenne   : np, np_exog, np_ens, np_level, np_default (NeuralProphet) ;
            lstm, nhits, patchtst, tft, tft_exog, dlinear (neuralforecast, entraînés sur KO) ;
            chronos, chronos2, chronos2_exog, timesfm, tirex (modèles fondation, zero-shot) ;
            naive, drift, ma20 (références).
Volatilité: aci (conforme adaptatif), conformal (conforme statique) ; ewma, garch, gjr_t, har ;
            vol_lstm (LSTM sur la volatilité réalisée).
"""
from __future__ import annotations

from ..config import load_config
from ..data import clean_symbol
from .base import Component, Forecast, Forecaster
from .baselines import Drift, MovingAverage, Naive
from .volatility import EWMA, HAR, ArchVol

__all__ = ["Forecast", "Forecaster", "build", "build_mean", "build_vol", "split_spec", "is_neural",
           "valid_spec"]

NEURAL = ("np", "np_exog", "np_ens", "np_level", "np_default")
NIXTLA = ("lstm", "nhits", "patchtst", "tft", "tft_exog", "dlinear")
ZERO_SHOT = ("chronos", "chronos2", "chronos2_exog", "timesfm", "tirex")


def is_neural(name: str) -> bool:
    return name in NEURAL


def split_spec(spec: str) -> tuple[str, str]:
    mean, _, vol = spec.partition("+")
    if not vol:
        raise ValueError(f"Spécification « {spec} » invalide : attendu moyenne+volatilité")
    return mean, vol


def valid_spec(spec: str) -> bool:
    """L'intervalle conforme n'existe que pour NeuralProphet sur rendements."""
    m, v = split_spec(spec)
    return v not in ("conformal", "aci") or (is_neural(m) and m != "np_level")


def build_mean(name: str, cfg: dict | None = None, **overrides) -> Component:
    cfg = cfg or load_config()
    h = int(cfg["forecast"]["horizon"])
    if is_neural(name):
        from .neural import NeuralProphetMean  # import paresseux : torch n'est pas requis ailleurs

        exog = [f"r_{clean_symbol(s)}" for s in cfg["data"]["exog"]]
        kinds = {
            "np": dict(),
            "np_exog": dict(exog=exog),
            "np_ens": dict(n_seeds=int(cfg["models"]["ensemble_seeds"])),
            "np_default": dict(section="neuralprophet_default"),
            "np_level": dict(section="neuralprophet_initial", target="level"),
        }
        return NeuralProphetMean(cfg, h, name=name, **kinds[name], **overrides)
    if name in NIXTLA:
        from .nixtla import NixtlaMean

        exog = [f"r_{clean_symbol(s)}" for s in cfg["data"]["exog"]] if name == "tft_exog" else None
        return NixtlaMean(cfg, h, name, exog=exog, **overrides)
    if name in ZERO_SHOT:
        from . import foundation as F

        z = cfg["zeroshot"]
        ctx = int(z["context"])
        if name == "timesfm":
            return F.TimesFMMean(z["timesfm"], ctx)
        if name == "tirex":
            return F.TiRexMean(z["tirex"], ctx)
        exog = [f"r_{clean_symbol(s)}" for s in cfg["data"]["exog"]] if name == "chronos2_exog" else None
        model_id = z["chronos"] if name == "chronos" else z["chronos2"]
        return F.ChronosMean(model_id, ctx, name=name, exog=exog)
    comp = {"naive": Naive, "drift": Drift}.get(name)
    comp = comp() if comp else MovingAverage(int(name[2:])) if name.startswith("ma") else None
    if comp is None:
        raise ValueError(f"Modèle de moyenne inconnu : {name}")
    comp.refit_every = int(cfg["models"]["refit_every_fast"])
    return comp


def build_vol(name: str, cfg: dict | None = None) -> Component:
    cfg = cfg or load_config()
    if name in ("conformal", "aci"):
        from .neural import ConformalVol

        return ConformalVol(name)
    if name == "ewma":
        comp = EWMA(float(cfg["models"]["ewma_lambda"]))
    elif name in ("garch", "gjr_t"):
        comp = ArchVol(name)
    elif name == "har":
        comp = HAR()
    elif name == "vol_lstm":
        from .nixtla import LSTMVol

        return LSTMVol(cfg, int(cfg["forecast"]["horizon"]))
    else:
        raise ValueError(f"Modèle de volatilité inconnu : {name}")
    comp.refit_every = int(cfg["models"]["refit_every_fast"])
    return comp


def build(spec: str, cfg: dict | None = None, **mean_overrides) -> Forecaster:
    mean, vol = split_spec(spec)
    return Forecaster(build_mean(mean, cfg, **mean_overrides), build_vol(vol, cfg))
