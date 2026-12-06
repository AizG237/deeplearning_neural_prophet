"""Analyse du modèle NeuralProphet servi : ce que le réseau a appris.

Le modèle est ré-entraîné sur toutes les données disponibles (configuration du champion), puis :
- courbes d'apprentissage (perte d'entraînement et de validation par époque, early stopping) ;
- importance des retards (lags) : saillance du réseau AR-Net (`interprete_model`, méthode de
  NeuralProphet), en valeur absolue moyenne sur les horizons ;
- importance des sous-jacents : attributions de NeuralProphet (`get_covar_weights`) et importance
  par permutation sur la validation (augmentation de l'erreur quand on mélange un régresseur) ;
- prévisions de validation contre valeurs réalisées.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import ARTIFACTS, load_config
from .data import build_dataset
from .models import build_mean

NP_DIR = ARTIFACTS / "neuralprophet"


def _lag_saliency(model, horizon: int) -> pd.DataFrame:
    from neuralprophet import utils_torch

    att = utils_torch.interprete_model(model.model, net="ar_net", forward_func="auto_regression")
    att = att.detach().numpy().reshape(horizon, -1, att.shape[-1]).mean(axis=1)  # (h, n_lags)
    n_lags = att.shape[1]
    rows = [{"h": k + 1, "lag": n_lags - j, "attribution": float(att[k, j])}
            for k in range(horizon) for j in range(n_lags)]
    return pd.DataFrame(rows)


def _permutation_importance(comp, data: pd.DataFrame, repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    """Erreur absolue moyenne (rendement cumulé, tous horizons) avant / après permutation de chaque
    régresseur sur la fenêtre de validation."""
    rng = np.random.default_rng(seed)
    n_lags = int(comp.npc["n_lags"])
    split = int(len(data) * (1 - float(comp.npc["val_share"])))
    val = data.iloc[split - n_lags:]

    def mae(frame: pd.DataFrame) -> float:
        df = comp._frame(frame)
        steps = comp._raw(df)
        y = df["y"].to_numpy(float)
        h = comp.horizon
        origins = np.arange(n_lags - 1, n_lags - 1 + len(steps))
        actual = np.cumsum(np.stack([y[o + 1: o + 1 + h] for o in origins]), axis=1)
        return float(np.abs(actual - np.cumsum(steps, axis=1)).mean())

    base = mae(val)
    rows = []
    for col in comp.exog:
        scores = []
        for _ in range(repeats):
            shuffled = val.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            scores.append(mae(shuffled))
        rows.append({"regressor": col[2:], "mae_base": base, "mae_permuted": float(np.mean(scores)),
                     "importance_pct": float((np.mean(scores) / base - 1) * 100)})
    return pd.DataFrame(rows)


def run(cfg: dict | None = None, mean: str | None = None) -> dict:
    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg)
    h = int(cfg["forecast"]["horizon"])
    champ = ARTIFACTS / "champion.json"
    name = mean or (json.loads(champ.read_text())["mean"] if champ.exists() else cfg["promotion"]["initial_mean"])
    NP_DIR.mkdir(parents=True, exist_ok=True)
    out = {"model": name}

    comp = build_mean(name, cfg).fit(data)
    hist = pd.concat([h_.assign(seed=k) for k, h_ in enumerate(comp.histories)], ignore_index=True)
    hist["epoch"] = hist.groupby("seed").cumcount() + 1
    hist.to_csv(NP_DIR / "learning_curve.csv", index=False)
    _lag_saliency(comp.models[0], h).to_csv(NP_DIR / "lag_saliency.csv", index=False)
    out["conformal_halfwidth"] = None if comp.conf_q is None else [float(x) for x in comp.conf_q]
    out["params"] = comp.params()

    # sous-jacents : modèle avec régresseurs retardés
    exog = build_mean("np_exog", cfg).fit(data)
    try:
        w = exog.models[0].model.get_covar_weights()
        rows = []
        for reg, t in w.items():
            a = t.detach().numpy().reshape(h, -1, t.shape[-1]).mean(axis=1) if t.ndim == 2 else t.detach().numpy()
            rows.append({"regressor": reg[2:], "attribution_abs": float(np.abs(a).mean())})
        pd.DataFrame(rows).to_csv(NP_DIR / "exog_attribution.csv", index=False)
    except Exception as exc:  # API interne de NeuralProphet : non bloquant
        print(f"[analyse] attributions des régresseurs indisponibles : {exc}")
    _permutation_importance(exog, data).to_csv(NP_DIR / "exog_permutation.csv", index=False)

    # prévisions de validation (horizon 1) du modèle servi
    n_lags = int(comp.npc["n_lags"])
    split = int(len(data) * (1 - float(comp.npc["val_share"])))
    val = data.iloc[split - n_lags:]
    steps = comp._raw(comp._frame(val))
    idx = val.index[n_lags: n_lags + len(steps)]
    pd.DataFrame({"date": idx, "pred_r1": steps[:, 0], "actual_r1": val["r"].to_numpy()[n_lags: n_lags + len(steps)]}) \
        .to_csv(NP_DIR / "validation_h1.csv", index=False)
    (NP_DIR / "summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))
    return out
