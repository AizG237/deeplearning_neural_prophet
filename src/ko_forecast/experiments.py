"""Phase 3 : réglage des hyperparamètres de NeuralProphet (Optuna) et sensibilité à la graine.

Les deux travaillent sur une fenêtre de validation située AVANT les fenêtres de test du
backtest final : le test reste intact, sinon les métriques finales seraient optimistes.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import tracking
from .config import ARTIFACTS, load_config
from .data import build_dataset
from .evaluation import add_losses, component_paths
from .models import build_mean

TUNING_DIR = ARTIFACTS / "tuning"


def validation_positions(n: int, cfg: dict, size: int = 250, step: int = 5) -> np.ndarray:
    b, h = cfg["backtest"], int(cfg["forecast"]["horizon"])
    test_start = n - b["n_folds"] * b["test_size"] - 1
    return np.arange(test_start - size, test_start - h, step)


def np_mase(data: pd.DataFrame, positions: np.ndarray, cfg: dict, mean: str = "np",
            refit_every: int = 60, **overrides) -> float:
    h = int(cfg["forecast"]["horizon"])
    comp = build_mean(mean, cfg, **overrides)
    paths = component_paths(data, comp, positions, h, refit_every=refit_every)
    r = data["r"].to_numpy()
    ae, naive = [], []
    for pos, mu in paths.items():
        y = np.cumsum(r[pos + 1: pos + 1 + h])
        ae.append(np.abs(y - np.cumsum(mu)))
        naive.append(np.abs(y))
    return float(np.mean(ae) / np.mean(naive))


def tune(n_trials: int = 20, mean: str = "np", cfg: dict | None = None, log: bool = True) -> dict:
    import optuna

    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg)
    pos = validation_positions(len(data), cfg)
    layers = {"lineaire": [], "16": [16], "32-16": [32, 16], "64-32": [64, 32]}
    if log:
        tracking.setup("tuning")

    def objective(trial: optuna.Trial) -> float:
        params = {"n_lags": trial.suggest_int("n_lags", 5, 60, step=5),
                  "ar_layers": layers[trial.suggest_categorical("ar_layers", list(layers))],
                  "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-2, log=True),
                  "ar_reg": trial.suggest_float("ar_reg", 1e-4, 1.0, log=True),
                  "epochs": trial.suggest_int("epochs", 20, 100, step=20)}
        mase = np_mase(data, pos, cfg, mean, **params)
        if log:
            with tracking.run(f"trial-{trial.number}", nested=True, tags={"spec": mean}):
                tracking.log_params(trial.params)
                tracking._mlflow().log_metric("val_MASE", mase)
        return mase

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg["neuralprophet"]["seed"]))
    if log:
        with tracking.run(f"tune-{mean}", tags={"type": "optuna"}):
            study.optimize(objective, n_trials=n_trials)
            tracking._mlflow().log_metric("best_val_MASE", study.best_value)
            tracking.log_params({f"best.{k}": v for k, v in study.best_params.items()})
    else:
        study.optimize(objective, n_trials=n_trials)
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    trials = study.trials_dataframe()
    trials.to_csv(TUNING_DIR / f"trials_{mean}.csv", index=False)
    best = {"mean": mean, "best_val_MASE": study.best_value, "params": study.best_params,
            "validation": [str(data.index[pos[0]].date()), str(data.index[pos[-1]].date())]}
    (TUNING_DIR / f"best_{mean}.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"[tune] meilleur MASE validation {study.best_value:.4f} : {study.best_params}")
    return best


def seed_sensitivity(seeds: list[int], mean: str = "np", cfg: dict | None = None, log: bool = True) -> pd.DataFrame:
    """Variabilité du MASE de validation selon la graine. Un écart entre graines plus grand que
    l'écart au naïf signifie que le « gain » observé avec une seule graine n'est pas fiable."""
    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg)
    pos = validation_positions(len(data), cfg)
    rows = [{"seed": s, "val_MASE": np_mase(data, pos, cfg, mean, seed=s)} for s in seeds]
    df = pd.DataFrame(rows)
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TUNING_DIR / f"seeds_{mean}.csv", index=False)
    if log:
        tracking.setup("tuning")
        with tracking.run(f"seeds-{mean}", tags={"type": "seed_sensitivity"}):
            tracking.log_params({"seeds": seeds})
            m = tracking._mlflow()
            m.log_metrics({"val_MASE_mean": df["val_MASE"].mean(), "val_MASE_std": df["val_MASE"].std(),
                           "val_MASE_min": df["val_MASE"].min(), "val_MASE_max": df["val_MASE"].max()})
            tracking.log_frame(df, f"seeds_{mean}.csv")
    print(df.describe().T)
    return df
