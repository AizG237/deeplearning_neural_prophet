"""Phase 3 : réglage des hyperparamètres (Optuna) et sensibilité à la graine.

NeuralProphet (`tune`) et réseaux neuralforecast (`tune_nn` : LSTM, N-HiTS, PatchTST, TFT,
DLinear, LSTM de volatilité) sont réglés sur la même fenêtre de validation.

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


# --------------------------------------------------------------------------- réseaux neuralforecast
def _nn_space(trial, kind: str) -> dict:
    """Espace de recherche commun (taille du contexte, apprentissage) + paramètres propres au modèle."""
    sizes = [20, 40, 60] if kind == "patchtst" else [10, 20, 40, 60]
    if kind == "vol_lstm":
        sizes = [22, 44, 66]
    p = {"input_size": trial.suggest_categorical("input_size", sizes),
         "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
         "max_steps": trial.suggest_categorical("max_steps", [300, 500, 1000])}
    if kind in ("lstm", "vol_lstm"):
        p.update(hidden_size=trial.suggest_categorical("hidden_size", [16, 32, 64, 128]),
                 n_layers=trial.suggest_int("n_layers", 1, 2))
    elif kind == "nhits":
        p.update(hidden_size=trial.suggest_categorical("hidden_size", [64, 128, 256, 512]),
                 dropout=trial.suggest_float("dropout", 0.0, 0.3))
    elif kind == "patchtst":
        p.update(hidden_size=trial.suggest_categorical("hidden_size", [16, 32, 64]),
                 patch_len=trial.suggest_categorical("patch_len", [4, 8, 16]),
                 dropout=trial.suggest_float("dropout", 0.0, 0.3))
    elif kind in ("tft", "tft_exog"):
        p.update(hidden_size=trial.suggest_categorical("hidden_size", [16, 32, 64]),
                 dropout=trial.suggest_float("dropout", 0.0, 0.3))
    elif kind == "dlinear":
        p.update(moving_avg_window=trial.suggest_categorical("moving_avg_window", [3, 5, 9]))
    return p


def nn_score(data: pd.DataFrame, positions: np.ndarray, cfg: dict, kind: str, refit_every: int = 125,
             **params) -> float:
    """MASE de validation (moyenne) ou QLIKE (volatilité, proxy = rendement cumulé au carré)."""
    from .models import build_vol

    h = int(cfg["forecast"]["horizon"])
    comp = build_vol(kind, cfg) if kind == "vol_lstm" else build_mean(kind, cfg)
    comp.p.update(params)
    paths = component_paths(data, comp, positions, h, refit_every=refit_every)
    r = data["r"].to_numpy()
    if kind == "vol_lstm":
        ql = []
        for pos, var in paths.items():
            y, v = np.cumsum(r[pos + 1: pos + 1 + h]), np.cumsum(var)
            ql.append(np.log(v) + y ** 2 / v)
        return float(np.mean(ql))
    ae, naive = [], []
    for pos, mu in paths.items():
        y = np.cumsum(r[pos + 1: pos + 1 + h])
        ae.append(np.abs(y - np.cumsum(mu)))
        naive.append(np.abs(y))
    return float(np.mean(ae) / np.mean(naive))


def tune_nn(kind: str, n_trials: int = 10, cfg: dict | None = None, log: bool = True) -> dict:
    """Optuna (TPE, graine fixée) sur la fenêtre de validation, ré-estimation tous les 125 jours
    (2 entraînements par essai). Résultat : artifacts/tuning/best_<modèle>.json, relu par le modèle."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = cfg or load_config()
    cfg = {**cfg, "nixtla": {**cfg["nixtla"], "use_tuned": False}}  # partir des valeurs de config.toml
    data = build_dataset(cfg=cfg)
    pos = validation_positions(len(data), cfg)
    metric = "val_QLIKE" if kind == "vol_lstm" else "val_MASE"

    def objective(trial: optuna.Trial) -> float:
        score = nn_score(data, pos, cfg, kind, **_nn_space(trial, kind))
        print(f"[tune {kind}] essai {trial.number} : {metric} = {score:.4f} {trial.params}", flush=True)
        return score

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=int(cfg["nixtla"]["seed"]), n_startup_trials=4))
    study.enqueue_trial({k: v for k, v in {**cfg["nixtla"]["common"], **cfg["nixtla"].get(kind, {})}.items()
                         if k in ("input_size", "learning_rate", "max_steps", "hidden_size", "n_layers", "dropout",
                                  "patch_len", "moving_avg_window")}, skip_if_exists=True)
    study.optimize(objective, n_trials=n_trials, catch=(Exception,))
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(TUNING_DIR / f"trials_{kind}.csv", index=False)
    best = {"mean": kind, f"best_{metric}": study.best_value, "params": study.best_params,
            "validation": [str(data.index[pos[0]].date()), str(data.index[pos[-1]].date())], "n_trials": n_trials}
    (TUNING_DIR / f"best_{kind}.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    if log:
        tracking.setup("tuning")
        with tracking.run(f"tune-{kind}", tags={"type": "optuna", "spec": kind}):
            tracking.log_params({f"best.{k}": v for k, v in study.best_params.items()})
            tracking._mlflow().log_metric(f"best_{metric}", study.best_value)
            tracking.log_frame(study.trials_dataframe(), f"trials_{kind}.csv")
    print(f"[tune {kind}] meilleur {metric} {study.best_value:.4f} : {study.best_params}")
    return best
