"""Suivi MLflow : DagsHub si MLFLOW_TRACKING_URI est défini (.env ou secrets CI), sinon mlflow.db local.

Le modèle enregistré dans le Model Registry est une « recette » : spécification moyenne+volatilité,
configuration et date de coupure. Au chargement, il se ré-estime sur les données jusqu'à la
coupure (déterministe à graine fixe), puis prévoit. On évite ainsi de sérialiser torch et le
chargement non sécurisé (torch.load sans weights_only) utilisé dans le notebook initial.
"""
from __future__ import annotations

import contextlib
import os
import subprocess
from pathlib import Path
from typing import Iterator

import pandas as pd

from .config import ROOT, load_config, load_dotenv


def _mlflow():
    import mlflow

    return mlflow


def setup(experiment: str) -> str:
    load_dotenv()
    mlflow = _mlflow()
    uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    if uri.startswith("sqlite"):
        mlflow.set_registry_uri(uri)
    prefix = load_config()["mlflow"]["experiment_prefix"]
    mlflow.set_experiment(f"{prefix}-{experiment}")
    return uri


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def base_tags() -> dict:
    from .data import data_meta

    meta = data_meta()
    return {"git_commit": git_commit(), "data_sha256": meta.get("sha256", ""), "data_last": meta.get("last", "")}


@contextlib.contextmanager
def run(name: str, nested: bool = False, tags: dict | None = None) -> Iterator:
    mlflow = _mlflow()
    with mlflow.start_run(run_name=name, nested=nested) as r:
        mlflow.set_tags({**base_tags(), **(tags or {})})
        yield r


def log_params(params: dict, prefix: str = "") -> None:
    clean = {f"{prefix}{k}": str(v)[:500] for k, v in params.items() if v is not None}
    if clean:
        _mlflow().log_params(clean)


def log_summary_metrics(summary: pd.DataFrame, model: str) -> None:
    """Métriques d'un modèle : <metrique>_h<k> et <metrique> (moyenne des horizons)."""
    mlflow = _mlflow()
    metrics = {}
    for _, row in summary[summary["model"] == model].iterrows():
        suffix = "" if row["h"] == "all" else f"_h{row['h']}"
        for col in ["MAE", "RMSE", "MASE", "DirAcc", "Coverage", "IntervalScore", "QLIKE"]:
            if col in row and pd.notna(row[col]):
                metrics[f"{col}{suffix}"] = float(row[col])
    mlflow.log_metrics(metrics)


def log_frame(df: pd.DataFrame, path: str) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / Path(path).name
        df.to_csv(p, index=False)
        _mlflow().log_artifact(str(p), artifact_path=str(Path(path).parent) if Path(path).parent.name else None)


# --------------------------------------------------------------------------- modèle pyfunc
def _python_model_class():
    mlflow = _mlflow()

    class KOForecasterModel(mlflow.pyfunc.PythonModel):
        """Entrée : table de modélisation (build_dataset) jusqu'à l'origine.
        Sortie : une ligne par horizon (rendement cumulé, écart-type, intervalle, prix)."""

        def __init__(self, spec: str, cutoff: str, cfg: dict):
            self.spec, self.cutoff, self.cfg = spec, cutoff, cfg
            self._fitted = None

        def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
            import numpy as np

            from ko_forecast.models import build

            if self._fitted is None:
                train = model_input[model_input.index <= pd.Timestamp(self.cutoff)]
                self._fitted = build(self.spec, self.cfg).fit(train)
            h, alpha = int(self.cfg["forecast"]["horizon"]), float(self.cfg["forecast"]["alpha"])
            f = self._fitted.forecast(model_input, h)
            lo, hi = f.interval(alpha)
            last = float(model_input["close"].iloc[-1])
            return pd.DataFrame({"h": np.arange(1, h + 1), "mu": f.cum_mu, "sd": f.cum_sd, "lo": lo, "hi": hi,
                                 "price": last * np.exp(f.cum_mu), "price_lo": last * np.exp(lo),
                                 "price_hi": last * np.exp(hi)})

    return KOForecasterModel


def log_and_register(spec: str, cutoff: str, cfg: dict, alias: str | None = None) -> str | None:
    """Journalise la recette du modèle dans le run actif, l'enregistre et pose l'alias.
    Renvoie le numéro de version (None si le registre n'est pas disponible)."""
    mlflow = _mlflow()
    name = cfg["mlflow"]["registered_model"]
    model_cls = _python_model_class()
    info = mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=model_cls(spec, cutoff, cfg),
        code_paths=[str(ROOT / "src" / "ko_forecast")],
        pip_requirements=["numpy<2", "pandas>=2.1,<2.3", "scipy", "arch>=7", "statsmodels",
                          "neuralprophet==0.9.0", "torch==2.5.1"],
    )
    try:
        mv = mlflow.register_model(info.model_uri, name, tags={"spec": spec, "cutoff": cutoff})
    except Exception as exc:  # registre indisponible : la recette reste dans le run
        print(f"[mlflow] enregistrement impossible : {exc}")
        return None
    if alias:
        client = mlflow.MlflowClient()
        try:
            client.set_registered_model_alias(name, alias, mv.version)
        except Exception as exc:
            print(f"[mlflow] alias non supporté ({exc}) : tag à la place")
            client.set_model_version_tag(name, mv.version, "alias", alias)
    return str(mv.version)
