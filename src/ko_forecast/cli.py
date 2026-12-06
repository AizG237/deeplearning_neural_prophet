"""Ligne de commande : `ko <tâche>` (ou `python -m ko_forecast <tâche>`)."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="ko", description="Prévision KO : données, backtest, MLflow, réentraînement")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update-data", help="télécharge et fige les données (data/raw)")
    sub.add_parser("eda", help="analyse exploratoire du cours -> artifacts/eda")
    an = sub.add_parser("analyze", help="analyse du modèle NeuralProphet servi -> artifacts/neuralprophet")
    an.add_argument("--model", help="variante (par défaut : champion)")
    bt = sub.add_parser("backtest", help="backtest glissant de toutes les combinaisons moyenne x volatilité")
    bt.add_argument("--no-np", action="store_true", help="sans réseau ni modèle fondation (rapide)")
    bt.add_argument("--only", help="calcule seulement ces composants (séparés par des virgules) dans le cache")
    bt.add_argument("--folds", type=int)
    bt.add_argument("--test-size", type=int)
    bt.add_argument("--no-mlflow", action="store_true")
    bt.add_argument("--from-records", action="store_true",
                    help="recalcule les tables depuis records.parquet (sans réentraîner)")
    sub.add_parser("predict", help="prévision du jour -> artifacts/ledger.csv")
    sub.add_parser("evaluate", help="évalue les prévisions échues et surveille la dérive")
    sub.add_parser("retrain", help="réentraîne et applique le contrôle champion / challenger")
    d = sub.add_parser("daily", help="boucle quotidienne complète (données, évaluation, réentraînement, prévision)")
    d.add_argument("--skip-download", action="store_true")
    d.add_argument("--retrain-weekday", type=int, default=4, help="0 = lundi ... 4 = vendredi")
    r = sub.add_parser("replay", help="rejoue les politiques de réentraînement sur l'historique")
    r.add_argument("--with-np", action="store_true", help="inclut NeuralProphet (long)")
    r.add_argument("--no-mlflow", action="store_true")
    t = sub.add_parser("tune", help="Optuna sur NeuralProphet (fenêtre de validation)")
    t.add_argument("--trials", type=int, default=20)
    t.add_argument("--model", default="np", help="np, np_exog ou un réseau neuralforecast (lstm, nhits, ..., vol_lstm)")
    s = sub.add_parser("seeds", help="sensibilité de NeuralProphet à la graine")
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--model", default="np", choices=["np", "np_exog"])
    a = p.parse_args(argv)

    from . import pipeline

    if a.cmd == "update-data":
        from .data import update_data

        print(update_data())
    elif a.cmd == "backtest":
        from .config import load_config

        cfg = load_config()
        mc = cfg["models"]
        from .models import NIXTLA, ZERO_SHOT, is_neural

        heavy = lambda m: is_neural(m) or m in NIXTLA or m in ZERO_SHOT or m in ("conformal", "aci", "vol_lstm")
        means = [m for m in [*mc["references"], *mc["mean_candidates"], *mc["benchmarks"]] if not (a.no_np and heavy(m))]
        vols = [v for v in [*mc["vol_candidates"], *mc.get("vol_benchmarks", [])] if not (a.no_np and heavy(v))]
        if a.only:
            pipeline.backtest(cfg, means=means, vols=vols, n_folds=a.folds, test_size=a.test_size,
                              only=a.only.split(","))
            return
        out = pipeline.backtest_from_records(cfg, log=not a.no_mlflow) if a.from_records else \
            pipeline.backtest(cfg, means=means, vols=vols, n_folds=a.folds, test_size=a.test_size, log=not a.no_mlflow)
        s_ = out["summary"]
        print(s_[s_["h"] == "all"].round(4).to_string(index=False))
        print(out["var"].round(4).to_string(index=False))
        print(out["dm"].round(4).to_string(index=False))
        print(out["ablation"].round(4).to_string(index=False))
    elif a.cmd == "eda":
        from .eda import run as eda_run

        eda_run()
    elif a.cmd == "analyze":
        from .np_analysis import run as analyze_run

        analyze_run(mean=a.model)
    elif a.cmd == "predict":
        pipeline.predict()
    elif a.cmd == "evaluate":
        pipeline.evaluate()
    elif a.cmd == "retrain":
        pipeline.retrain(reason="manuel")
    elif a.cmd == "daily":
        pipeline.daily(retrain_weekday=a.retrain_weekday, skip_download=a.skip_download)
    elif a.cmd == "replay":
        from .replay import run

        out = run(with_np=a.with_np, log=not a.no_mlflow)
        print(out["summary"].round(4).to_string(index=False))
        print(out["timeline"].to_string(index=False))
    elif a.cmd == "tune":
        from .experiments import tune, tune_nn

        if a.model.startswith("np"):
            tune(a.trials, a.model)
        else:
            tune_nn(a.model, a.trials)
    elif a.cmd == "seeds":
        from .config import load_config
        from .experiments import seed_sensitivity

        base = load_config()["neuralprophet"]["seed"]
        seed_sensitivity([base + i for i in range(a.n)], a.model)


if __name__ == "__main__":
    main()
