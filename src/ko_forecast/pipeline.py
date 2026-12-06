"""Tâches du projet : backtest (expérience), prédiction quotidienne, évaluation, réentraînement.

Boucle de production (voir `daily`) :
    mise à jour des données -> évaluation des prévisions échues + surveillance
    -> réentraînement si c'est le jour prévu ou si une alerte l'exige -> prévision du jour.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from . import ledger, monitoring, tracking
from .config import ARTIFACTS, load_config
from .data import build_dataset, data_meta, update_data
from .evaluation import (aci_live_scale, compare, holdout_origins, recent_origins, run_backtest, summarize,
                         var_backtest)
from .gate import decide, spec_for
from .models import Forecaster, build_mean, build_vol, is_neural, valid_spec

CHAMPION = ARTIFACTS / "champion.json"
HISTORY = ARTIFACTS / "retrain_history.csv"
BACKTEST_DIR = ARTIFACTS / "backtest"
PATHS_CACHE = ARTIFACTS / "tmp" / "paths"  # prévisions par composant (non versionné)


ARCH_LABELS = {"lstm": "LSTM", "nhits": "N-HiTS", "patchtst": "PatchTST", "tft": "TFT", "dlinear": "DLinear",
               "chronos2": "Chronos-2", "timesfm": "TimesFM 2.5", "tirex": "TiRex"}


# --------------------------------------------------------------------------- état du champion
def load_champion(cfg: dict) -> dict:
    if CHAMPION.exists():
        return json.loads(CHAMPION.read_text(encoding="utf-8"))
    p = cfg["promotion"]
    return {"mean": p["initial_mean"], "vol": p["initial_vol"], "cutoff": None, "version": None,
            "since": None, "updated_at": None}


def save_champion(state: dict) -> None:
    CHAMPION.parent.mkdir(parents=True, exist_ok=True)
    CHAMPION.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def champion_spec(state: dict) -> str:
    return f"{state['mean']}+{state['vol']}"


def gate_specs(cfg: dict, champion_mean: str) -> dict[str, str]:
    """Spécifications comparées par le contrôle de promotion, avec leur rôle : variantes de
    NeuralProphet (challengers), références (naïf, dérive) et intervalles autour de la moyenne du
    champion. Écrites chaque jour dans le registre, pour que le réentraînement puisse s'appuyer
    sur des prévisions live."""
    out = {}
    for m in cfg["models"]["mean_candidates"]:
        out[spec_for("mean", m)] = "challenger"
    for m in cfg["models"]["references"]:
        out[spec_for("mean", m)] = "reference"
    for v in cfg["models"]["vol_candidates"]:
        out.setdefault(spec_for("vol", v, champion_mean), "challenger")
    return {s: r for s, r in out.items() if valid_spec(s)}


# --------------------------------------------------------------------------- prédiction
def predict(cfg: dict | None = None, data: pd.DataFrame | None = None) -> int:
    """Prévoit les h prochaines séances pour le champion, les références et les challengers.
    Chaque modèle est ré-estimé sur les données jusqu'à la coupure du dernier réentraînement
    (même graine, donc même modèle), puis conditionne sur l'historique à jour."""
    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg) if data is None else data
    state = load_champion(cfg)
    cutoff = pd.Timestamp(state["cutoff"]) if state["cutoff"] else data.index[-1]
    train = data[data.index <= cutoff]
    h, alpha = int(cfg["forecast"]["horizon"]), float(cfg["forecast"]["alpha"])
    champ = champion_spec(state)
    roles = {champ: "champion"}
    for spec, role in gate_specs(cfg, state["mean"]).items():
        roles.setdefault(spec, role)

    means = {m: build_mean(m, cfg).fit(train) for m in {s.split("+")[0] for s in roles}}
    vols = {v: build_vol(v, cfg).fit(train) for v in {s.split("+")[1] for s in roles}}
    ev = pd.read_csv(ledger.LEDGER_EVAL, parse_dates=["origin"]) if ledger.LEDGER_EVAL.exists() else None
    gamma = float(cfg["models"]["aci_gamma"])
    origin, last = data.index[-1], float(data["close"].iloc[-1])
    rows = []
    for spec, role in roles.items():
        m, v = spec.split("+")
        vol = build_vol(v, cfg) if v in ("conformal", "aci") else vols[v]
        if v == "aci":  # facteur adaptatif issu des échéances réalisées de cette même spécification
            vol.scale = aci_live_scale(ev, spec, h, alpha, gamma)
        f = Forecaster(means[m], vol).forecast(data, h)
        lo, hi = f.interval(alpha)
        for k in range(h):
            rows.append({"issued_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                         "origin": origin, "model": spec, "role": role, "mean": m, "vol": v,
                         "model_version": state.get("version") if role == "champion" else None,
                         "cutoff": str(cutoff.date()), "h": k + 1, "mu": f.cum_mu[k], "sd": f.cum_sd[k],
                         "lo": lo[k], "hi": hi[k], "last_close": last, "price": last * np.exp(f.cum_mu[k]),
                         "price_lo": last * np.exp(lo[k]), "price_hi": last * np.exp(hi[k])})
    n = ledger.append(pd.DataFrame(rows))
    print(f"[predict] origine {origin.date()} : {n} lignes ajoutées ({len(roles)} modèles), champion {champ}")
    return n


def evaluate(cfg: dict | None = None, data: pd.DataFrame | None = None) -> dict:
    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg) if data is None else data
    ev = ledger.evaluate(data)
    report = monitoring.check(data, ev, cfg)
    print(f"[evaluate] {int(ev['y'].notna().sum()) if not ev.empty else 0} prévisions échues ; "
          f"alertes : {report['alerts'] or 'aucune'}")
    return report


# --------------------------------------------------------------------------- réentraînement
def _eval_records(data: pd.DataFrame, cfg: dict, state: dict) -> tuple[pd.DataFrame, str]:
    """Prévisions servant à comparer les candidats : le registre live s'il contient assez
    d'origines échues pour tous les candidats, sinon un backtest sur les dernières semaines."""
    specs = list(gate_specs(cfg, state["mean"]))
    if ledger.LEDGER_EVAL.exists():
        ev = pd.read_csv(ledger.LEDGER_EVAL, parse_dates=["origin"]).dropna(subset=["y"])
        ev = ev[ev["model"].isin(specs)]
        counts = ev.groupby("model")["origin"].nunique()
        if set(specs) <= set(counts.index) and counts.min() >= cfg["promotion"]["min_live_origins"]:
            keep = np.sort(ev["origin"].unique())[-cfg["promotion"]["eval_weeks"] * 5:]
            return ev[ev["origin"].isin(keep)], "live"
    h, alpha = int(cfg["forecast"]["horizon"]), float(cfg["forecast"]["alpha"])
    pos = recent_origins(len(data), cfg["promotion"]["eval_weeks"], h)
    return run_backtest(data, specs, pos, h, alpha, cfg), "backtest"


def retrain(cfg: dict | None = None, data: pd.DataFrame | None = None, reason: str = "planifié") -> dict:
    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg) if data is None else data
    state = load_champion(cfg)
    cutoff = str(data.index[-1].date())
    uri = tracking.setup("retraining")
    registry = "dagshub" if "dagshub" in uri else "local"
    rec, source = _eval_records(data, cfg, state)
    alpha = float(cfg["forecast"]["alpha"])
    summary = summarize(rec, alpha)
    d_mean = decide(rec, "mean", state["mean"], cfg["models"]["mean_candidates"], cfg)
    d_vol = decide(rec, "vol", state["vol"], cfg["models"]["vol_candidates"], cfg, other=state["mean"])
    new_spec = f"{d_mean['new']}+{d_vol['new']}"

    with tracking.run(f"retrain-{cutoff}", tags={"trigger": reason, "eval_source": source}):
        tracking.log_params({"cutoff": cutoff, "eval_source": source, "eval_weeks": cfg["promotion"]["eval_weeks"],
                             "previous_champion": champion_spec(state), "new_champion": new_spec,
                             "mean_decision": d_mean["reason"], "vol_decision": d_vol["reason"]})
        for spec in summary["model"].unique():
            with tracking.run(spec, nested=True, tags={"spec": spec}):
                tracking.log_summary_metrics(summary, spec)
        tracking.log_frame(summary, "summary.csv")
        tracking.log_frame(pd.concat([d_mean["table"].assign(kind="mean"), d_vol["table"].assign(kind="vol")]),
                           "gate.csv")
        version = tracking.log_and_register(new_spec, cutoff, cfg, alias="champion")

    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    changed = d_mean["changed"] or d_vol["changed"]
    new_state = {"mean": d_mean["new"], "vol": d_vol["new"], "cutoff": cutoff, "version": version,
                 "registry": registry,
                 "since": now if changed or not state.get("since") else state["since"], "updated_at": now,
                 "eval_source": source, "mean_reason": d_mean["reason"], "vol_reason": d_vol["reason"]}
    save_champion(new_state)
    g = summary[summary["h"] == "all"].set_index("model")
    hist = pd.DataFrame([{"date": now, "cutoff": cutoff, "trigger": reason, "eval_source": source,
                          "previous": champion_spec(state), "champion": new_spec, "changed": changed,
                          "mean_reason": d_mean["reason"], "vol_reason": d_vol["reason"],
                          "champion_MASE": g.loc[spec_for("mean", d_mean["new"]), "MASE"],
                          "champion_QLIKE": g.loc[spec_for("vol", d_vol["new"], state["mean"]), "QLIKE"],
                          "mlflow_version": version, "registry": registry}])
    hist.to_csv(HISTORY, mode="a", header=not HISTORY.exists(), index=False)
    print(f"[retrain] {champion_spec(state)} -> {new_spec} ({source}) | {d_mean['reason']} | {d_vol['reason']}")
    return new_state


def daily(cfg: dict | None = None, retrain_weekday: int = 4, skip_download: bool = False) -> None:
    """Exécution quotidienne (après la clôture US). Réentraînement le vendredi par défaut."""
    cfg = cfg or load_config()
    if not skip_download:
        print("[data]", update_data(cfg))
    data = build_dataset(cfg=cfg)
    report = evaluate(cfg, data)
    state = load_champion(cfg)
    last = data.index[-1]
    if state["cutoff"] is None:
        retrain(cfg, data, reason="initialisation")
    elif str(last.date()) == state["cutoff"]:
        print("[daily] déjà réentraîné sur cette séance")
    elif last.weekday() == retrain_weekday:
        retrain(cfg, data, reason="planifié")
    elif report["retrain_now"] and (last - pd.Timestamp(state["cutoff"])).days >= 5:
        # une alerte persistante (dérive) ne relance pas un réentraînement chaque soir
        retrain(cfg, data, reason="alerte : " + "; ".join(report["alerts"]))
    predict(cfg, data)


# --------------------------------------------------------------------------- expérience de backtest
def backtest(cfg: dict | None = None, means: list[str] | None = None, vols: list[str] | None = None,
             n_folds: int | None = None, test_size: int | None = None, log: bool = True,
             progress: bool = True, only: list[str] | None = None) -> dict[str, pd.DataFrame] | None:
    """Étude principale : backtest glissant sur les dernières fenêtres de test (jamais utilisées pour
    choisir les hyperparamètres). Moyennes : variantes de NeuralProphet (ablation), références,
    architectures neuralforecast et modèles fondation ; intervalles : conforme et modèles de volatilité.

    Les prévisions de chaque composant sont mises en cache (artifacts/tmp/paths). `only` calcule
    seulement les composants nommés (pour répartir le calcul entre plusieurs processus) ; un appel
    sans `only` assemble ensuite le backtest complet à partir du cache."""
    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg)
    b, h, alpha = cfg["backtest"], int(cfg["forecast"]["horizon"]), float(cfg["forecast"]["alpha"])
    mc = cfg["models"]
    means = means or [*mc["references"], *mc["mean_candidates"], *mc["benchmarks"]]
    vols = vols or [*mc["vol_candidates"], *mc.get("vol_benchmarks", [])]
    n_folds, test_size = n_folds or b["n_folds"], test_size or b["test_size"]
    pos = holdout_origins(len(data), n_folds, test_size, h, step=1)
    if only:
        from .evaluation import cached_paths

        for name in only:
            comp = build_vol(name, cfg) if name in vols and name not in means else build_mean(name, cfg)
            if name in ("conformal", "aci"):
                continue
            cached_paths(data, comp, list(map(int, pos)), h, PATHS_CACHE, progress=progress,
                         conformal={} if is_neural(name) else None)
        return None
    specs = [f"{m}+{v}" for m in means for v in vols if valid_spec(f"{m}+{v}")]
    rec = run_backtest(data, specs, pos, h, alpha, cfg, test_start=int(pos[0]), test_size=test_size,
                       progress=progress, cache=PATHS_CACHE)
    return finalize_backtest(rec, cfg, means, vols, data, n_folds, test_size, log)


def backtest_from_records(cfg: dict | None = None, log: bool = True) -> dict[str, pd.DataFrame]:
    """Recalcule les tables à partir de records.parquet (sans réentraîner), en rejouant ACI
    sur les intervalles conformes : utile après un changement de la seule couche d'intervalle."""
    from .evaluation import apply_aci

    cfg = cfg or load_config()
    rec = pd.read_parquet(BACKTEST_DIR / "records.parquet")
    rec = rec[rec["vol"] != "aci"].drop(columns=[c for c in ("ae", "se", "inside", "interval_score", "qlike")
                                                 if c in rec])
    alpha = float(cfg["forecast"]["alpha"])
    rec = apply_aci(rec, "conformal", alpha, float(cfg["models"]["aci_gamma"]))
    meta = json.loads((BACKTEST_DIR / "meta.json").read_text(encoding="utf-8"))
    means = list(dict.fromkeys(rec["mean"].tolist()))
    vols = list(dict.fromkeys(rec["vol"].tolist()))
    return finalize_backtest(rec, cfg, means, vols, build_dataset(cfg=cfg), meta["n_folds"], meta["test_size"], log)


def finalize_backtest(rec: pd.DataFrame, cfg: dict, means: list[str], vols: list[str], data: pd.DataFrame,
                      n_folds: int, test_size: int, log: bool = True) -> dict[str, pd.DataFrame]:
    """Tables de résultats (et journalisation MLflow) à partir des enregistrements du backtest."""
    h, alpha = int(cfg["forecast"]["horizon"]), float(cfg["forecast"]["alpha"])
    specs = sorted(rec["model"].unique())
    pos = np.sort(rec["pos"].unique())
    summary = summarize(rec, alpha)
    by_fold = summarize(rec, alpha, by=("model", "fold"))
    var = var_backtest(rec, alpha)
    dm = pd.DataFrame([compare(rec, spec_for("mean", m), spec_for("mean", "naive"), "ae", h, 1)
                       for m in means if m != "naive"] +
                      [compare(rec, spec_for("vol", v, base), spec_for("vol", "ewma", base), "qlike", h, 1)
                       for base in ("np", "naive") if base in means
                       for v in vols if v != "ewma" and valid_spec(spec_for("vol", v, base))])
    # Ablation : chaque choix de conception contre l'alternative ; architectures contre NeuralProphet
    pairs = [("np", "np_level", "rendements vs cours en niveau (approche du notebook initial)", "ae"),
             ("np", "np_default", "hyperparamètres Optuna vs configuration initiale", "ae"),
             ("np_exog", "np", "avec vs sans sous-jacents (PEP, XLP, S&P 500, VIX)", "ae"),
             ("np_ens", "np", "ensemble de graines vs graine unique", "ae"),
             ("np", "chronos", "NeuralProphet entraîné vs modèle fondation Chronos (zero-shot)", "ae"),
             ("np", "drift", "NeuralProphet vs marche aléatoire avec dérive", "ae"),
             ("tft_exog", "tft", "TFT : avec vs sans sous-jacents", "ae"),
             ("chronos2_exog", "chronos2", "Chronos-2 : avec vs sans sous-jacents (zero-shot)", "ae"),
             ("chronos2", "chronos", "Chronos-2 vs Chronos-Bolt (génération 2025 vs 2024)", "ae"),
             *[("np", m, f"NeuralProphet vs {ARCH_LABELS[m]}", "ae") for m in ARCH_LABELS],
             ("vol_lstm", "har", "volatilité : LSTM vs HAR-RV", "qlike"),
             ("vol_lstm", "garch", "volatilité : LSTM vs GARCH(1,1)", "qlike"),
             ("vol_lstm", "gjr_t", "volatilité : LSTM vs GJR-GARCH-t", "qlike")]
    rows = []
    for a, b, label, loss in pairs:
        kind = "vol" if loss == "qlike" else "mean"
        pool = vols if kind == "vol" else means
        if a in pool and b in pool:
            rows.append({"comparaison": label, **compare(rec, spec_for(kind, a), spec_for(kind, b), loss, h, 1)})
    ablation = pd.DataFrame(rows)
    out = {"summary": summary, "by_fold": by_fold, "var": var, "dm": dm, "ablation": ablation}
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    for k, df in out.items():
        df.to_csv(BACKTEST_DIR / f"{k}.csv", index=False)
    rec.to_parquet(BACKTEST_DIR / "records.parquet")
    meta = {"run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "test_start": str(data.index[pos[0] + 1].date()), "test_end": str(data.index[-1].date()),
            "n_folds": n_folds, "test_size": test_size, "n_origins": len(pos), "data": data_meta()}
    (BACKTEST_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if log:
        tracking.setup("backtest")
        with tracking.run(f"backtest-{meta['test_end']}", tags={"type": "backtest"}):
            tracking.log_params({"n_folds": n_folds, "test_size": test_size, "horizon": h, "alpha": alpha,
                                 "test_start": meta["test_start"], "test_end": meta["test_end"]})
            for spec in specs:
                m, v = spec.split("+")
                with tracking.run(spec, nested=True, tags={"spec": spec, "mean": m, "vol": v}):
                    tracking.log_params(build_mean(m, cfg).params(), prefix="mean.")
                    tracking.log_summary_metrics(summary, spec)
            for k, df in out.items():
                tracking.log_frame(df, f"{k}.csv")
    return out
