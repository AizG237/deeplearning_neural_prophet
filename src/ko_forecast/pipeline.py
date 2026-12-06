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
from .evaluation import compare, recent_origins, run_backtest, summarize, holdout_origins, var_backtest
from .gate import decide, spec_for
from .models import Forecaster, build_mean, build_vol

CHAMPION = ARTIFACTS / "champion.json"
HISTORY = ARTIFACTS / "retrain_history.csv"
BACKTEST_DIR = ARTIFACTS / "backtest"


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


# --------------------------------------------------------------------------- prédiction
def predict(cfg: dict | None = None, data: pd.DataFrame | None = None) -> int:
    """Prévoit les h prochaines séances pour le champion, la baseline et les challengers.
    Chaque modèle est ré-estimé sur les données jusqu'à la coupure du dernier réentraînement
    (même graine, donc même modèle), puis conditionne sur l'historique à jour."""
    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg) if data is None else data
    state = load_champion(cfg)
    cutoff = pd.Timestamp(state["cutoff"]) if state["cutoff"] else data.index[-1]
    train = data[data.index <= cutoff]
    h, alpha = int(cfg["forecast"]["horizon"]), float(cfg["forecast"]["alpha"])
    champ = champion_spec(state)
    m_cands, v_cands = cfg["models"]["mean_candidates"], cfg["models"]["vol_candidates"]

    # mêmes spécifications que celles comparées par le contrôle de promotion (gate.spec_for),
    # pour que le réentraînement puisse s'appuyer sur les prévisions live
    roles = {champ: "champion"}
    roles.setdefault(f"naive+{state['vol']}", "baseline")
    for m in m_cands:
        roles.setdefault(spec_for("mean", m), "challenger")
    for v in v_cands:
        roles.setdefault(spec_for("vol", v), "challenger")

    means = {m: build_mean(m, cfg).fit(train) for m in {s.split("+")[0] for s in roles}}
    vols = {v: build_vol(v, cfg).fit(train) for v in {s.split("+")[1] for s in roles}}
    origin, last = data.index[-1], float(data["close"].iloc[-1])
    rows = []
    for spec, role in roles.items():
        m, v = spec.split("+")
        f = Forecaster(means[m], vols[v]).forecast(data, h)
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
    m_cands, v_cands = cfg["models"]["mean_candidates"], cfg["models"]["vol_candidates"]
    specs = [spec_for("mean", m) for m in m_cands] + [spec_for("vol", v) for v in v_cands]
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
    d_vol = decide(rec, "vol", state["vol"], cfg["models"]["vol_candidates"], cfg)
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
                          "champion_QLIKE": g.loc[spec_for("vol", d_vol["new"]), "QLIKE"],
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
             progress: bool = True) -> dict[str, pd.DataFrame]:
    """Backtest complet sur les dernières fenêtres de test : toutes les combinaisons moyenne x volatilité."""
    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg)
    b, h, alpha = cfg["backtest"], int(cfg["forecast"]["horizon"]), float(cfg["forecast"]["alpha"])
    means = means or cfg["models"]["mean_candidates"]
    vols = vols or cfg["models"]["vol_candidates"]
    n_folds, test_size = n_folds or b["n_folds"], test_size or b["test_size"]
    pos = holdout_origins(len(data), n_folds, test_size, h, step=1)
    specs = [f"{m}+{v}" for m in means for v in vols]
    rec = run_backtest(data, specs, pos, h, alpha, cfg, test_start=int(pos[0]), test_size=test_size,
                       progress=progress)
    summary = summarize(rec, alpha)
    by_fold = summarize(rec, alpha, by=("model", "fold"))
    var = var_backtest(rec, alpha)
    dm = pd.DataFrame([compare(rec, spec_for("mean", m), spec_for("mean", "naive"), "ae", h, 1)
                       for m in means if m != "naive"] +
                      [compare(rec, spec_for("vol", v), spec_for("vol", "ewma"), "qlike", h, 1)
                       for v in vols if v != "ewma"])
    out = {"summary": summary, "by_fold": by_fold, "var": var, "dm": dm}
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
                    tracking.log_params(build_mean(m, cfg).params() if not m.startswith("np") else
                                        {k: cfg["neuralprophet"][k] for k in ("n_lags", "epochs", "learning_rate")},
                                        prefix="mean.")
                    tracking.log_summary_metrics(summary, spec)
            for k, df in out.items():
                tracking.log_frame(df, f"{k}.csv")
    return out
