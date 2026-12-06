"""Complément : le système s'améliore-t-il avec le temps ?

On rejoue la boucle de production sur l'historique (depuis replay.start), séance par séance,
sans jamais utiliser de données futures, et on compare plusieurs politiques de réentraînement :

  static          : estimé une fois au début, jamais réentraîné
  monthly         : réentraîné tous les 21 jours, fenêtre croissante
  weekly          : réentraîné tous les 5 jours, fenêtre croissante
  weekly_rolling  : réentraîné tous les 5 jours, fenêtre glissante (~3 ans)
  gate            : chaque semaine, choix champion / challenger avec le même contrôle de
                    promotion que la production (gate.decide) sur les 26 semaines passées

Les résultats sont mensuels : on voit si, et quand, une politique fait mieux qu'une autre.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import tracking
from .config import ARTIFACTS, load_config
from .data import build_dataset
from .evaluation import add_losses, component_paths, var_backtest
from .gate import decide, spec_for
from .models import build_mean, build_vol

REPLAY_DIR = ARTIFACTS / "replay"
POLICIES = {"static": (10**9, None), "monthly": (21, None), "weekly": (5, None), "weekly_rolling": (5, "rolling")}


def _records(data, positions, h, alpha, mean_paths, vol_paths, label, kind):
    from scipy import stats

    r = data["r"].to_numpy()
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for pos in positions:
        y = np.cumsum(r[pos + 1: pos + 1 + h])
        mu, sd = np.cumsum(mean_paths[pos]), np.sqrt(np.cumsum(vol_paths[pos]))
        for k in range(h):
            rows.append((data.index[pos], pos, label, kind, k + 1, mu[k], sd[k], y[k]))
    rec = pd.DataFrame(rows, columns=["origin", "pos", "model", "kind", "h", "mu", "sd", "y"])
    rec["lo"], rec["hi"] = rec["mu"] - z * rec["sd"], rec["mu"] + z * rec["sd"]
    return rec


def _gate_policy(rec: pd.DataFrame, kind: str, candidates: list[str], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sélection hebdomadaire parmi les candidats « weekly », sur les seules origines échues."""
    weeks = cfg["promotion"]["eval_weeks"]
    h = int(cfg["forecast"]["horizon"])
    current = cfg["promotion"]["initial_mean"] if kind == "mean" else cfg["promotion"]["initial_vol"]
    if current not in candidates:  # la simulation porte sur les modèles rapides
        current = candidates[0]
    # candidats réentraînés chaque semaine ; NeuralProphet (lourd) est réentraîné chaque mois
    weekly = rec[rec["model"].str.endswith("|weekly") | (rec["model"] == "np+ewma|monthly")].copy()
    weekly["model"] = weekly["model"].str.replace(r"\|.*$", "", regex=True)
    origins = np.sort(weekly["origin"].unique())
    chosen, timeline = [], []
    for i in range(0, len(origins), 5):
        block = origins[i: i + 5]
        past = origins[max(0, i - h - weeks * 5): max(0, i - h)]  # prévisions déjà échues
        if len(past) >= 60:
            d = decide(weekly[weekly["origin"].isin(past)], kind, current, candidates, cfg)
            if d["changed"]:
                timeline.append({"date": block[0], "kind": kind, "from": current, "to": d["new"], "reason": d["reason"]})
            current = d["new"]
        sel = weekly[(weekly["origin"].isin(block)) & (weekly["model"] == spec_for(kind, current))].copy()
        sel["model"] = f"{kind}:gate"
        sel["champion"] = current
        chosen.append(sel)
    return pd.concat(chosen, ignore_index=True), pd.DataFrame(timeline)


def policy_tests(rec: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Diebold-Mariano entre politiques : réentraîner apporte-t-il un gain significatif ?"""
    from .evaluation import compare

    h = int(cfg["forecast"]["horizon"])
    pairs = []
    for v in cfg["models"]["vol_candidates"]:
        if v in ("ewma", "conformal"):
            continue
        base = f"naive+{v}"
        pairs += [("vol", f"{base}|weekly", f"{base}|static"), ("vol", f"{base}|monthly", f"{base}|static"),
                  ("vol", f"{base}|weekly", f"{base}|monthly"), ("vol", f"{base}|weekly", f"{base}|weekly_rolling")]
    pairs += [("vol", "vol:gate", "naive+ewma|weekly"), ("vol", "vol:gate", "naive+gjr_t|static"),
              ("mean", "mean:gate", "naive+ewma|weekly"), ("mean", "drift+ewma|weekly", "naive+ewma|weekly")]
    present = set(rec["model"].unique())
    rows = []
    for kind, a, b in pairs:
        if a in present and b in present:
            t = compare(rec, a, b, "qlike" if kind == "vol" else "ae", h, 1)
            rows.append({"kind": kind, "a": a, "b": b, "mean_loss_diff": t["mean_diff"], "dm_stat": t["stat"],
                         "p_a_better": t["p_a_better"], "p_two_sided": t["p_two_sided"]})
    return pd.DataFrame(rows)


def run(cfg: dict | None = None, with_np: bool = False, log: bool = True) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    data = build_dataset(cfg=cfg)
    h, alpha = int(cfg["forecast"]["horizon"]), float(cfg["forecast"]["alpha"])
    start = int(np.searchsorted(data.index, pd.Timestamp(cfg["replay"]["start"])))
    positions = np.arange(start, len(data) - h)
    window = int(cfg["replay"]["rolling_window"])
    zero = {p: np.zeros(h) for p in positions}
    ewma = component_paths(data, build_vol("ewma", cfg), positions, h)

    vol_names = [v for v in cfg["models"]["vol_candidates"] if v != "conformal"]  # conforme : lié à NeuralProphet
    mean_names = ["naive", "drift", "ma20"] + (["np"] if with_np else [])
    recs = []
    for v in vol_names:
        for pol, (every, win) in POLICIES.items():
            if v == "ewma" and pol != "weekly":
                continue  # EWMA n'a aucun paramètre estimé : toutes les politiques sont identiques
            print(f"[replay] vol {v} / {pol}", flush=True)
            paths = ewma if v == "ewma" else component_paths(
                data, build_vol(v, cfg), positions, h, window if win else None, every)
            recs.append(_records(data, positions, h, alpha, zero, paths, f"naive+{v}|{pol}", "vol"))
    for m in mean_names:
        pols = {"monthly": POLICIES["monthly"]} if m == "np" else POLICIES
        for pol, (every, win) in pols.items():
            if m in ("naive", "ma20") and pol != "weekly":
                continue  # aucun paramètre estimé
            print(f"[replay] mean {m} / {pol}", flush=True)
            paths = component_paths(data, build_mean(m, cfg), positions, h, window if win else None,
                                    every, progress=m == "np")
            recs.append(_records(data, positions, h, alpha, paths, ewma, f"{m}+ewma|{pol}", "mean"))
    rec = add_losses(pd.concat(recs, ignore_index=True), alpha)

    gate_v, tl_v = _gate_policy(rec[rec["kind"] == "vol"], "vol", vol_names, cfg)
    gate_m, tl_m = _gate_policy(rec[rec["kind"] == "mean"], "mean", mean_names, cfg)
    gate_v["kind"], gate_m["kind"] = "vol", "mean"
    rec = pd.concat([rec, gate_v, gate_m], ignore_index=True)
    timeline = pd.concat([tl_v, tl_m], ignore_index=True)

    rec["month"] = pd.to_datetime(rec["origin"]).dt.to_period("M").astype(str)
    rec["year"] = pd.to_datetime(rec["origin"]).dt.year
    naive_abs = rec[rec["kind"] == "mean"].groupby(["month"])["y"].apply(lambda s: s.abs().mean())

    def agg(g):
        h1 = g[g["h"] == 1]
        return pd.Series({"MAE": g["ae"].mean(), "QLIKE": g["qlike"].mean(), "Coverage": g["inside"].mean(),
                          "var_hit_rate": (h1["y"] < h1["lo"]).mean(), "n": g["origin"].nunique()})

    monthly = rec.groupby(["kind", "model", "month"]).apply(agg, include_groups=False).reset_index()
    monthly["MASE"] = monthly["MAE"] / monthly["month"].map(naive_abs)
    yearly = rec.groupby(["kind", "model", "year"]).apply(agg, include_groups=False).reset_index()
    overall = rec.groupby(["kind", "model"]).apply(agg, include_groups=False).reset_index()
    overall["MASE"] = overall["MAE"] / rec[rec["kind"] == "mean"]["y"].abs().mean()
    var = var_backtest(rec[rec["kind"] == "vol"], alpha)
    overall = overall.merge(var[["model", "kupiec_p", "christoffersen_p"]], on="model", how="left")

    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    out = {"monthly": monthly, "yearly": yearly, "summary": overall, "timeline": timeline,
           "tests": policy_tests(rec, cfg)}
    for k, df in out.items():
        df.to_csv(REPLAY_DIR / f"{k}.csv", index=False)
    rec.to_parquet(REPLAY_DIR / "records.parquet")
    meta = {"start": str(data.index[start].date()), "end": str(data.index[-1].date()),
            "n_origins": int(len(positions)), "with_np": with_np}
    (REPLAY_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if log:
        tracking.setup("replay")
        with tracking.run(f"replay-{meta['end']}", tags={"type": "replay"}):
            tracking.log_params(meta)
            for _, r in overall.iterrows():
                key = r["model"].replace("|", "__").replace("+", "_").replace(":", "_")
                tracking._mlflow().log_metrics({f"{key}.QLIKE": r["QLIKE"], f"{key}.Coverage": r["Coverage"],
                                                 f"{key}.MASE": r["MASE"]})
            for k, df in out.items():
                tracking.log_frame(df, f"{k}.csv")
    return out
