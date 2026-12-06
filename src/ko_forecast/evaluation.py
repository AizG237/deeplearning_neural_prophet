"""Banc d'évaluation : backtest glissant (rolling-origin), métriques et tests statistiques.

Protocole : à chaque origine t (dernière séance connue), chaque modèle n'a vu que data[:t+1].
Il est ré-estimé tous les `refit_every` jours, et conditionne toujours sur l'historique à jour.
On prévoit les rendements cumulés de t+1 à t+h, comparés aux rendements réalisés.

Métriques (en log-rendements cumulés) :
- MAE, RMSE ; MASE = MAE / MAE du naïf (rendement nul). < 1 : meilleur que « demain = aujourd'hui » ;
- exactitude directionnelle (prévisions non nulles uniquement) ;
- couverture et score d'intervalle (Winkler) de l'intervalle à 1 - alpha ;
- QLIKE (Patton, 2011) pour la variance prévue, proxy = rendement cumulé au carré ;
- VaR à alpha/2 sur 1 jour : tests de Kupiec (fréquence) et de Christoffersen (indépendance).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from .models import build_mean, build_vol, split_spec, valid_spec
from .models.base import Component


# --------------------------------------------------------------------------- origines
def holdout_origins(n: int, n_folds: int, test_size: int, h: int, step: int = 1) -> np.ndarray:
    """Positions des origines couvrant les `n_folds * test_size` dernières séances."""
    first = n - n_folds * test_size - 1
    if first < 250:
        raise ValueError("Historique trop court pour ce découpage")
    return np.arange(first, n - h, step)


def recent_origins(n: int, weeks: int, h: int, step: int = 1) -> np.ndarray:
    return np.arange(n - h - weeks * 5, n - h, step)


# --------------------------------------------------------------------------- backtest
def component_paths(data: pd.DataFrame, comp: Component, positions: Iterable[int], h: int,
                    window: int | None = None, refit_every: int | None = None,
                    progress: bool = False, conformal: dict | None = None) -> dict[int, np.ndarray]:
    """Prévisions d'un composant à chaque origine, avec ré-estimation périodique.
    Si `conformal` est un dict et le composant est NeuralProphet, on y range la variance
    équivalente de son intervalle conforme à chaque origine.
    Un composant qui sait prévoir plusieurs origines d'un coup (`predict_many` : réseaux
    neuralforecast, modèles fondation) reçoit en bloc les origines situées entre deux
    ré-estimations ; il ne doit utiliser, pour chaque origine p, que data[:p + 1]."""
    every = refit_every or comp.refit_every
    out, last_fit = {}, None
    positions = list(positions)
    if hasattr(comp, "predict_many") and window is None:
        i = 0
        while i < len(positions):
            start = positions[i]
            block = [p for p in positions[i:] if p - start < every]
            comp.fit(data.iloc[: start + 1])
            out.update(comp.predict_many(data, block, h))
            i += len(block)
            if progress:
                print(f"  {comp.name}: {i}/{len(positions)}", flush=True)
        return {p: np.asarray(out[p], float) for p in positions}
    for i, pos in enumerate(positions):
        start = 0 if window is None else max(0, pos + 1 - window)
        hist = data.iloc[start: pos + 1]
        if last_fit is None or pos - last_fit >= every:
            comp.fit(hist)
            last_fit = pos
        out[pos] = np.asarray(comp.predict(hist, h), float)
        if conformal is not None and hasattr(comp, "conformal_var"):
            conformal[pos] = comp.conformal_var(h)
        if progress and (i % 20 == 0 or i == len(positions) - 1):
            print(f"  {comp.name}: {i + 1}/{len(positions)}", flush=True)
    return out


def _cache_key(data: pd.DataFrame, comp: Component, positions: list[int], h: int, window, every) -> str:
    import hashlib
    import json

    blob = json.dumps({"data": pd.util.hash_pandas_object(data, index=True).sum().item(), "name": comp.name,
                       "params": comp.params(), "pos": [positions[0], positions[-1], len(positions)], "h": h,
                       "window": window, "every": every}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cached_paths(data: pd.DataFrame, comp: Component, positions: list[int], h: int, cache=None,
                 window: int | None = None, refit_every: int | None = None, progress: bool = False,
                 conformal: dict | None = None) -> dict[int, np.ndarray]:
    """`component_paths` avec cache disque (un fichier par composant) : permet de calculer les
    composants dans des processus séparés, puis d'assembler le backtest sans rien recalculer.
    La clé inclut les données, les paramètres, les origines et le rythme de ré-estimation."""
    if cache is None:
        return component_paths(data, comp, positions, h, window, refit_every, progress, conformal)
    import pickle
    from pathlib import Path

    f = Path(cache) / f"{comp.name}-{_cache_key(data, comp, positions, h, window, refit_every)}.pkl"
    if f.exists():
        saved = pickle.loads(f.read_bytes())
        if conformal is not None:
            conformal.update(saved["conformal"])
        if progress:
            print(f"  {comp.name}: lu depuis le cache ({f.name})", flush=True)
        return saved["paths"]
    conf: dict = {}
    paths = component_paths(data, comp, positions, h, window, refit_every, progress, conf)
    if conformal is not None:
        conformal.update(conf)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps({"paths": paths, "conformal": conf}))
    return paths


def run_backtest(data: pd.DataFrame, specs: list[str], positions: Iterable[int], h: int, alpha: float,
                 cfg: dict | None = None, window: int | None = None, refit_every: dict | None = None,
                 test_start: int | None = None, test_size: int | None = None,
                 progress: bool = False, cache=None) -> pd.DataFrame:
    """Backtest de spécifications « moyenne+volatilité ». Chaque composant distinct n'est
    estimé qu'une fois, puis combiné. Renvoie une ligne par (origine, modèle, horizon)."""
    refit_every = refit_every or {}
    positions = [int(p) for p in positions if p + h < len(data)]
    specs = [s for s in specs if valid_spec(s)]
    means = {m for m, _ in map(split_spec, specs)}
    vols = {v for _, v in map(split_spec, specs)} - {"conformal", "aci"}
    conf: dict[str, dict] = {m: {} for m in means}
    mean_paths = {m: cached_paths(data, build_mean(m, cfg), positions, h, cache, window, refit_every.get(m),
                                  progress, conformal=conf[m]) for m in sorted(means)}
    vol_paths = {v: cached_paths(data, build_vol(v, cfg), positions, h, cache, window, refit_every.get(v), progress)
                 for v in sorted(vols)}
    r = data["r"].to_numpy()
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for pos in positions:
        y = np.cumsum(r[pos + 1: pos + 1 + h])
        for spec in specs:
            m, v = split_spec(spec)
            var = conf[m][pos] if v in ("conformal", "aci") else vol_paths[v][pos]
            mu, sd = np.cumsum(mean_paths[m][pos]), np.sqrt(np.cumsum(var))
            for k in range(h):
                rows.append((data.index[pos], pos, spec, m, v, k + 1, mu[k], sd[k], y[k]))
    rec = pd.DataFrame(rows, columns=["origin", "pos", "model", "mean", "vol", "h", "mu", "sd", "y"])
    rec["lo"], rec["hi"] = rec["mu"] - z * rec["sd"], rec["mu"] + z * rec["sd"]
    if (rec["vol"] == "aci").any():  # ACI : rejoué en ligne sur les échéances réalisées, sans regarder le futur
        from .config import load_config

        gamma = float((cfg or load_config())["models"]["aci_gamma"])
        aci = rec[rec["vol"] == "aci"].assign(vol="conformal")
        rec = pd.concat([rec[rec["vol"] != "aci"], apply_aci(aci, "conformal", alpha, gamma)[lambda d: d["vol"] == "aci"]],
                        ignore_index=True)
    if test_start is not None and test_size:
        rec["fold"] = (rec["pos"] - test_start) // test_size
    return rec


# --------------------------------------------------------------------------- métriques
def add_losses(rec: pd.DataFrame, alpha: float) -> pd.DataFrame:
    rec = rec.copy()
    e = rec["y"] - rec["mu"]
    rec["ae"], rec["se"] = e.abs(), e ** 2
    rec["inside"] = (rec["y"] >= rec["lo"]) & (rec["y"] <= rec["hi"])
    below, above = (rec["lo"] - rec["y"]).clip(lower=0), (rec["y"] - rec["hi"]).clip(lower=0)
    rec["interval_score"] = (rec["hi"] - rec["lo"]) + 2 / alpha * (below + above)
    var = rec["sd"] ** 2
    rec["qlike"] = np.log(var) + rec["y"] ** 2 / var
    return rec


def _summary(g: pd.DataFrame) -> pd.Series:
    nz = g["mu"] != 0
    return pd.Series({
        "n": len(g),
        "MAE": g["ae"].mean(),
        "RMSE": math.sqrt(g["se"].mean()),
        "MASE": g["ae"].mean() / g["y"].abs().mean(),
        "DirAcc": (np.sign(g.loc[nz, "mu"]) == np.sign(g.loc[nz, "y"])).mean() if nz.any() else np.nan,
        "Coverage": g["inside"].mean(),
        "IntervalScore": g["interval_score"].mean(),
        "QLIKE": g["qlike"].mean(),
    })


def summarize(rec: pd.DataFrame, alpha: float, by: tuple[str, ...] = ("model",)) -> pd.DataFrame:
    """Métriques par modèle et horizon, plus une ligne h='all' (moyenne des horizons)."""
    rec = add_losses(rec, alpha) if "ae" not in rec else rec
    by = list(by)
    per_h = rec.groupby(by + ["h"]).apply(_summary, include_groups=False).reset_index()
    per_h["h"] = per_h["h"].astype(str)
    overall = rec.groupby(by).apply(_summary, include_groups=False).reset_index()
    overall["h"] = "all"
    out = pd.concat([per_h, overall], ignore_index=True)
    return out.sort_values(by + ["h"]).reset_index(drop=True)


# --------------------------------------------------------------------------- tests
def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 0) -> dict:
    """Diebold-Mariano avec correction de Harvey-Leybourne-Newbold.
    d = perte(a) - perte(b) ; `p_a_better` : p-value unilatérale de « a a une perte plus faible »."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 10 or np.allclose(d, 0):
        return {"n": n, "mean_diff": float(d.mean()) if n else np.nan, "stat": np.nan,
                "p_two_sided": np.nan, "p_a_better": np.nan}
    dc = d - d.mean()
    gamma = [np.dot(dc[k:], dc[: n - k]) / n for k in range(lag + 1)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        var = gamma[0] / n
    stat = d.mean() / math.sqrt(var)
    stat *= math.sqrt((n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n)  # HLN
    return {"n": n, "mean_diff": float(d.mean()), "stat": float(stat),
            "p_two_sided": float(2 * stats.t.sf(abs(stat), n - 1)),
            "p_a_better": float(stats.t.cdf(stat, n - 1))}


def kupiec(hits: np.ndarray, p: float) -> dict:
    hits = np.asarray(hits, bool)
    n, x = len(hits), int(hits.sum())
    if n == 0:
        return {"n": 0, "hits": 0, "rate": np.nan, "p_value": np.nan}
    pi = x / n
    ll0 = (n - x) * math.log(1 - p) + x * math.log(p)
    ll1 = (n - x) * math.log(1 - pi) + x * math.log(pi) if 0 < x < n else 0.0
    lr = -2 * (ll0 - ll1)
    return {"n": n, "hits": x, "rate": pi, "p_value": float(stats.chi2.sf(lr, 1))}


def christoffersen(hits: np.ndarray) -> dict:
    """Test d'indépendance des dépassements (grappes de dépassements = VaR mal adaptée)."""
    h = np.asarray(hits, int)
    if len(h) < 2:
        return {"p_value": np.nan}
    prev, cur = h[:-1], h[1:]
    n00, n01 = int(((prev == 0) & (cur == 0)).sum()), int(((prev == 0) & (cur == 1)).sum())
    n10, n11 = int(((prev == 1) & (cur == 0)).sum()), int(((prev == 1) & (cur == 1)).sum())

    def ll(a, b, p):
        return (a * math.log(1 - p) if a else 0.0) + (b * math.log(p) if b else 0.0)

    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    if p in (0.0, 1.0):
        return {"p_value": np.nan}
    lr = -2 * (ll(n00 + n10, n01 + n11, p) - ll(n00, n01, p01) - ll(n10, n11, p11))
    return {"p_value": float(stats.chi2.sf(lr, 1))}


def var_backtest(rec: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """VaR 1 jour à alpha/2 (= borne basse de l'intervalle à h=1), par modèle."""
    rows = []
    for model, g in rec[rec["h"] == 1].sort_values("origin").groupby("model"):
        hits = (g["y"] < g["lo"]).to_numpy()
        k, c = kupiec(hits, alpha / 2), christoffersen(hits)
        rows.append({"model": model, "n": k["n"], "hits": k["hits"], "hit_rate": k["rate"],
                     "expected": alpha / 2, "kupiec_p": k["p_value"], "christoffersen_p": c["p_value"]})
    return pd.DataFrame(rows)


def per_origin_loss(rec: pd.DataFrame, model: str, loss: str) -> pd.Series:
    rec = rec if loss in rec else add_losses(rec, 0.1)
    return rec[rec["model"] == model].groupby("origin")[loss].mean()


def compare(rec: pd.DataFrame, a: str, b: str, loss: str, h: int, step: int) -> dict:
    """DM sur la perte moyenne par origine (moyenne des horizons). Les prévisions à h pas
    se chevauchent : on corrige l'autocorrélation sur ceil(h/step) - 1 retards."""
    la, lb = per_origin_loss(rec, a, loss), per_origin_loss(rec, b, loss)
    idx = la.index.intersection(lb.index)
    res = dm_test(la.loc[idx].to_numpy(), lb.loc[idx].to_numpy(), lag=max(0, math.ceil(h / step) - 1))
    return {"a": a, "b": b, "loss": loss, **res}


# --------------------------------------------------------------------------- conformal adaptatif
def aci_log_scales(pos: np.ndarray, y: np.ndarray, mu: np.ndarray, sd: np.ndarray, h: int, alpha: float,
                   gamma: float, bound: float = 2.0) -> np.ndarray:
    """Inférence conforme adaptative (Gibbs & Candès, 2021), sous forme de suivi de quantile
    (Angelopoulos, Candès & Tibshirani, 2023) : la demi-largeur est multipliée par exp(s_t), avec
    s <- s + gamma * (erreur - alpha) à chaque échéance réalisée. Une prévision à h pas n'est
    connue que h séances plus tard : seules les origines j avec pos_j + h <= pos_t sont utilisées.
    Renvoie s_t pour chaque origine (lignes triées par position)."""
    z = stats.norm.ppf(1 - alpha / 2)
    out = np.zeros(len(pos))
    s, nxt = 0.0, 0
    for i in range(len(pos)):
        while nxt < i and pos[nxt] + h <= pos[i]:
            half = z * sd[nxt] * np.exp(out[nxt])
            miss = abs(y[nxt] - mu[nxt]) > half
            s = float(np.clip(s + gamma * (miss - alpha), -bound, bound))
            nxt += 1
        out[i] = s
    return out


def apply_aci(rec: pd.DataFrame, base_vol: str, alpha: float, gamma: float, name: str = "aci") -> pd.DataFrame:
    """Ajoute, pour chaque modèle « m+base_vol », la variante « m+aci » à intervalle adaptatif."""
    z = stats.norm.ppf(1 - alpha / 2)
    out = []
    for model, g in rec[rec["vol"] == base_vol].groupby("model"):
        for h, gh in g.groupby("h"):
            gh = gh.sort_values("pos").copy()
            s = aci_log_scales(gh["pos"].to_numpy(), gh["y"].to_numpy(), gh["mu"].to_numpy(),
                               gh["sd"].to_numpy(), int(h), alpha, gamma)
            gh["sd"] = gh["sd"] * np.exp(s)
            gh["lo"], gh["hi"] = gh["mu"] - z * gh["sd"], gh["mu"] + z * gh["sd"]
            gh["vol"] = name
            gh["model"] = model.split("+")[0] + "+" + name
            out.append(gh)
    return pd.concat([rec, *out], ignore_index=True) if out else rec


def aci_live_scale(ev: pd.DataFrame, spec: str, h: int, alpha: float, gamma: float, bound: float = 2.0) -> np.ndarray:
    """Facteur ACI courant pour chaque horizon, à partir des prévisions émises (intervalle tel
    qu'il a été publié) et arrivées à échéance dans le registre."""
    out = np.ones(h)
    if ev is None or ev.empty:
        return out
    g = ev[(ev["model"] == spec) & ev["y"].notna()].sort_values("origin")
    for k in range(1, h + 1):
        s = 0.0
        for _, r in g[g["h"] == k].iterrows():
            miss = (r["y"] < r["lo"]) or (r["y"] > r["hi"])
            s = float(np.clip(s + gamma * (miss - alpha), -bound, bound))
        out[k - 1] = np.exp(s)
    return out
