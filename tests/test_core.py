"""Tests du banc d'évaluation, des modèles rapides, du contrôle de promotion et du registre."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ko_forecast.config import load_config
from ko_forecast.evaluation import (add_losses, christoffersen, component_paths, dm_test, kupiec,
                                    run_backtest, summarize, holdout_origins)
from ko_forecast.gate import decide
from ko_forecast.models import build, build_vol
from ko_forecast.models.base import Component, Forecast

CFG = load_config()


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    """Série synthétique avec volatilité en grappes (GARCH) : pas de réseau requis."""
    rng = np.random.default_rng(0)
    n = 900
    var, r = np.empty(n), np.empty(n)
    var[0] = 1e-4
    for t in range(n):
        if t:
            var[t] = 2e-6 + 0.08 * r[t - 1] ** 2 + 0.9 * var[t - 1]
        r[t] = np.sqrt(var[t]) * rng.standard_normal()
    idx = pd.bdate_range("2020-01-01", periods=n)
    adj = 50 * np.exp(np.cumsum(r))
    df = pd.DataFrame({"close": adj, "adj": adj, "r": r, "gk": var * rng.uniform(0.5, 1.5, n), "volume": 1e6},
                      index=idx)
    for c in ["r_PEP", "r_XLP", "r_GSPC", "r_VIX"]:
        df[c] = rng.normal(0, 0.01, n)
    return df


class Spy(Component):
    """Composant espion : vérifie qu'aucune donnée postérieure à l'origine n'est vue."""

    name = "spy"

    def __init__(self):
        self.max_seen: list[int] = []

    def fit(self, data):
        self.max_seen.append(len(data))
        return self

    def predict(self, data, h):
        self.max_seen.append(len(data))
        return np.zeros(h)


def test_no_lookahead(data):
    spy = Spy()
    positions = range(300, 320)
    component_paths(data, spy, positions, 5, refit_every=3)
    # à l'origine pos, l'historique contient pos + 1 lignes, jamais plus
    assert max(spy.max_seen) == 320


def test_forecast_interval_and_cumulation():
    f = Forecast(mu=np.array([0.01, 0.0]), var=np.array([1e-4, 1e-4]))
    assert np.allclose(f.cum_mu, [0.01, 0.01])
    assert np.allclose(f.cum_sd, [0.01, np.sqrt(2e-4)])
    lo, hi = f.interval(0.10)
    assert np.allclose((hi - lo) / 2, 1.6448536 * f.cum_sd)


def test_naive_mase_is_one_and_realized_alignment(data):
    pos = holdout_origins(len(data), 2, 100, 5)
    rec = run_backtest(data, ["naive+ewma"], pos, 5, 0.1, CFG)
    p0 = rec[(rec["pos"] == pos[0]) & (rec["h"] == 3)]["y"].iloc[0]
    assert p0 == pytest.approx(data["r"].iloc[pos[0] + 1: pos[0] + 4].sum())
    s = summarize(rec, 0.1)
    assert s.loc[s["h"] == "all", "MASE"].iloc[0] == pytest.approx(1.0)


@pytest.mark.parametrize("spec", ["naive+ewma", "drift+garch", "ma20+gjr_t", "naive+har"])
def test_fast_models_produce_positive_variance(data, spec):
    f = build(spec, CFG).fit(data).forecast(data, 5)
    assert f.mu.shape == (5,) and np.all(f.var > 0) and np.all(np.isfinite(f.var))


def test_garch_beats_constant_variance_on_garch_data(data):
    pos = holdout_origins(len(data), 2, 150, 5)
    rec = add_losses(run_backtest(data, ["naive+garch", "naive+ewma"], pos, 5, 0.1, CFG), 0.1)
    g = rec.groupby("model")["qlike"].mean()
    assert g["naive+garch"] < g["naive+ewma"] + 0.05


def test_dm_detects_clear_difference():
    rng = np.random.default_rng(1)
    a, b = np.abs(rng.normal(0, 1, 300)), np.abs(rng.normal(0, 1, 300)) + 0.5
    res = dm_test(a, b)
    assert res["p_a_better"] < 0.01 and res["mean_diff"] < 0
    assert np.isnan(dm_test(a, a)["stat"])


def test_kupiec_and_christoffersen():
    hits = np.zeros(1000, bool)
    hits[::20] = True  # exactement 5 %
    assert kupiec(hits, 0.05)["p_value"] > 0.9
    assert kupiec(np.r_[np.ones(150, bool), np.zeros(850, bool)], 0.05)["p_value"] < 1e-6
    clustered = np.zeros(1000, bool)
    clustered[100:150] = True
    assert christoffersen(clustered)["p_value"] < 1e-6


def test_gate_keeps_champion_without_significant_gain(data):
    pos = holdout_origins(len(data), 2, 100, 5)
    rec = run_backtest(data, ["naive+ewma", "drift+ewma"], pos, 5, 0.1, CFG)
    d = decide(rec, "mean", "naive", ["naive", "drift"], CFG)
    assert d["new"] == "naive" and not d["changed"]


def test_ledger_is_append_only(tmp_path, monkeypatch, data):
    from ko_forecast import ledger

    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setattr(ledger, "LEDGER_EVAL", tmp_path / "ledger_eval.csv")
    origin = data.index[-10]
    rows = pd.DataFrame([{c: 0.0 for c in ledger.COLUMNS} | {"origin": origin, "model": "naive+ewma", "h": k,
                                                             "role": "champion", "last_close": 50.0}
                         for k in range(1, 6)])
    assert ledger.append(rows) == 5
    assert ledger.append(rows) == 0  # même origine, même modèle : ignoré
    ev = ledger.evaluate(data)
    pos = data.index.get_loc(origin)
    assert ev.loc[ev["h"] == 2, "y"].iloc[0] == pytest.approx(data["r"].iloc[pos + 1: pos + 3].sum())


def test_ewma_matches_recursion(data):
    v = build_vol("ewma", CFG)
    lam = CFG["models"]["ewma_lambda"]
    r = data["r"].iloc[-500:].to_numpy()
    s = r[0] ** 2
    for x in r[1:]:
        s = lam * s + (1 - lam) * x ** 2
    assert v.predict(data, 1)[0] == pytest.approx(s)


def test_aci_restores_coverage_when_intervals_too_narrow():
    """Intervalles deux fois trop étroits : ACI doit les élargir jusqu'à la couverture visée."""
    from ko_forecast.evaluation import apply_aci

    rng = np.random.default_rng(5)
    n, alpha = 3000, 0.10
    y = rng.normal(0, 1, n)
    rec = pd.DataFrame({"origin": pd.bdate_range("2015-01-01", periods=n), "pos": np.arange(n), "model": "np+conformal",
                        "mean": "np", "vol": "conformal", "h": 1, "mu": 0.0, "sd": 0.5, "y": y})
    z = 1.6448536
    rec["lo"], rec["hi"] = -z * rec["sd"], z * rec["sd"]
    out = apply_aci(rec, "conformal", alpha, gamma=0.05)
    aci = out[out["vol"] == "aci"].iloc[500:]  # après la phase d'adaptation
    cov_static = ((rec["y"] >= rec["lo"]) & (rec["y"] <= rec["hi"])).mean()
    cov_aci = ((aci["y"] >= aci["lo"]) & (aci["y"] <= aci["hi"])).mean()
    assert cov_static < 0.6 and abs(cov_aci - 0.9) < 0.03


def test_aci_live_scale_widens_after_misses():
    from ko_forecast.evaluation import aci_live_scale

    ev = pd.DataFrame({"model": "np+aci", "h": 1, "origin": pd.bdate_range("2026-01-01", periods=10),
                       "y": 1.0, "lo": -0.1, "hi": 0.1})
    assert aci_live_scale(ev, "np+aci", 2, 0.1, 0.05)[0] > 1.0
    assert aci_live_scale(ev, "np+aci", 2, 0.1, 0.05)[1] == 1.0  # aucune échéance à h=2
