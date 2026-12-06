"""Tests des réseaux neuralforecast et du cache de backtest (petites configurations)."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("neuralforecast")

from ko_forecast.config import load_config  # noqa: E402
from ko_forecast.evaluation import cached_paths, component_paths, run_backtest  # noqa: E402
from ko_forecast.models import build_mean, build_vol  # noqa: E402

CFG = copy.deepcopy(load_config())
CFG["nixtla"]["use_tuned"] = False
CFG["nixtla"]["common"].update(input_size=10, max_steps=20, val_check_steps=10, hidden_size=8)
for k in ("patchtst", "vol_lstm"):
    CFG["nixtla"][k].update(input_size=16, hidden_size=8)


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 400
    r = np.empty(n)
    r[0] = 0.0
    for t in range(1, n):
        r[t] = 0.3 * r[t - 1] + 0.01 * rng.standard_normal()
    adj = 50 * np.exp(np.cumsum(r))
    df = pd.DataFrame({"close": adj, "adj": adj, "r": r, "gk": rng.uniform(5e-5, 2e-4, n), "volume": 1e6},
                      index=pd.bdate_range("2021-01-01", periods=n))
    for c in ["r_PEP", "r_XLP", "r_GSPC", "r_VIX"]:
        df[c] = rng.normal(0, 0.01, n)
    return df


@pytest.mark.parametrize("name", ["lstm", "nhits", "dlinear", "patchtst", "tft_exog"])
def test_nixtla_forecast(data, name):
    comp = build_mean(name, CFG).fit(data.iloc[:350])
    out = comp.predict_many(data, [350, 360], 5)
    assert all(v.shape == (5,) and np.all(np.isfinite(v)) for v in out.values())
    # prévision groupée = prévision origine par origine (aucune donnée postérieure utilisée)
    assert np.allclose(out[360], comp.predict(data.iloc[:361], 5), atol=1e-6)


def test_nixtla_no_lookahead(data):
    comp = build_mean("dlinear", CFG).fit(data.iloc[:350])
    a = comp.predict_many(data, [350], 5)[350]
    future = data.copy()
    future.iloc[351:, future.columns.get_loc("r")] = 1.0  # futur altéré
    b = comp.predict_many(future, [350], 5)[350]
    assert np.allclose(a, b)


def test_vol_lstm_positive(data):
    comp = build_vol("vol_lstm", CFG).fit(data.iloc[:350])
    var = comp.predict(data.iloc[:351], 5)
    assert var.shape == (5,) and np.all(var > 0) and comp.s2.shape == (5,)


def test_batched_paths_match_refit_schedule(data, tmp_path):
    pos = list(range(340, 352))
    comp = build_mean("dlinear", CFG)
    paths = component_paths(data, comp, pos, 5, refit_every=6)
    assert sorted(paths) == pos
    first = cached_paths(data, build_mean("dlinear", CFG), pos, 5, tmp_path, refit_every=6)
    assert len(list(tmp_path.glob("dlinear-*.pkl"))) == 1
    again = cached_paths(data, build_mean("dlinear", CFG), pos, 5, tmp_path, refit_every=6)  # lu en cache
    assert all(np.allclose(first[p], again[p]) for p in pos)


def test_backtest_with_vol_lstm(data):
    rec = run_backtest(data, ["naive+vol_lstm", "naive+ewma"], np.arange(340, 350), 5, 0.1, CFG)
    assert set(rec["model"]) == {"naive+vol_lstm", "naive+ewma"}
    assert (rec["sd"] > 0).all()
