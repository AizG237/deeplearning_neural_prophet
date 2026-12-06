"""Tests de NeuralProphet (petite configuration pour rester rapide)."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("neuralprophet")

from ko_forecast.config import load_config  # noqa: E402
from ko_forecast.evaluation import run_backtest  # noqa: E402
from ko_forecast.models import build, build_mean, valid_spec  # noqa: E402

CFG = copy.deepcopy(load_config())
CFG["neuralprophet"].update(n_lags=5, ar_layers=[8], epochs=3, learning_rate=0.01)
CFG["models"]["ensemble_seeds"] = 2


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 500
    r = np.empty(n)
    r[0] = 0.0
    for t in range(1, n):  # AR(1) faible : un signal que le réseau peut apprendre
        r[t] = 0.3 * r[t - 1] + 0.01 * rng.standard_normal()
    adj = 50 * np.exp(np.cumsum(r))
    df = pd.DataFrame({"close": adj, "adj": adj, "r": r, "gk": 1e-4, "volume": 1e6},
                      index=pd.bdate_range("2021-01-01", periods=n))
    for c in ["r_PEP", "r_XLP", "r_GSPC", "r_VIX"]:
        df[c] = rng.normal(0, 0.01, n)
    return df


def test_np_forecast_shape_and_conformal(data):
    comp = build_mean("np", CFG).fit(data)
    mu = comp.predict(data, 5)
    assert mu.shape == (5,) and np.all(np.isfinite(mu))
    assert comp.conf_q is not None and np.all(np.diff(comp.conf_q) >= 0)  # demi-largeur croissante
    var = comp.conformal_var(5)
    assert np.all(var > 0)
    f = build("np+conformal", CFG)
    f.mean = comp
    f.vol.mean = comp
    lo, hi = f.forecast(data, 5).interval(CFG["forecast"]["alpha"])
    assert np.allclose((hi - lo) / 2, comp.conf_q, rtol=1e-6)


def test_np_is_reproducible(data):
    a = build_mean("np", CFG).fit(data).predict(data, 5)
    b = build_mean("np", CFG).fit(data).predict(data, 5)
    assert np.allclose(a, b)


def test_ensemble_averages_seeds(data):
    ens = build_mean("np_ens", CFG).fit(data)
    assert len(ens.models) == 2


def test_conformal_only_for_neural():
    assert valid_spec("np+conformal") and not valid_spec("naive+conformal") and not valid_spec("np_level+conformal")


def test_backtest_with_conformal(data):
    pos = np.arange(440, 460)
    rec = run_backtest(data, ["np+conformal", "np+ewma", "naive+conformal"], pos, 5, 0.1, CFG)
    assert set(rec["model"]) == {"np+conformal", "np+ewma"}  # naive+conformal écarté
    a = rec[rec["model"] == "np+conformal"]["mu"].to_numpy()
    b = rec[rec["model"] == "np+ewma"]["mu"].to_numpy()
    assert np.allclose(a, b)  # même moyenne, seul l'intervalle diffère
