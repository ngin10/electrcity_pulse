"""VaR, ES and backtests: hand-checkable values, no look-ahead, and known statistical behaviour. Synthetic data."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import market_risk as mr  # noqa: E402


def test_ewma_recursion_by_hand():
    r = pd.Series([0.0, 0.1, -0.2])
    out = mr.ewma_vol(r, lam=0.9, warmup=1)            # seed variance = var of [0.0] = 0
    v1 = 0.9 * 0 + 0.1 * 0.0 ** 2
    v2 = 0.9 * v1 + 0.1 * 0.1 ** 2
    v3 = 0.9 * v2 + 0.1 * 0.2 ** 2
    assert out.tolist() == pytest.approx([math.sqrt(v1), math.sqrt(v2), math.sqrt(v3)])


def test_normal_var_and_es_match_formulae():
    var, es = mr.normal_var_es(0.02, 0.99, 0.975)
    assert var == pytest.approx(0.02 * 2.3263, rel=1e-4)
    assert es == pytest.approx(0.02 * stats.norm.pdf(1.95996) / 0.025, rel=1e-4)   # about 2.338 sigma
    # Basel's rationale for 97.5% ES: close to 99% VaR under normality
    assert es / var == pytest.approx(1.005, abs=0.01)


def test_empirical_var_es():
    sample = np.arange(1, 101, dtype=float)             # 1..100
    var, es = mr.empirical_var_es(sample, 0.99, 0.975)
    assert var == pytest.approx(np.quantile(sample, 0.99))
    assert es == pytest.approx(np.mean(sample[sample >= np.quantile(sample, 0.975)]))


def test_forecasts_never_use_the_day_being_forecast():
    rng = np.random.default_rng(0)
    losses = pd.Series(rng.normal(0, 0.02, 400), index=pd.date_range('2022-01-01', periods=400))
    base = mr.forecasts(losses, window=250, n_sims=2000)
    shocked = losses.copy()
    shocked.iloc[300] = 5.0                              # a huge loss on day 300
    again = mr.forecasts(shocked, window=250, n_sims=2000)
    cols = ['historical_var', 'normal_rolling_var', 'normal_ewma_var', 'fhs_var']
    day = losses.index[300]
    pd.testing.assert_series_equal(base.loc[day, cols], again.loc[day, cols])   # the forecast FOR day 300 is unchanged
    assert (again.loc[losses.index[301], cols] > base.loc[losses.index[301], cols]).all()   # and every method reacts after


def test_kupiec_values():
    e = np.zeros(1000, dtype=bool)
    e[:10] = True                                         # exactly 1%
    assert mr.kupiec(e, 0.99)[1] == pytest.approx(1.0)
    e[:30] = True                                         # 3%: rejected
    assert mr.kupiec(e, 0.99)[1] < 0.001
    lr, p = mr.kupiec(np.zeros(1000, dtype=bool), 0.99)   # zero exceptions is valid, and suspicious over 1000 days
    assert lr == pytest.approx(-2 * 1000 * math.log(0.99)) and p < 0.001


def test_christoffersen_detects_clustering():
    spread = np.zeros(1000, dtype=int)
    spread[::100] = 1                                     # 10 exceptions, far apart
    clustered = np.zeros(1000, dtype=int)
    clustered[500:510] = 1                                # 10 exceptions in a row
    assert mr.christoffersen(spread)['p_ind'] > 0.5
    assert mr.christoffersen(clustered)['p_ind'] < 1e-6
    assert mr.christoffersen(clustered)['p_exception_after_exception'] == pytest.approx(0.9)


@pytest.mark.parametrize('n, zone', [(0, 'green'), (4, 'green'), (5, 'yellow'), (9, 'yellow'), (10, 'red')])
def test_traffic_light(n, zone):
    assert mr.traffic_light(n) == zone


def test_fhs_is_calibrated_on_garch_like_data_where_normal_is_not():
    """Student-t shocks with volatility clustering: FHS should break about 1% of the time, the EWMA normal more."""
    rng = np.random.default_rng(5)
    n = 3000
    shocks = rng.standard_t(4, n) / np.sqrt(2)            # unit variance, fat tails
    r, v = np.zeros(n), 0.0004
    for t in range(n):
        r[t] = math.sqrt(v) * shocks[t]
        v = 0.000005 + 0.08 * r[t] ** 2 + 0.9 * v
    fc = mr.forecasts(pd.Series(r), window=500, n_sims=4000)
    rate = {m: float((fc['loss'] > fc[f'{m}_var']).mean()) for m in ('fhs', 'normal_ewma')}
    assert 0.005 < rate['fhs'] < 0.02
    assert rate['normal_ewma'] > rate['fhs']


def test_mc_horizon_matches_sqrt_time_without_volatility_feedback():
    shocks = np.random.default_rng(6).normal(0, 1, 50000)
    mc, sqrt_rule, total = mr.mc_horizon(0.02, shocks, horizon=10, lam=1.0, n_paths=40000, level=0.99)
    # lam = 1: constant variance, independent normal days -> the square-root rule is exact
    assert mc == pytest.approx(sqrt_rule, rel=0.05)
    assert total.std() == pytest.approx(0.02 * math.sqrt(10), rel=0.03)


def test_es_check_flags_es_that_is_too_small():
    rng = np.random.default_rng(8)
    losses = rng.standard_t(3, 5000) * 0.01
    sigma = np.full(5000, 0.01)
    var = np.full(5000, np.quantile(losses, 0.99))
    honest_es = np.full(5000, losses[losses > var[0]].mean())
    assert mr.es_check(losses, var, honest_es, sigma)['loss_to_es_ratio'] == pytest.approx(1.0, abs=0.01)
    assert mr.es_check(losses, var, honest_es * 0.7, sigma)['mcneil_frey_p'] < 0.01
