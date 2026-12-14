"""The time-series benchmarks: no look-ahead, honest naive forecasts, sensible SARIMA behaviour. Synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ts_models as ts  # noqa: E402


@pytest.fixture(scope='module')
def series():
    """An AR(1) share around 40 driven partly by a known 'forecast', 300 days."""
    rng = np.random.default_rng(3)
    idx = pd.date_range('2024-01-01', periods=300, freq='D')
    x = rng.normal(0, 1, 300)
    e = np.zeros(300)
    for t in range(1, 300):
        e[t] = 0.6 * e[t - 1] + rng.normal(0, 3)
    y = pd.Series(40 + 8 * x + e, index=idx)
    exog = pd.DataFrame({'fc_wind_solar_mean_mw': x * 1000 + 5000, 'ndf_mean_mw': rng.normal(30000, 500, 300)}, index=idx)
    return y, exog


def test_two_step_forecast_never_sees_d_minus_1_or_d(series):
    y, exog = series
    x = ts.prepare_exog(exog, idx_end := y.index[200])
    result = ts.fit(y[:200], x[:200], (1, 0, 0), seasonal=(0, 0, 0, 0))
    days = y.index[[220, 250]]
    base = ts.two_step_forecasts(result, y, x, days)
    for i, day in zip((220, 250), days):
        tampered = y.copy()
        tampered.iloc[i - 1] += 500      # yesterday: incomplete at the cutoff, must not be used
        tampered.iloc[i] += 500          # the day itself
        tampered.iloc[i + 1:] += 500     # anything later
        again = ts.two_step_forecasts(result, tampered, x, [day])
        assert again.loc[day, 'pred'] == pytest.approx(base.loc[day, 'pred'])
    # ...but the day before yesterday does matter
    tampered = y.copy()
    tampered.iloc[218] += 50
    assert ts.two_step_forecasts(result, tampered, x, [days[0]]).loc[days[0], 'pred'] != pytest.approx(base.loc[days[0], 'pred'])
    assert idx_end == y.index[200]


def test_exogenous_forecast_for_the_day_is_used(series):
    y, exog = series
    x = ts.prepare_exog(exog, y.index[200])
    result = ts.fit(y[:200], x[:200], (1, 0, 0), seasonal=(0, 0, 0, 0))
    day = y.index[230]
    shifted = x.copy()
    shifted.loc[day, 'fc_wind_solar_mean_mw'] += 2      # two training standard deviations more wind forecast
    up = ts.two_step_forecasts(result, y, shifted, [day]).loc[day, 'pred']
    assert up > ts.two_step_forecasts(result, y, x, [day]).loc[day, 'pred'] + 5   # true effect: +8 per sd


def test_interval_contains_the_mean(series):
    y, exog = series
    x = ts.prepare_exog(exog, y.index[200])
    result = ts.fit(y[:200], x[:200], (1, 0, 0), seasonal=(0, 0, 0, 0))
    out = ts.two_step_forecasts(result, y, x, y.index[201:230])
    assert ((out['own_low'] < out['pred']) & (out['pred'] < out['own_high'])).all()


def test_exog_preparation_uses_training_statistics_only(series):
    _, exog = series
    late = exog.copy()
    late.iloc[250:] += 1e6                  # a level shift after the training end
    a = ts.prepare_exog(exog, exog.index[200]).iloc[:200]
    b = ts.prepare_exog(late, exog.index[200]).iloc[:200]
    pd.testing.assert_frame_equal(a, b)


def test_exog_gaps_are_carried_forward():
    idx = pd.date_range('2024-01-01', periods=6)
    exog = pd.DataFrame({'a': [1.0, np.nan, 3.0, np.nan, np.nan, 6.0]}, index=idx)
    out = ts.prepare_exog(exog, idx[-1] + pd.Timedelta(days=1))
    assert out['a'].notna().all()
    assert out['a'].iloc[1] == out['a'].iloc[0]


def test_naive_uses_the_right_lag():
    idx = pd.date_range('2024-01-01', periods=20)
    y = pd.Series(np.arange(20, dtype=float), index=idx)
    out = ts.naive(y, idx[10:], 2)
    assert (out['pred'].to_numpy() == np.arange(8, 18)).all()
    assert ts.naive(y, idx[10:12], 7)['pred'].tolist() == [3.0, 4.0]


def test_order_selection_prefers_the_true_structure(series):
    y, exog = series
    x = ts.prepare_exog(exog, y.index[-1])
    best, aics = ts.select_order(y, x, grid=[(0, 0, 0), (1, 0, 0)], seasonal=(0, 0, 0, 0))
    assert best == (1, 0, 0)      # the errors really are AR(1)
    assert set(aics.index) == {'0,0,0', '1,0,0'}
