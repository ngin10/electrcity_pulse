"""Classical time-series models for the day-ahead renewable share: naive benchmarks, SARIMA and SARIMAX.

The question they answer: does the machine-learning champion beat what a classical forecaster would build?

Fairness rules, the same as every other model here:
- Information: at the 18:00 UTC cutoff on day D-1, the share is known only up to D-2 (D-1 is incomplete), while
  day-ahead forecasts for D-1 and D are published. So every forecast is two steps ahead: filtered on the target
  through D-2, then predicted dynamically through D-1 to D, with the exogenous forecasts for D-1 and D.
- Refits: parameters re-estimated monthly on earlier days only; the order is chosen once, by AIC, on the days
  before the walk-forward starts (2023-11 to 2024-12), so the choice never sees a scored day.
- d = 0: the share is stationary (ADF p < 0.001; KPSS does not reject, p > 0.1, before 2025).
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.simplefilter('ignore', ConvergenceWarning)
warnings.filterwarnings('ignore', message='.*(Non-stationary|Non-invertible|Maximum Likelihood).*')

EXOG = ['fc_wind_solar_mean_mw', 'ndf_mean_mw']      # the day-ahead wind+solar and demand forecasts
SEASONAL = (1, 0, 1, 7)                              # weekly: weak but present (ACF/PACF before 2025)
ORDER_GRID = [(p, 0, q) for p, q in itertools.product(range(3), range(3))]
LEVEL = 0.8                                          # the model's own interval, comparable with the conformal one


def daily(series):
    """The same series on every calendar day of its range (missing days NaN: the Kalman filter skips them)."""
    return series.reindex(pd.date_range(series.index.min(), series.index.max(), freq='D'))


def prepare_exog(exog, train_end):
    """Fill gaps (carry forward, then the training median) and standardise with training-period statistics only."""
    train = exog[exog.index < train_end]
    filled = exog.ffill().fillna(train.median())
    return (filled - train.mean()) / train.std().replace(0, 1)


def fit(y, exog, order, seasonal=SEASONAL):
    """Maximum likelihood with a constant; the state space handles missing target days."""
    model = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal, trend='c',
                    enforce_stationarity=False, enforce_invertibility=False)
    return model.fit(disp=False, maxiter=300)


def select_order(y, exog, grid=ORDER_GRID, seasonal=SEASONAL):
    """The (p, 0, q) with the lowest AIC on the given (pre-walk-forward) days, and every candidate's AIC."""
    aics = {}
    for order in grid:
        try:
            aics[order] = fit(y, exog, order, seasonal).aic
        except (np.linalg.LinAlgError, ValueError):
            aics[order] = np.inf
    best = min(aics, key=aics.get)
    return best, pd.Series({f'{o[0]},{o[1]},{o[2]}': a for o, a in aics.items()}, name='aic')


def two_step_forecasts(result, y_full, exog_full, days, level=LEVEL):
    """For each day D: mean and `level` interval of the forecast made with the target known through D-2 only.

    The fitted parameters are kept (no refit); the series is re-filtered over all days, and each prediction is
    dynamic from D-1, so it uses the filtered state at D-2 and nothing after it. Filtering (unlike smoothing) at
    D-2 depends only on observations up to D-2.
    """
    extended = result.apply(y_full, exog=exog_full, refit=False)
    rows = []
    for day in days:
        i = y_full.index.get_loc(day)
        # Predict D-1 and D, dynamic from the first of them (statsmodels counts an integer `dynamic` from `start`),
        # so D-1's prediction uses the state filtered through D-2 and D builds on that prediction, not on D-1's value
        pred = extended.get_prediction(start=i - 1, end=i, dynamic=0)
        low, high = pred.conf_int(alpha=1 - level).iloc[-1]
        rows.append((day, float(pred.predicted_mean.iloc[-1]), float(low), float(high)))
    return pd.DataFrame(rows, columns=['day', 'pred', 'own_low', 'own_high']).set_index('day')


def walk_forward(target, exog_frame, scored_days, walk_start, order, use_exog):
    """Monthly refits from walk_start; returns predictions with own intervals, and per-refit diagnostics."""
    y_all = daily(target)
    x_all = daily(exog_frame) if use_exog else None
    months = pd.period_range(walk_start, scored_days.max(), freq='M')
    parts, chosen = [], {}
    for month in months:
        days = scored_days[(scored_days >= month.start_time) & (scored_days <= month.end_time)]
        if days.empty:
            continue
        end = month.end_time.normalize()
        y_full = y_all[y_all.index <= end]
        x_full = prepare_exog(x_all[x_all.index <= end], month.start_time) if use_exog else None
        train = y_full.index < month.start_time
        result = fit(y_full[train], x_full[train] if use_exog else None, order)
        parts.append(two_step_forecasts(result, y_full, x_full, days))
        chosen[month] = {'chosen_aic': float(result.aic), 'chosen_ar1': float(result.params.get('ar.L1', np.nan)),
                         **({f'chosen_beta_{c}': float(result.params.get(c, np.nan)) for c in EXOG} if use_exog else {})}
    return pd.concat(parts), pd.DataFrame.from_dict(chosen, orient='index')


def naive(target, scored_days, lag):
    """The share `lag` days earlier: lag 2 is the latest complete day at the cutoff; lag 7 is the same weekday."""
    y = daily(target)
    return pd.DataFrame({'pred': y.shift(lag).reindex(scored_days).to_numpy(), 'own_low': np.nan, 'own_high': np.nan},
                        index=scored_days)
