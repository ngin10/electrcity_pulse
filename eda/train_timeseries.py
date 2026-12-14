"""Classical time-series benchmarks against the champion, tracked in MLflow like every other family.

    python eda/train_timeseries.py

Models (ts_models.py): two naive forecasts, SARIMA on the share alone, and SARIMAX (regression on the day-ahead
wind+solar and demand forecasts with SARIMA errors). Each is walked forward monthly from January 2025 on the
same days as the machine-learning models, forecasting two days ahead (the share is known only through D-2 at the
cutoff), and logged with the same metrics: MAE with a block-bootstrap interval, Diebold-Mariano tests against the
baseline, the best linear and tree models and the champion, conformal and own-interval coverage, residual
diagnostics. The models are benchmarks, so none is registered.

Writes eda/out/timeseries.json (the leaderboard and the chosen order) for the validation report.
"""
import hashlib
import json
import time

import mlflow
import pandas as pd

import experiment as ex
import train_ensembles as te
import ts_models as ts
from train_linear import LINEAR
from train_trees import TREES

CHAMPION = 'blend_bayes_lgbm'
TARGET = ex.frame['target'].copy()
TARGET.index = pd.to_datetime(TARGET.index)
EXOG = ex.frame[ts.EXOG].copy()
EXOG.index = TARGET.index
SCORED = pd.DatetimeIndex(pd.to_datetime(ex.data.index))
SCORED = SCORED[SCORED >= ex.WALK_START]

MODELS = {
    'persistence_lag2': 'The share two days earlier, the latest complete day at the cutoff',
    'seasonal_naive_lag7': 'The share on the same weekday a week earlier',
    'sarima': 'SARIMA(p,0,q)(1,0,1)7 with a constant on the share alone; order by AIC before 2025',
    'sarimax_forecasts': 'Regression on the day-ahead wind+solar and demand forecasts with SARIMA(p,0,q)(1,0,1)7 errors',
}


def chosen_order(use_exog):
    """AIC on the days before the walk-forward only."""
    pre = ts.daily(TARGET)[lambda s: s.index < ex.WALK_START]
    x = ts.prepare_exog(ts.daily(EXOG).loc[pre.index], ex.WALK_START) if use_exog else None
    return ts.select_order(pre, x)


ORDERS = {name: chosen_order(name == 'sarimax_forecasts') for name in ('sarima', 'sarimax_forecasts')}


def cached(name, build):
    digest = pd.util.hash_pandas_object(pd.concat([TARGET, EXOG], axis=1), index=True).sum()
    order = ORDERS.get(name, (None,))[0]
    key = hashlib.sha256(f'{name}|{order}|{ts.SEASONAL}|{ts.EXOG}|{digest}|{ex.WALK_START}|v1'.encode()).hexdigest()[:16]
    wf_file, chosen_file = ex.CACHE / f'ts-{name}-{key}.parquet', ex.CACHE / f'ts-{name}-{key}-chosen.parquet'
    if wf_file.exists():
        chosen = pd.read_parquet(chosen_file) if chosen_file.exists() else pd.DataFrame()
        if len(chosen):
            chosen.index = pd.PeriodIndex(chosen.index, freq='M')
        return pd.read_parquet(wf_file), chosen
    wf, chosen = build()
    wf.to_parquet(wf_file)
    if not chosen.empty:
        chosen.set_axis(chosen.index.astype(str)).to_parquet(chosen_file)
    return wf, chosen


def timeseries_walk_forward(name):
    if name.startswith('persistence') or name.startswith('seasonal_naive'):
        lag = 2 if name == 'persistence_lag2' else 7
        build = lambda: (ts.naive(TARGET, SCORED, lag), pd.DataFrame())  # noqa: E731
    else:
        use_exog = name == 'sarimax_forecasts'
        build = lambda: ts.walk_forward(TARGET, EXOG, SCORED, ex.WALK_START, ORDERS[name][0], use_exog)  # noqa: E731
    wf, chosen = cached(name, build)
    wf = wf.copy()
    wf.index = pd.to_datetime(wf.index)
    wf.insert(0, 'actual', TARGET.reindex(wf.index))
    wf['pred'] = wf['pred'].clip(0, 100)
    ex.conformal(wf)
    return wf, chosen


def errors(wf):
    e = wf['actual'] - wf['pred']
    e.index = pd.to_datetime(e.index)
    return e


TIMESERIES = ex.Family(
    name='timeseries',
    catalog=lambda: {},
    explain=lambda est, X: None,
    explain_title='',
    explain_label='',
    trusted=[],
    code=ex.EDA / 'ts_models.py',
    walk_forward=timeseries_walk_forward,
    extra_params=lambda name: {
        'feature_set': 'forecasts2' if name == 'sarimax_forecasts' else 'target only',
        'target_transform': 'none', 'information': 'target through D-2; exogenous day-ahead forecasts for D-1 and D',
        'order': str(ORDERS[name][0]) if name in ORDERS else None,
        'seasonal_order': str(ts.SEASONAL) if name in ORDERS else None,
        'order_selection': 'AIC over p,q in 0..2 on 2023-11..2024-12' if name in ORDERS else None,
        'exogenous': ', '.join(ts.EXOG) if name == 'sarimax_forecasts' else None,
        'own_interval': '80% from the state-space forecast variance' if name in ORDERS else None},
)


if __name__ == '__main__':
    refs = {'baseline': errors(ex.walk_forward(LINEAR, 'ols_gold8')[0]),
            'best_linear': errors(ex.walk_forward(LINEAR, 'bayesian_ridge')[0]),
            'best_tree': errors(ex.walk_forward(TREES, 'lightgbm')[0]),
            'champion': errors(te.ensemble_walk_forward(CHAMPION)[0])}
    for label in refs:
        refs[label].index = pd.to_datetime(refs[label].index)
    for name, (order, aics) in ORDERS.items():
        print(f'{name}: order {order} by AIC; candidates\n{aics.round(1).to_string()}')

    results = []
    with mlflow.start_run(run_name=f'timeseries-suite-{pd.Timestamp.now():%Y%m%d-%H%M}',
                          description='Classical time-series benchmarks (naive, SARIMA, SARIMAX) against the champion') as parent:
        mlflow.set_tags({'model_family': 'timeseries', 'stage': 'experiment', 'git_commit': ex.COMMIT, 'git_dirty': str(ex.DIRTY).lower()})
        mlflow.log_params({'models': ', '.join(MODELS), 'walk_forward_start': ex.WALK_START.date().isoformat(), 'champion': CHAMPION,
                           'references': 'baseline=ols_gold8, best_linear=bayesian_ridge, best_tree=lightgbm, champion=' + CHAMPION})
        for name, description in MODELS.items():
            t0 = time.time()
            wf, chosen = timeseries_walk_forward(name)
            print(f'{name:22s} walk-forward MAE {(wf.actual - wf.pred).abs().mean():.3f}  ({time.time() - t0:.0f}s)', flush=True)
            results.append(ex.run_model(TIMESERIES, name, wf, chosen, refs, description, None, ts.EXOG if name == 'sarimax_forecasts' else []))
        board = pd.DataFrame(results).set_index('model').sort_values('wf_mae')
        keep = ['wf_mae', 'wf_mae_ci_low', 'wf_mae_ci_high', 'wf_r2', 'wf_bias', 'mae_gain_vs_champion', 'dm_pvalue_vs_champion',
                'mae_gain_vs_baseline', 'dm_pvalue_vs_baseline', 'interval80_coverage_pct', 'own_interval80_coverage_pct',
                'own_interval80_width', 'error_acf_lag1']
        board = board[[c for c in keep if c in board.columns]]
        champion_mae = float(refs['champion'].abs().mean())
        mlflow.log_metric('champion_wf_mae', champion_mae)
        mlflow.log_text(board.round(4).to_csv(), 'suite/leaderboard.csv')
        print('\n' + board.round(3).to_string())
        print(f'\nchampion ({CHAMPION}) walk-forward MAE {champion_mae:.3f}; parent run {parent.info.run_id}')

    (ex.OUT / 'timeseries.json').write_text(json.dumps({
        'champion': CHAMPION, 'champion_wf_mae': champion_mae, 'walk_forward_days': int(len(SCORED)),
        'orders': {n: {'order': list(o), 'seasonal_order': list(ts.SEASONAL), 'aic': a.round(2).to_dict()} for n, (o, a) in ORDERS.items()},
        'leaderboard': board.reset_index().round(4).to_dict(orient='records')}, indent=2), encoding='utf-8')
