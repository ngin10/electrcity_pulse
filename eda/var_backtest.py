"""VaR and Expected Shortfall for a GB gas buyer, by four methods, backtested over 2022-2026.

    python eda/var_backtest.py

Data: National Gas's daily System Average Price (SAP, p/kWh) from the landing zone, November 2021 onward, so the
backtest includes the 2022 crisis. The position is a BUYER of gas at the day's price: a price rise is a loss, so
the risk is in the upper tail of returns.

For each day from the first with 250 days of history: 1-day 99% VaR and 97.5% ES by historical simulation, a
rolling normal, an EWMA normal (RiskMetrics) and filtered historical simulation (market_risk.py). Then:
- backtests per method: exceptions against the 1% expected, Kupiec, Christoffersen independence and conditional
  coverage, the Basel traffic light on the latest 250 days and on the worst 250-day stretch, and an ES check;
- 10-day VaR on non-overlapping 10-day blocks: Monte Carlo paths with updating volatility against the
  square-root-of-time rule, each backtested;
- the worst days and 10-day stretches, and what each method had predicted for them.
Logged to the MLflow experiment "gas-market-risk"; figures for the report go to eda/out/market_risk.json.
"""
import glob
import io
import json
import os

import matplotlib
import mlflow
import numpy as np
import pandas as pd

import market_risk as mr
from lib import OUT, ROOT

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')
LEVEL, ES_LEVEL, WINDOW, HORIZON = 0.99, 0.975, 250, 10
METHODS = {'historical': 'Historical simulation, 250 days', 'normal_rolling': 'Normal, 250-day standard deviation',
           'normal_ewma': 'Normal, EWMA volatility (lambda 0.94)', 'fhs': 'Filtered historical simulation (EWMA)'}
FOLDER = OUT / 'market_risk'
BLUE, ORANGE, AQUA, GREY, INK, RED = '#2a78d6', '#eb6834', '#1baf7a', '#898781', '#0b0b0b', '#d03b3b'


def load_sap():
    """Daily SAP: the latest published value of each gas day."""
    files = glob.glob(str(ROOT / 'data' / 'landing' / 'national_gas_prices' / '**' / '*.parquet'), recursive=True)
    raw = pd.concat(pd.read_parquet(f, columns=['raw_value']) for f in files)['raw_value']
    rows = pd.concat(pd.read_csv(io.StringIO(v)) for v in raw if isinstance(v, str) and v.strip())
    sap = rows[rows['Data Item'] == 'SAP, Actual Day'].copy()
    sap['day'] = pd.to_datetime(sap['Applicable For'], format='%d/%m/%Y')
    sap['generated'] = pd.to_datetime(sap['Generated Time'], format='%d/%m/%Y %H:%M:%S')
    sap = sap.sort_values(['day', 'generated']).groupby('day').last()
    return sap['Value'].astype(float).asfreq('D')


def backtest(fc, method):
    hit = (fc['loss'] > fc[f'{method}_var']).to_numpy()
    lr, p = mr.kupiec(hit, LEVEL)
    ch = mr.christoffersen(hit, LEVEL)
    rolling = pd.Series(hit.astype(int), index=fc.index).rolling(250).sum().dropna()
    es = mr.es_check(fc['loss'], fc[f'{method}_var'], fc[f'{method}_es'], fc['sigma_ewma'])
    return {'method': method, 'days': len(hit), 'exceptions': int(hit.sum()), 'expected': round(len(hit) * (1 - LEVEL), 1),
            'exception_rate_pct': 100 * hit.mean(), 'kupiec_p': p, 'christoffersen_ind_p': ch['p_ind'],
            'christoffersen_cc_p': ch['p_cc'], 'p_exception_after_exception': ch['p_exception_after_exception'],
            'latest_250_exceptions': int(hit[-250:].sum()), 'latest_250_zone': mr.traffic_light(int(hit[-250:].sum())),
            'worst_250_exceptions': int(rolling.max()), 'worst_250_zone': mr.traffic_light(int(rolling.max())),
            'worst_250_ending': f'{rolling.idxmax():%Y-%m-%d}', 'mean_var_pct': 100 * fc[f'{method}_var'].mean(),
            'loss_to_es_ratio': es['loss_to_es_ratio'], 'es_mcneil_frey_p': es['mcneil_frey_p']}


def ten_day(losses, fc):
    """Non-overlapping 10-day blocks: Monte Carlo VaR (updating volatility) against sqrt(10) x the 1-day FHS VaR."""
    sigma_next = mr.ewma_vol(losses)
    standardised = losses / sigma_next.shift(1)
    rows = []
    starts = range(WINDOW, len(losses) - HORIZON + 1, HORIZON)
    for t in starts:
        shocks = standardised.iloc[max(1, t - WINDOW):t].dropna().to_numpy()
        mc, sqrt_rule, _ = mr.mc_horizon(float(sigma_next.iloc[t - 1]), shocks, HORIZON, n_paths=5000, level=LEVEL, seed=t)
        rows.append({'start': losses.index[t], 'realised': float(losses.iloc[t:t + HORIZON].sum()), 'mc_var': mc, 'sqrt_time_var': sqrt_rule})
    blocks = pd.DataFrame(rows).set_index('start')
    out = {}
    for col in ('mc_var', 'sqrt_time_var'):
        hit = (blocks['realised'] > blocks[col]).to_numpy()
        out[col] = {'blocks': len(hit), 'exceptions': int(hit.sum()), 'expected': round(len(hit) * (1 - LEVEL), 1),
                    'kupiec_p': mr.kupiec(hit, LEVEL)[1], 'mean_var_pct': 100 * blocks[col].mean()}
    return blocks, out


def charts(fc, prices, table):
    FOLDER.mkdir(parents=True, exist_ok=True)
    paths = []
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={'height_ratios': [1, 1.6]})
    ax0.plot(prices.loc[fc.index.min():].index, prices.loc[fc.index.min():], color=INK, lw=1.2)
    ax0.set(ylabel='SAP, p/kWh', title='GB gas System Average Price')
    ax1.plot(fc.index, 100 * fc['loss'], color=GREY, lw=0.6, label='Daily loss for a buyer (price rise), %')
    ax1.plot(fc.index, 100 * fc['historical_var'], color=BLUE, lw=1.6, label='99% VaR: historical simulation')
    ax1.plot(fc.index, 100 * fc['fhs_var'], color=ORANGE, lw=1.6, label='99% VaR: filtered historical simulation')
    for method, colour, marker in (('historical', BLUE, 'o'), ('fhs', ORANGE, 'D')):
        hit = fc['loss'] > fc[f'{method}_var']
        ax1.scatter(fc.index[hit], 100 * fc['loss'][hit], color=colour, s=22, marker=marker, zorder=3, edgecolor='white', linewidth=0.8)
    ax1.set(ylabel='%', title='One-day 99% VaR and the days that broke it (markers)')
    ax1.legend(frameon=False, fontsize=8, loc='upper right')
    for ax in (ax0, ax1):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e1e0d9')
    fig.tight_layout()
    paths.append(FOLDER / 'var_backtest.png')
    fig.savefig(paths[-1], dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    t = table.set_index('method')
    y = np.arange(len(t))[::-1]
    ax.barh(y, t['exceptions'], height=0.5, color=BLUE)
    ax.axvline(t['expected'].iloc[0], color=INK, lw=1)
    ax.annotate(f"expected {t['expected'].iloc[0]:g}", (t['expected'].iloc[0], len(t) - 0.4), xytext=(4, 0), textcoords='offset points',
                fontsize=8, color=INK)
    for yi, (_, r) in zip(y, t.iterrows()):
        ax.annotate(f"{int(r['exceptions'])}  (Kupiec p {r['kupiec_p']:.3f})", (r['exceptions'], yi), xytext=(4, 0),
                    textcoords='offset points', va='center', fontsize=8, color=INK)
    ax.set_yticks(y, [METHODS[m] for m in t.index])
    ax.set(xlabel=f"Exceptions over {int(t['days'].iloc[0])} days", title='99% VaR exceptions by method')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    paths.append(FOLDER / 'exceptions_by_method.png')
    fig.savefig(paths[-1], dpi=110)
    plt.close(fig)
    return paths


if __name__ == '__main__':
    prices = load_sap()
    print(f'SAP: {prices.index.min():%Y-%m-%d} to {prices.index.max():%Y-%m-%d}, {prices.notna().sum()} days, '
          f'{prices.isna().sum()} missing; min {prices.min():.2f}, max {prices.max():.2f} p/kWh')
    losses = mr.log_returns(prices.dropna())                                  # buyer: a rise is a loss
    fc = mr.forecasts(losses, WINDOW, LEVEL, ES_LEVEL)
    table = pd.DataFrame([backtest(fc, m) for m in METHODS])
    blocks, ten = ten_day(losses, fc)
    worst_days = fc.nlargest(5, 'loss')[['loss', 'historical_var', 'normal_ewma_var', 'fhs_var']]
    worst_blocks = blocks.nlargest(3, 'realised')
    latest = fc.iloc[-1]

    pd.set_option('display.width', 220)
    print('\n1-day 99% VaR backtest, buyer:\n' + table.set_index('method').round(4).to_string())
    print('\n10-day 99% VaR, non-overlapping blocks:\n' + json.dumps(ten, indent=1, default=float))
    print('\nWorst days (loss and the VaR each method had set), %:\n' + (100 * worst_days).round(2).to_string())
    print('\nWorst 10-day stretches (start), %:\n' + (100 * worst_blocks).round(2).to_string())
    print(f"\nLatest ({fc.index[-1]:%Y-%m-%d}): EWMA vol {100 * latest['sigma_ewma']:.2f}%/day; 99% VaR historical "
          f"{100 * latest['historical_var']:.2f}%, FHS {100 * latest['fhs_var']:.2f}%; 97.5% ES FHS {100 * latest['fhs_es']:.2f}%")

    paths = charts(fc, prices, table)
    table.to_csv(FOLDER / 'backtest_1day.csv', index=False)
    fc.to_csv(FOLDER / 'daily_forecasts.csv')
    blocks.to_csv(FOLDER / 'blocks_10day.csv')

    mlflow.set_tracking_uri(f'sqlite:///{(OUT / "mlflow" / "mlflow.db").as_posix()}')
    if mlflow.get_experiment_by_name('gas-market-risk') is None:
        mlflow.create_experiment('gas-market-risk', artifact_location=(OUT / 'mlflow' / 'artifacts').resolve().as_uri(),
                                 tags={'project': 'electricity-pulse', 'position': 'gas buyer at the System Average Price'})
    mlflow.set_experiment('gas-market-risk')
    with mlflow.start_run(run_name=f'var-backtest-{pd.Timestamp.now():%Y%m%d-%H%M}',
                          description='1-day 99% VaR and 97.5% ES for a gas buyer, four methods, backtested 2022-2026') as run:
        mlflow.log_params({'level': LEVEL, 'es_level': ES_LEVEL, 'window': WINDOW, 'ewma_lambda': mr.LAMBDA, 'horizon_days': HORIZON,
                           'data': f'SAP {prices.index.min():%Y-%m-%d} to {prices.index.max():%Y-%m-%d}', 'position': 'buyer (price rise = loss)'})
        for r in table.to_dict(orient='records'):
            mlflow.log_metrics({f"{r['method']}_{k}": float(v) for k, v in r.items() if isinstance(v, (int, float)) and np.isfinite(v)})
        for col, d in ten.items():
            mlflow.log_metrics({f'ten_day_{col}_{k}': float(v) for k, v in d.items()})
        mlflow.log_artifacts(str(FOLDER), artifact_path='market_risk')
        run_id = run.info.run_id

    (OUT / 'market_risk.json').write_text(json.dumps({
        'run_id': run_id, 'level': LEVEL, 'es_level': ES_LEVEL, 'window': WINDOW,
        'data': {'first': f'{prices.index.min():%Y-%m-%d}', 'last': f'{prices.index.max():%Y-%m-%d}', 'days': int(prices.notna().sum()),
                 'max_p_kwh': float(prices.max()), 'max_day': f'{prices.idxmax():%Y-%m-%d}'},
        'backtest_from': f'{fc.index.min():%Y-%m-%d}', 'one_day': table.to_dict(orient='records'), 'ten_day': ten,
        'worst_days': (100 * worst_days).round(3).reset_index().astype({'day': str}).to_dict(orient='records'),
        'latest': {'day': f'{fc.index[-1]:%Y-%m-%d}', **{k: float(v) for k, v in latest.items()}}}, indent=2, default=float), encoding='utf-8')
    print(f'\nrun {run_id}; outputs in {FOLDER}')
