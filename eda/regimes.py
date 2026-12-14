"""Day-ahead weather regimes by clustering, and where the champion struggles across them.

    python eda/regimes.py

Each day is described by inputs published before the 18:00 cutoff (wind+solar and demand forecasts, forecast
wind speed, temperature and solar radiation), standardised on the days before 2025. k-means is fitted on those
days only, with k chosen by the silhouette score and cross-checked against a Gaussian mixture's BIC; later days are
assigned to the nearest centre. Because the regime is known the evening before, it can flag tomorrow as one of the
regimes where forecasts are weakest.

For each regime: its typical conditions (centre in original units), how often it occurs, and the champion's
walk-forward MAE (with a 14-day block-bootstrap interval), bias and 80% interval coverage. Writes
eda/out/regimes.json and eda/out/regimes/.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from lib import OUT

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

INPUTS = ['fc_wind_solar_mean_mw', 'ndf_mean_mw', 'wx_wind_100m_mean_kmh', 'wx_temperature_mean_c', 'wx_radiation_mean_wm2']
SPLIT = pd.Timestamp('2025-01-01')
K_RANGE = range(2, 9)
SEED = 7
FOLDER = OUT / 'regimes'


def standardise(X, reference):
    """Fill gaps with the reference median, scale with the reference mean and spread."""
    filled = X.fillna(reference.median())
    return (filled - reference.mean()) / reference.std()


def choose_k(Z, k_range=K_RANGE, seed=SEED):
    """Silhouette for k-means and BIC for a Gaussian mixture at each k; k-means' best silhouette decides."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        gm = GaussianMixture(n_components=k, covariance_type='full', n_init=5, random_state=seed).fit(Z)
        rows.append({'k': k, 'silhouette': float(silhouette_score(Z, km.labels_)), 'gmm_bic': float(gm.bic(Z)),
                     'inertia': float(km.inertia_)})
    table = pd.DataFrame(rows).set_index('k')
    return int(table['silhouette'].idxmax()), table


def describe(centres):
    """Plain-language names from each centre's standardised position (|z| >= 0.5 counts as notable)."""
    names = []
    for _, c in centres.iterrows():
        parts = []
        parts.append('windy' if c['wx_wind_100m_mean_kmh'] >= 0.5 else 'still' if c['wx_wind_100m_mean_kmh'] <= -0.5 else 'moderate wind')
        parts.append('cold' if c['wx_temperature_mean_c'] <= -0.5 else 'warm' if c['wx_temperature_mean_c'] >= 0.5 else 'mild')
        if c['wx_radiation_mean_wm2'] >= 0.5:
            parts.append('sunny')
        if c['ndf_mean_mw'] >= 0.5:
            parts.append('high demand')
        elif c['ndf_mean_mw'] <= -0.5:
            parts.append('low demand')
        names.append(', '.join(parts))
    return names


def by_regime(wf, labels, block=14, reps=1000, seed=SEED):
    """Champion accuracy per regime: MAE with a block-bootstrap 95% interval, bias, coverage, days."""
    rng = np.random.default_rng(seed)
    err = (wf['actual'] - wf['pred'])
    inside = (wf['actual'] >= wf['low']) & (wf['actual'] <= wf['high'])
    rows = []
    for regime in sorted(labels.unique()):
        e = err[labels == regime].to_numpy()
        n = len(e)
        if n < block:
            lo = hi = np.nan
        else:
            starts = rng.integers(0, n - block + 1, size=(reps, int(np.ceil(n / block))))
            means = [np.abs(e[(s[:, None] + np.arange(block)).ravel()[:n]]).mean() for s in starts]
            lo, hi = np.percentile(means, [2.5, 97.5])
        cov = inside[labels == regime][wf.loc[labels == regime, 'low'].notna()]
        rows.append({'regime': int(regime), 'days': n, 'mae': float(np.abs(e).mean()), 'mae_ci_low': float(lo), 'mae_ci_high': float(hi),
                     'bias': float(e.mean()), 'coverage80_pct': float(100 * cov.mean()) if len(cov) else np.nan})
    return pd.DataFrame(rows).set_index('regime')


def chart(table, overall, path):
    t = table.sort_values('mae')
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(t) + 1.4))
    y = np.arange(len(t))
    ax.errorbar(t['mae'], y, xerr=[t['mae'] - t['mae_ci_low'], t['mae_ci_high'] - t['mae']], fmt='o', color='#2a78d6',
                ecolor='#2a78d6', capsize=3, markersize=7)
    ax.axvline(overall, color='#898781', lw=1)
    ax.annotate(f'all days {overall:.2f}', xy=(overall, 1), xycoords=('data', 'axes fraction'), xytext=(4, -2), textcoords='offset points',
                va='top', fontsize=8, color='#52514e')
    ax.set_yticks(y, [f"{r}: {n} ({d} days)" for r, n, d in zip(t.index, t['name'], t['days'])])
    ax.set_ylim(-0.6, len(t) - 0.3)
    ax.set(xlabel='Champion walk-forward MAE, points (95% interval)')
    fig.suptitle('Champion error by day-ahead weather regime', x=0.02, ha='left', fontsize=11, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    import train_ensembles as te

    FOLDER.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(OUT / 'features_day_ahead.parquet').set_index('target_date').sort_index()
    dev = frame[frame.index < SPLIT]
    present = dev[INPUTS].notna().all(axis=1)                  # cluster on complete development days only
    Z_dev = standardise(dev.loc[present, INPUTS], dev.loc[present, INPUTS])
    k, k_table = choose_k(Z_dev)
    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Z_dev)
    Z_all = standardise(frame[INPUTS], dev.loc[present, INPUTS])
    labels = pd.Series(km.predict(Z_all), index=frame.index, name='regime')

    centres_z = pd.DataFrame(km.cluster_centers_, columns=INPUTS)
    reference = dev.loc[present, INPUTS]
    centres = centres_z * reference.std() + reference.mean()
    names = describe(centres_z)

    champion = te.ensemble_walk_forward('blend_bayes_lgbm')[0]
    table = by_regime(champion, labels.reindex(champion.index))
    table['name'] = [names[r] for r in table.index]
    table['share_of_days_pct'] = [100 * float((labels.reindex(champion.index) == r).mean()) for r in table.index]
    overall = float((champion['actual'] - champion['pred']).abs().mean())
    chart(table, overall, FOLDER / 'mae_by_regime.png')

    print(f'k = {k} by silhouette (GMM BIC lowest at k = {int(k_table["gmm_bic"].idxmin())})\n' + k_table.round(3).to_string())
    print('\nCentres (original units):\n' + centres.assign(name=names).round(1).to_string())
    print(f'\nChampion by regime (walk-forward, all days MAE {overall:.3f}):\n' + table.round(3).to_string())

    k_table.to_csv(FOLDER / 'choose_k.csv')
    centres.assign(name=names).rename_axis('regime').to_csv(FOLDER / 'centres.csv')
    table.to_csv(FOLDER / 'champion_by_regime.csv')
    (OUT / 'regimes.json').write_text(json.dumps({
        'inputs': INPUTS, 'k': k, 'gmm_bic_best_k': int(k_table['gmm_bic'].idxmin()), 'choose_k': k_table.reset_index().to_dict(orient='records'),
        'centres': centres.assign(name=names).reset_index(names='regime').to_dict(orient='records'),
        'champion_overall_mae': overall, 'champion_by_regime': table.reset_index().to_dict(orient='records')}, indent=2, default=float),
        encoding='utf-8')
