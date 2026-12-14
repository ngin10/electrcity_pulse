"""Build and validate a low-renewable-day scorecard the way a bank builds and validates a PD scorecard.

    python eda/train_scorecard.py

Event: the day's renewable share is under 30% (gas sets the price on such days). Development sample: every day
before 2025 (17% events). Out-of-time validation: 2025 onward (15%). The scorecard is fitted once on development,
as a credit scorecard is, and never sees the validation days.

Steps: quantile-bin each candidate (features known at the 18:00 cutoff), screen by information value, drop
correlated WoE features, fit a logit GLM, drop features with the wrong sign or p > 0.05, scale to points, map to
grades, then validate discrimination, calibration and stability on both samples, quarter by quarter, and against
a gradient-boosting challenger. Logged to the MLflow experiment "low-renewable-scorecard"; the numbers the
validation report quotes go to eda/out/scorecard.json.
"""
import json
import os
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import scorecard as sc
from lib import OUT

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')
THRESHOLD = 30.0
SPLIT = pd.Timestamp('2025-01-01')
CANDIDATES = ['fc_share_estimate', 'fc_wind_solar_mean_mw', 'wx_wind_100m_mean_kmh', 'ndf_mean_mw', 'wx_temperature_mean_c',
              'wx_radiation_mean_wm2', 'fuel_share_lag2', 'fuel_share_lag7', 'cal_is_weekend']
IV_MIN, CORR_MAX, P_MAX = 0.10, 0.70, 0.05
BLUE, ORANGE, GREY, INK = '#2a78d6', '#eb6834', '#898781', '#0b0b0b'
FOLDER = OUT / 'scorecard'
FOLDER.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e1e0d9', 'axes.edgecolor': '#c3c2b7', 'font.size': 9})

frame = pd.read_parquet(OUT / 'features_day_ahead.parquet').set_index('target_date').sort_index()
frame = frame[frame['target'].notna()]
y_all = (frame['target'] < THRESHOLD).astype(int)
dev, oot = frame[frame.index < SPLIT], frame[frame.index >= SPLIT]
y_dev, y_oot = y_all[dev.index], y_all[oot.index]


def build():
    """Binning, IV screen, correlation filter and a GLM pruned for sign and significance."""
    edges, tables, screen = {}, {}, []
    for name in CANDIDATES:
        n_bins = 2 if dev[name].nunique() <= 2 else 5
        edges[name] = sc.bin_edges(dev[name], n_bins)
        tables[name] = sc.woe_table(sc.bin_feature(dev[name], edges[name]), y_dev, edges[name])
        screen.append({'feature': name, 'iv': sc.information_value(tables[name]), 'monotonic_woe': sc.is_monotonic(tables[name])})
    screen = pd.DataFrame(screen).set_index('feature').sort_values('iv', ascending=False)
    woe_dev = pd.DataFrame({n: sc.woe_transform(dev[n], edges[n], tables[n]) for n in CANDIDATES}, index=dev.index)

    kept = []
    for name in screen.index[screen['iv'] >= IV_MIN]:          # strongest first; drop anything too correlated with a keeper
        if all(abs(np.corrcoef(woe_dev[name], woe_dev[k])[0, 1]) <= CORR_MAX for k in kept):
            kept.append(name)
    screen['decision'] = ['kept' if n in kept else ('IV below 0.10' if screen.loc[n, 'iv'] < IV_MIN else 'correlated with a stronger feature')
                          for n in screen.index]
    while True:
        result = sc.fit_glm(woe_dev[kept], y_dev)
        coefs, pvals = result.params.drop('const'), result.pvalues.drop('const')
        bad = [n for n in kept if coefs[n] <= 0 or pvals[n] > P_MAX]  # WoE is "riskier when higher": the sign must be +
        if not bad:
            break
        worst = max(bad, key=lambda n: pvals[n] if coefs[n] > 0 else np.inf)
        kept.remove(worst)
        screen.loc[worst, 'decision'] = 'dropped in the GLM (sign or p-value)'
    return edges, tables, screen, kept, result


def woe(frame_part, names, edges, tables):
    return pd.DataFrame({n: sc.woe_transform(frame_part[n], edges[n], tables[n]) for n in names}, index=frame_part.index)


def validate(y, p, label):
    d = sc.discrimination(y, p)
    lo, hi = sc.gini_ci(y, p)
    hl, hl_p = sc.hosmer_lemeshow(y, p)
    return {f'{label}_{k}': v for k, v in {**d, 'gini_ci_low': lo, 'gini_ci_high': hi, 'hosmer_lemeshow': hl,
                                          'hosmer_lemeshow_p': hl_p, 'brier': sc.brier(y, p), 'event_rate': float(np.mean(y)),
                                          'mean_predicted': float(np.mean(p)), 'days': len(y)}.items()}


def roc_points(y, p):
    order = np.argsort(-np.asarray(p))
    y = np.asarray(y)[order]
    return np.r_[0, np.cumsum(1 - y) / (1 - y).sum()], np.r_[0, np.cumsum(y) / y.sum()]


def charts(y_dev, p_dev, y_oot, p_oot, calib, score_dev, score_oot):
    paths = []
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for y, p, colour, label in ((y_dev, p_dev, BLUE, 'Development (before 2025)'), (y_oot, p_oot, ORANGE, 'Out of time (2025-26)')):
        fpr, tpr = roc_points(y, p)
        ax.plot(fpr, tpr, color=colour, lw=2, label=f'{label}: Gini {2 * sc.auc(y, p) - 1:.2f}')
    ax.plot([0, 1], [0, 1], color=GREY, lw=1)
    ax.set(xlabel='Non-event days flagged', ylabel='Event days flagged', title='ROC: discrimination')
    ax.legend(frameon=False, loc='lower right')
    paths.append(FOLDER / 'roc.png')
    fig.tight_layout(); fig.savefig(paths[-1]); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(calib))
    ax.bar(x - 0.18, 100 * calib['predicted_rate'], width=0.34, color=BLUE, label='Predicted')
    ax.bar(x + 0.18, 100 * calib['observed_rate'], width=0.34, color=ORANGE, label='Observed')
    for i, (_, r) in enumerate(calib.iterrows()):
        ax.annotate(f"{int(r['events'])}/{int(r['days'])}", (i + 0.18, 100 * r['observed_rate']), xytext=(0, 3),
                    textcoords='offset points', ha='center', fontsize=8, color=INK)
    ax.set_xticks(x, calib.index)
    ax.set(xlabel='Grade (A safest)', ylabel='Low-renewable days, %', title='Calibration by grade, out of time')
    ax.legend(frameon=False)
    paths.append(FOLDER / 'calibration_by_grade.png')
    fig.tight_layout(); fig.savefig(paths[-1]); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bins = np.linspace(min(score_dev.min(), score_oot.min()), max(score_dev.max(), score_oot.max()), 25)
    ax.hist(score_dev, bins=bins, density=True, color=BLUE, alpha=0.55, label='Development')
    ax.hist(score_oot, bins=bins, density=True, color=ORANGE, alpha=0.55, label='Out of time')
    ax.set(xlabel='Score (higher = safer)', ylabel='Share of days', title='Score distribution: stability')
    ax.legend(frameon=False)
    paths.append(FOLDER / 'score_distribution.png')
    fig.tight_layout(); fig.savefig(paths[-1]); plt.close(fig)
    return paths


if __name__ == '__main__':
    edges, tables, screen, kept, result = build()
    woe_dev, woe_oot = woe(dev, kept, edges, tables), woe(oot, kept, edges, tables)
    p_dev, p_oot = sc.predict_proba(result, woe_dev), sc.predict_proba(result, woe_oot)
    points, scaling = sc.scorecard_points(result, {n: tables[n] for n in kept})
    score_dev, score_oot = sc.score(points, dev), sc.score(points, oot)

    metrics = {**validate(y_dev, p_dev, 'dev'), **validate(y_oot, p_oot, 'oot')}
    calib_dev = sc.binomial_by_grade(y_dev, p_dev, sc.grade(p_dev))
    calib_oot = sc.binomial_by_grade(y_oot, p_oot, sc.grade(p_oot))
    metrics['score_psi'] = sc.psi(score_dev, score_oot)
    csi = {n: sc.psi(dev[n], oot[n], edges=edges[n]) for n in kept}
    csi_present = {n: sc.psi(dev[n], oot[n], edges=edges[n], include_missing=False) for n in kept}
    missing = {n: {'dev': float(dev[n].isna().mean()), 'oot': float(oot[n].isna().mean())} for n in kept}
    present = dev[kept].notna().all(axis=1).to_numpy()   # score stability on development days with every feature present
    metrics['score_psi_complete_dev_days'] = sc.psi(score_dev[present], score_oot)
    quarterly = pd.DataFrame([{'quarter': str(q), 'days': len(part), 'events': int(y_oot[part.index].sum()),
                               'gini': 2 * sc.auc(y_oot[part.index], p_oot[oot.index.get_indexer(part.index)]) - 1
                               if 0 < y_oot[part.index].sum() < len(part) else np.nan}
                              for q, part in oot.groupby(oot.index.to_period('Q'))]).set_index('quarter')

    # Challenger: gradient boosting on the raw candidates (no binning), same development days
    challenger = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=7)
    challenger.fit(dev[CANDIDATES], y_dev)
    p_chal = challenger.predict_proba(oot[CANDIDATES])[:, 1]
    metrics.update({f'challenger_oot_{k}': v for k, v in sc.discrimination(y_oot, p_chal).items()})
    metrics['challenger_oot_brier'] = sc.brier(y_oot, p_chal)

    print('Feature screen:\n' + screen.round(3).to_string())
    print('\nGLM on WoE (development):\n' + result.summary2().tables[1].round(4).to_string())
    print('\nScorecard points:\n' + points.to_string(index=False))
    print('\nCalibration by grade, out of time:\n' + calib_oot.round(4).to_string())
    print('\nGini by quarter:\n' + quarterly.round(3).to_string())
    print('\nCSI per feature (with the missing bin / values present only):',
          {k: (round(csi[k], 3), round(csi_present[k], 3)) for k in kept}, '\nmissing share:', missing)
    print('\nMetrics:', json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, indent=1))

    paths = charts(y_dev, p_dev, y_oot, p_oot, calib_oot, score_dev, score_oot)
    for name, table in (('feature_screen.csv', screen), ('woe_tables.csv', pd.concat(tables, names=['feature']).reset_index()),
                        ('scorecard_points.csv', points), ('glm_coefficients.csv', result.summary2().tables[1]),
                        ('calibration_by_grade_dev.csv', calib_dev), ('calibration_by_grade_oot.csv', calib_oot),
                        ('gini_by_quarter.csv', quarterly)):
        table.to_csv(FOLDER / name, index=name not in ('scorecard_points.csv',))

    mlflow.set_tracking_uri(f'sqlite:///{(OUT / "mlflow" / "mlflow.db").as_posix()}')
    if mlflow.get_experiment_by_name('low-renewable-scorecard') is None:
        mlflow.create_experiment('low-renewable-scorecard', artifact_location=(OUT / 'mlflow' / 'artifacts').resolve().as_uri(),
                                 tags={'project': 'electricity-pulse', 'event': f'renewable share under {THRESHOLD:g}%'})
    mlflow.set_experiment('low-renewable-scorecard')
    with mlflow.start_run(run_name=f'scorecard-{pd.Timestamp.now():%Y%m%d-%H%M}',
                          description='WoE logit scorecard for low-renewable days, developed before 2025, validated out of time') as run:
        mlflow.log_params({'event': f'share < {THRESHOLD:g}%', 'development': f'{dev.index.min():%Y-%m-%d} to {dev.index.max():%Y-%m-%d}',
                           'out_of_time': f'{oot.index.min():%Y-%m-%d} to {oot.index.max():%Y-%m-%d}', 'candidates': ', '.join(CANDIDATES),
                           'features': ', '.join(kept), 'iv_min': IV_MIN, 'corr_max': CORR_MAX, 'p_max': P_MAX,
                           **{f'scaling_{k}': round(v, 4) for k, v in scaling.items()}})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
        mlflow.log_metrics({f'csi_{k}': v for k, v in csi.items()})
        mlflow.log_metrics({f'csi_present_{k}': v for k, v in csi_present.items()})
        mlflow.log_artifacts(str(FOLDER), artifact_path='scorecard')
        run_id = run.info.run_id

    (OUT / 'scorecard.json').write_text(json.dumps({
        'run_id': run_id, 'threshold': THRESHOLD, 'features': kept, 'metrics': metrics, 'csi': csi, 'csi_present': csi_present,
        'missing_share': missing, 'scaling': scaling,
        'screen': screen.reset_index().to_dict(orient='records'),
        'glm': result.summary2().tables[1].reset_index().rename(columns={'index': 'term'}).to_dict(orient='records'),
        'calibration_oot': calib_oot.reset_index().to_dict(orient='records'),
        'calibration_dev': calib_dev.reset_index().to_dict(orient='records'),
        'gini_by_quarter': quarterly.reset_index().to_dict(orient='records'),
        'charts': [str(Path(p).name) for p in paths]}, indent=2, default=float), encoding='utf-8')
    print(f'\nrun {run_id}; outputs in {FOLDER}')
