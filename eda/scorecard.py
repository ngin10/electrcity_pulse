"""A credit-style scorecard, and the tests a bank's model validation applies to one.

Built for a "low-renewable day" (share under 30%), but nothing here is specific to electricity: it is the
standard retail-credit toolkit, with "event" in place of "default".

Development
  bin_feature / woe_table   quantile bins on the development sample; weight of evidence per bin,
                            WoE = ln(share of events / share of non-events), so a higher WoE is riskier
  information_value         IV = sum((%events - %non-events) x WoE); the usual screen is IV >= 0.1
  fit_glm                   a logit GLM (binomial family) on the WoE-transformed features
  scorecard_points          points per bin: score = offset + factor x ln(odds of no event), PDO points double the odds
  GRADES / grade            a master scale: probability bands mapped to grades A (safest) to F

Validation
  discrimination            AUC, Gini = 2 x AUC - 1, Kolmogorov-Smirnov
  binomial_by_grade         per grade: observed events against the mean predicted probability, with a one-sided
                            binomial test and the Jeffreys test (the ECB's preferred calibration test for PD grades)
  hosmer_lemeshow           overall calibration across probability deciles
  psi                       population stability: development against validation distributions (also used per
                            feature, where it is called the characteristic stability index, CSI)
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

SMOOTH = 0.5                                   # added to each bin's counts so an empty side never gives ln(0)
GRADES = [('A', 0.0, 0.02), ('B', 0.02, 0.05), ('C', 0.05, 0.10), ('D', 0.10, 0.20), ('E', 0.20, 0.40), ('F', 0.40, 1.0001)]
PSI_LIMITS = (0.10, 0.25)                      # common practice: < 0.10 stable, 0.10-0.25 watch, > 0.25 shifted


# --- Development -----------------------------------------------------------------------------------------------------

def bin_edges(x, n_bins=5):
    """Quantile edges on the development sample, open at both ends so later values always fall in a bin."""
    qs = np.unique(np.nanquantile(np.asarray(x, dtype=float), np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.concatenate([[-np.inf], qs, [np.inf]])


def bin_feature(x, edges):
    """Bin index per value; missing values get their own bin (-1)."""
    x = np.asarray(x, dtype=float)
    out = np.searchsorted(edges, x, side='right') - 1
    out = np.clip(out, 0, len(edges) - 2)
    out[np.isnan(x)] = -1
    return out


def woe_table(bins, y, edges=None):
    """Counts, event rate and weight of evidence per bin, plus each bin's IV contribution."""
    df = pd.DataFrame({'bin': bins, 'y': np.asarray(y, dtype=int)})
    t = df.groupby('bin')['y'].agg(n='size', events='sum')
    t['non_events'] = t['n'] - t['events']
    dist_e = (t['events'] + SMOOTH) / (t['events'].sum() + SMOOTH * len(t))
    dist_n = (t['non_events'] + SMOOTH) / (t['non_events'].sum() + SMOOTH * len(t))
    t['event_rate'] = t['events'] / t['n']
    t['woe'] = np.log(dist_e / dist_n)
    t['iv'] = (dist_e - dist_n) * t['woe']
    if edges is not None:
        t['lower'] = [edges[b] if b >= 0 else np.nan for b in t.index]
        t['upper'] = [edges[b + 1] if b >= 0 else np.nan for b in t.index]
    return t


def information_value(table):
    return float(table['iv'].sum())


def is_monotonic(table):
    """WoE moves in one direction across the (non-missing) bins: a reviewer's first check on a scorecard."""
    w = table.loc[table.index >= 0, 'woe'].to_numpy()
    d = np.diff(w)
    return bool((d >= 0).all() or (d <= 0).all())


def woe_transform(x, edges, table):
    """Replace each value by its bin's WoE; a bin unseen in development gets WoE 0 (neutral)."""
    bins = bin_feature(x, edges)
    return pd.Series(bins).map(table['woe']).fillna(0.0).to_numpy()


def fit_glm(X_woe, y):
    """Logit GLM with a constant on WoE features."""
    return sm.GLM(np.asarray(y, dtype=float), sm.add_constant(X_woe, has_constant='add'), family=sm.families.Binomial()).fit()


def predict_proba(result, X_woe):
    return np.asarray(result.predict(sm.add_constant(X_woe, has_constant='add')), dtype=float)


def scorecard_points(result, tables, pdo=20, base_score=600, base_odds=50):
    """Points per bin. score = offset + factor x ln(odds of no event); +PDO points halves the odds of an event.

    With WoE defined as ln(%events / %non-events), ln(odds of an event) = a + sum(b_i x WoE_i), so each bin is worth
    -(b_i x WoE + a / k) x factor + offset / k, k being the number of features. Higher scores are safer.
    """
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    names = [c for c in result.params.index if c != 'const']
    a, k = float(result.params['const']), len(names)
    rows = []
    for name in names:
        b = float(result.params[name])
        for bin_id, row in tables[name].iterrows():
            rows.append({'feature': name, 'bin': int(bin_id), 'lower': row.get('lower'), 'upper': row.get('upper'), 'woe': row['woe'],
                         'points': round(-(b * row['woe'] + a / k) * factor + offset / k)})
    return pd.DataFrame(rows), {'pdo': pdo, 'base_score': base_score, 'base_odds': base_odds, 'factor': factor, 'offset': offset}


def score(points, X):
    """Total points per row from a points table and raw feature values."""
    total = np.zeros(len(X))
    for name, part in points.groupby('feature'):
        edges = np.concatenate([[-np.inf], part.loc[part['bin'] >= 0, 'upper'].to_numpy()])
        lookup = part.set_index('bin')['points']
        total += pd.Series(bin_feature(X[name], edges)).map(lookup).fillna(0).to_numpy()
    return total


def grade(p):
    labels = np.empty(len(p), dtype=object)
    for name, lo, hi in GRADES:
        labels[(p >= lo) & (p < hi)] = name
    return labels


# --- Validation ------------------------------------------------------------------------------------------------------

def auc(y, p):
    """Probability a random event day scores riskier than a random non-event day (ties count half)."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    ranks = stats.rankdata(p)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def discrimination(y, p):
    a = auc(y, p)
    ks = stats.ks_2samp(np.asarray(p)[np.asarray(y) == 1], np.asarray(p)[np.asarray(y) == 0]).statistic
    return {'auc': a, 'gini': 2 * a - 1, 'ks': float(ks)}


def gini_ci(y, p, block=14, reps=1000, seed=7):
    """95% interval for Gini by a moving-block bootstrap (neighbouring days are related)."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    n, blocks = len(y), int(np.ceil(len(y) / block))
    out = []
    for _ in range(reps):
        idx = (rng.integers(0, n - block + 1, size=blocks)[:, None] + np.arange(block)).ravel()[:n]
        if 0 < y[idx].sum() < n:
            out.append(2 * auc(y[idx], p[idx]) - 1)
    return tuple(np.percentile(out, [2.5, 97.5]))


def binomial_by_grade(y, p, grades):
    """Per grade: days, observed events, mean predicted probability, and two calibration tests.

    binomial_p: one-sided binomial test that the true rate is no higher than predicted (small p = under-predicted).
    jeffreys_p: the same question with a Jeffreys prior, Beta(d + 1/2, n - d + 1/2) evaluated at the prediction.
    """
    df = pd.DataFrame({'y': np.asarray(y, dtype=int), 'p': np.asarray(p, dtype=float), 'grade': grades})
    rows = []
    for g, part in df.groupby('grade'):
        n, d, pd_hat = len(part), int(part['y'].sum()), float(part['p'].mean())
        rows.append({'grade': g, 'days': n, 'events': d, 'observed_rate': d / n, 'predicted_rate': pd_hat,
                     'binomial_p': float(stats.binomtest(d, n, pd_hat, alternative='greater').pvalue),
                     'jeffreys_p': float(stats.beta(d + 0.5, n - d + 0.5).cdf(pd_hat))})
    return pd.DataFrame(rows).set_index('grade')


def hosmer_lemeshow(y, p, groups=10):
    """Chi-square over probability deciles; df = groups - 2. A small p-value means poor overall calibration."""
    df = pd.DataFrame({'y': np.asarray(y, dtype=int), 'p': np.asarray(p, dtype=float)})
    df['g'] = pd.qcut(df['p'].rank(method='first'), groups, labels=False)
    t = df.groupby('g').agg(n=('y', 'size'), obs=('y', 'sum'), exp=('p', 'sum'))
    chi2 = float((((t['obs'] - t['exp']) ** 2) / (t['exp'] * (1 - t['exp'] / t['n'])).clip(lower=1e-12)).sum())
    return chi2, float(stats.chi2.sf(chi2, groups - 2))


def brier(y, p):
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def psi(expected, actual, edges=None, n_bins=10, include_missing=True):
    """Population stability index of `actual` against `expected` (bins from `expected`, or the given edges).

    Missing values form their own bin. include_missing=False compares only the values present, which separates a
    change in data coverage from a change in the values themselves.
    """
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    if not include_missing:
        expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    edges = bin_edges(expected, n_bins) if edges is None else edges
    e = np.bincount(bin_feature(expected, edges) + 1, minlength=len(edges)) + SMOOTH
    a = np.bincount(bin_feature(actual, edges) + 1, minlength=len(edges)) + SMOOTH
    e, a = e / e.sum(), a / a.sum()
    return float(((a - e) * np.log(a / e)).sum())


def stability_grade(value, limits=PSI_LIMITS):
    return 'stable' if value < limits[0] else 'watch' if value < limits[1] else 'shifted'
