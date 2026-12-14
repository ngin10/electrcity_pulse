"""Market-risk building blocks: VaR and Expected Shortfall by four methods, Monte Carlo horizons, and backtests.

Conventions: `losses` are positive when the position loses. For a gas BUYER the loss is the price rise, so the
1-day loss is the log return (ln P_t - ln P_t-1); for a holder it would be minus that. Every forecast for day t+1
uses data up to day t only.

Methods (1-day VaR at confidence `level`, ES at `es_level`):
  historical      the empirical quantile of the last `window` losses ("replay the past")
  normal_rolling  z x the standard deviation of the last `window` losses
  normal_ewma     z x an EWMA volatility (RiskMetrics, lambda = 0.94): reacts quickly when markets turn
  fhs             filtered historical simulation: Monte Carlo draws of past standardised losses (loss / EWMA vol on
                  its own day), rescaled by today's EWMA vol. Fat tails from history, today's volatility level.

Horizons: mc_horizon simulates h-day paths, bootstrapping standardised shocks and updating the EWMA variance
along each path (so a large first day raises the volatility of the next), against the square-root-of-time rule.

Backtests: Kupiec (exception count), Christoffersen (independence, and both together), the Basel traffic light,
and an Expected Shortfall check on exception days.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats

LAMBDA = 0.94                       # RiskMetrics daily decay
TRAFFIC_LIGHT = (4, 9)              # Basel, 99% VaR over 250 days: <= 4 exceptions green, 5-9 yellow, >= 10 red


def log_returns(prices):
    prices = pd.Series(prices, dtype=float)
    return np.log(prices).diff().dropna()


def ewma_vol(returns, lam=LAMBDA, warmup=30):
    """sigma_t+1 from returns up to t: sigma^2_t+1 = lam x sigma^2_t + (1 - lam) x r_t^2, seeded by the first
    `warmup` days' variance. Element t is the forecast FOR day t+1 (made at the end of day t)."""
    r = np.asarray(returns, dtype=float)
    var = np.empty(len(r))
    v = float(np.var(r[:warmup])) if len(r) >= warmup else float(np.var(r))
    for t in range(len(r)):
        v = lam * v + (1 - lam) * r[t] ** 2
        var[t] = v
    return pd.Series(np.sqrt(var), index=getattr(returns, 'index', None))


def normal_var_es(sigma, level=0.99, es_level=0.975):
    z = stats.norm.ppf(level)
    z_es = stats.norm.ppf(es_level)
    return sigma * z, sigma * stats.norm.pdf(z_es) / (1 - es_level)


def empirical_var_es(sample, level=0.99, es_level=0.975):
    sample = np.asarray(sample, dtype=float)
    var = float(np.quantile(sample, level))
    cut = np.quantile(sample, es_level)
    return var, float(sample[sample >= cut].mean())


def forecasts(losses, window=250, level=0.99, es_level=0.975, lam=LAMBDA, n_sims=10000, seed=7):
    """One row per day t+1 (from the first day with `window` days behind it): each method's VaR and ES."""
    rng = np.random.default_rng(seed)
    losses = pd.Series(losses, dtype=float)
    sigma_next = ewma_vol(losses, lam)                                 # index t: forecast for t+1
    sigma_own = sigma_next.shift(1)                                    # each day's own vol, known the day before
    standardised = losses / sigma_own
    rows = []
    for t in range(window, len(losses)):
        past = losses.iloc[t - window:t]                               # days t-window .. t-1
        hs_var, hs_es = empirical_var_es(past, level, es_level)
        sd = float(past.std(ddof=1))
        nr_var, nr_es = normal_var_es(sd, level, es_level)
        s = float(sigma_next.iloc[t - 1])                              # forecast for day t made at the end of t-1
        ne_var, ne_es = normal_var_es(s, level, es_level)
        z = standardised.iloc[max(1, t - window):t].dropna().to_numpy()
        draws = s * rng.choice(z, size=n_sims, replace=True)
        fhs_var, fhs_es = empirical_var_es(draws, level, es_level)
        rows.append({'day': losses.index[t], 'loss': float(losses.iloc[t]), 'sigma_ewma': s,
                     'historical_var': hs_var, 'historical_es': hs_es, 'normal_rolling_var': nr_var, 'normal_rolling_es': nr_es,
                     'normal_ewma_var': ne_var, 'normal_ewma_es': ne_es, 'fhs_var': fhs_var, 'fhs_es': fhs_es})
    return pd.DataFrame(rows).set_index('day')


def mc_horizon(sigma0, shocks, horizon=10, lam=LAMBDA, n_paths=20000, level=0.99, seed=7):
    """h-day loss VaR by Monte Carlo: each path bootstraps standardised shocks and updates the EWMA variance daily.
    Returns (Monte Carlo VaR, square-root-of-time VaR from the same 1-day distribution, the simulated h-day losses)."""
    rng = np.random.default_rng(seed)
    shocks = np.asarray(shocks, dtype=float)
    var = np.full(n_paths, sigma0 ** 2)
    total = np.zeros(n_paths)
    for _ in range(horizon):
        r = np.sqrt(var) * rng.choice(shocks, size=n_paths, replace=True)
        total += r
        var = lam * var + (1 - lam) * r ** 2
    one_day = sigma0 * np.quantile(shocks, level)
    return float(np.quantile(total, level)), float(one_day * math.sqrt(horizon)), total


# --- Backtests -------------------------------------------------------------------------------------------------------

def _ll(p, x, n):
    """Bernoulli log-likelihood of x exceptions in n days, safe at p = 0 or 1."""
    return (x * math.log(p) if x else 0.0) + ((n - x) * math.log(1 - p) if n - x else 0.0)


def kupiec(exceptions, level=0.99):
    """Proportion of failures: LR statistic and p-value that the exception rate is 1 - level. Zero exceptions
    is a valid outcome (with enough days it says the VaR is too cautious)."""
    e = np.asarray(exceptions, dtype=bool)
    n, x = len(e), int(e.sum())
    p0, p_hat = 1 - level, x / n
    lr = -2 * (_ll(p0, x, n) - _ll(p_hat, x, n))
    return float(lr), float(stats.chi2.sf(max(lr, 0.0), 1))


def christoffersen(exceptions, level=0.99):
    """Independence (does an exception make tomorrow's likelier?) and conditional coverage (Kupiec + independence)."""
    e = np.asarray(exceptions, dtype=int)
    a, b = e[:-1], e[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr_ind = -2 * (_ll(p, n01 + n11, n00 + n01 + n10 + n11) - _ll(p01, n01, n00 + n01) - _ll(p11, n11, n10 + n11))
    lr_uc, _ = kupiec(e, level)
    lr_cc = lr_uc + lr_ind
    return {'lr_ind': float(lr_ind), 'p_ind': float(stats.chi2.sf(max(lr_ind, 0.0), 1)), 'lr_cc': float(lr_cc),
            'p_cc': float(stats.chi2.sf(max(lr_cc, 0.0), 2)), 'p_exception_after_exception': p11, 'p_exception_after_none': p01}


def traffic_light(exceptions_250):
    green, yellow = TRAFFIC_LIGHT
    return 'green' if exceptions_250 <= green else 'yellow' if exceptions_250 <= yellow else 'red'


def es_check(losses, var, es, sigma):
    """On exception days: realised loss against predicted ES (ratio near 1 is right; above 1, ES too small), and
    McNeil-Frey's test that the standardised excess (loss - ES) / sigma has mean zero (one-sided: ES too small)."""
    losses, var, es, sigma = (np.asarray(x, dtype=float) for x in (losses, var, es, sigma))
    hit = losses > var
    if hit.sum() < 2:
        return {'exceptions': int(hit.sum()), 'loss_to_es_ratio': np.nan, 'mcneil_frey_p': np.nan}
    excess = (losses[hit] - es[hit]) / sigma[hit]
    t = excess.mean() / (excess.std(ddof=1) / math.sqrt(len(excess)))
    return {'exceptions': int(hit.sum()), 'loss_to_es_ratio': float(losses[hit].mean() / es[hit].mean()),
            'mcneil_frey_p': float(stats.t.sf(t, len(excess) - 1))}
