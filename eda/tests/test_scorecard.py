"""The scorecard toolkit against hand-checkable cases and known statistical behaviour. Synthetic data only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scorecard as sc  # noqa: E402


def test_woe_by_hand():
    # bin 0: 1 event, 9 non-events; bin 1: 9 events, 1 non-event (no smoothing effect worth worrying about at this size)
    bins = np.array([0] * 10 + [1] * 10)
    y = np.array([1] + [0] * 9 + [1] * 9 + [0])
    t = sc.woe_table(bins, y)
    de0, dn0 = (1 + 0.5) / (10 + 1), (9 + 0.5) / (10 + 1)
    assert t.loc[0, 'woe'] == pytest.approx(np.log(de0 / dn0))
    assert t.loc[1, 'woe'] == pytest.approx(-t.loc[0, 'woe'])       # symmetric case
    assert t.loc[1, 'woe'] > 0                                       # riskier bin has positive WoE
    assert sc.information_value(t) > 1.0


def test_bins_are_open_ended_and_missing_has_its_own_bin():
    edges = sc.bin_edges(np.arange(100), 4)
    assert edges[0] == -np.inf and edges[-1] == np.inf
    b = sc.bin_feature([-1e9, 50, 1e9, np.nan], edges)
    assert b[0] == 0 and b[2] == len(edges) - 2 and b[3] == -1


def test_auc_matches_definition_with_ties():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.5, 0.5, 0.1])
    # pairs (event, non-event): (0.9,0.5) win, (0.9,0.1) win, (0.5,0.5) tie, (0.5,0.1) win -> 3.5 / 4
    assert sc.auc(y, p) == pytest.approx(0.875)
    assert sc.discrimination(y, p)['gini'] == pytest.approx(0.75)


def test_hosmer_lemeshow_accepts_a_calibrated_model_and_rejects_a_biased_one():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.6, 5000)
    y = rng.random(5000) < p
    assert sc.hosmer_lemeshow(y, p)[1] > 0.01
    assert sc.hosmer_lemeshow(y, p / 3)[1] < 1e-6


def test_binomial_and_jeffreys_flag_under_prediction():
    p = np.full(200, 0.05)
    y = np.zeros(200, dtype=int)
    y[:30] = 1                                   # 15% observed against 5% predicted
    table = sc.binomial_by_grade(y, p, np.array(['C'] * 200))
    assert table.loc['C', 'binomial_p'] < 0.001 and table.loc['C', 'jeffreys_p'] < 0.001
    y[:10] = 1
    y[10:] = 0                                   # 5% observed: consistent
    assert sc.binomial_by_grade(y, p, np.array(['C'] * 200)).loc['C', 'jeffreys_p'] > 0.3


def test_psi_zero_for_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 20000)
    assert sc.psi(a, rng.normal(0, 1, 20000)) < 0.01
    assert sc.psi(a, rng.normal(1, 1, 20000)) > 0.25
    assert sc.stability_grade(0.05) == 'stable' and sc.stability_grade(0.2) == 'watch' and sc.stability_grade(0.4) == 'shifted'


def test_psi_can_separate_coverage_change_from_value_change():
    rng = np.random.default_rng(3)
    dev = rng.normal(0, 1, 4000)
    dev[:1200] = np.nan                          # 30% missing in development, none later: a coverage change
    later = rng.normal(0, 1, 4000)
    edges = sc.bin_edges(dev, 5)
    assert sc.psi(dev, later, edges=edges) > 0.25
    assert sc.psi(dev, later, edges=edges, include_missing=False) < 0.05


def test_points_follow_pdo_and_rank_like_probability():
    rng = np.random.default_rng(4)
    n = 3000
    x = rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2 + 1.5 * x)))).astype(int)
    X = pd.DataFrame({'x': x})
    edges = sc.bin_edges(X['x'], 5)
    tables = {'x': sc.woe_table(sc.bin_feature(X['x'], edges), y, edges)}
    woe = pd.DataFrame({'x': sc.woe_transform(X['x'], edges, tables['x'])})
    result = sc.fit_glm(woe, y)
    points, scaling = sc.scorecard_points(result, tables, pdo=20, base_score=600, base_odds=50)
    s = sc.score(points, X)
    p = sc.predict_proba(result, woe)
    # Higher score = safer: exactly reverse-ranked against the probability (score is linear in log-odds, so ranks match)
    from scipy.stats import spearmanr
    assert spearmanr(s, p).statistic == pytest.approx(-1.0)
    # PDO: 20 points more means the odds of no event double
    odds = (1 - p) / p
    implied = scaling['offset'] + scaling['factor'] * np.log(odds)
    assert np.abs(implied - s).max() < 2.0                         # only per-bin rounding separates them


def test_grades_cover_every_probability():
    p = np.array([0.0, 0.019, 0.02, 0.07, 0.15, 0.3, 0.99, 1.0])
    assert list(sc.grade(p)) == ['A', 'A', 'B', 'C', 'D', 'E', 'F', 'F']
