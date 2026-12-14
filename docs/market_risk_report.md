# Market-risk report: VaR and Expected Shortfall for a GB gas buyer

| | |
|---|---|
| **Position** | A buyer of gas at the daily System Average Price (SAP): a price **rise** is a loss, so the risk is in the upper tail |
| **Data** | National Gas SAP, 15 November 2021 – 22 November 2026 (1,834 gas days; peak 19.39 p/kWh on 29 August 2022) |
| **Measures** | 1-day 99% VaR and 97.5% Expected Shortfall (the Basel FRTB pair); 10-day 99% VaR |
| **Backtest** | 1,583 days from 24 July 2022 (each forecast uses only earlier days), which includes the 2022 crisis |
| **Code** | [`eda/market_risk.py`](../eda/market_risk.py) (methods and tests, unit-tested), [`eda/var_backtest.py`](../eda/var_backtest.py) (backtest) |
| **Evidence** | MLflow experiment `gas-market-risk` |
| **Conclusion** | **Filtered historical simulation is the only method that passes every 1-day test.** All four methods' Expected Shortfall is too small, and 10-day VaR is unreliable whichever way it is scaled. |

## 1. Methods

| Method | How the 1-day 99% VaR is set |
|---|---|
| Historical simulation | The 99th percentile of the last 250 daily losses: "tomorrow looks like one of the last 250 days" |
| Normal, rolling | 2.33 × the standard deviation of the last 250 days |
| Normal, EWMA | 2.33 × an exponentially weighted volatility (RiskMetrics, λ = 0.94): recent days count more, so it reacts quickly |
| **Filtered historical simulation (FHS)** | **Monte Carlo:** 10,000 draws of past *standardised* losses (each loss ÷ the EWMA volatility of its day), rescaled by today's volatility. It keeps history's fat tails at today's volatility level. |

Each method's ES is the average loss beyond its 97.5% quantile: the empirical tail for historical simulation and FHS, and the normal formula for the other two.

## 2. One-day 99% VaR backtest

![VaR backtest](images/analysis/var_backtest.png)

| Method | Exceptions (15.8 expected) | Kupiec p | Christoffersen independence p | Conditional coverage p | Basel zone: latest 250 days | Basel zone: worst 250 days |
|---|---|---|---|---|---|---|
| Historical simulation | 15 | 0.83 | 0.13 | 0.31 | green (1) | **yellow (8)**, to Mar 2026 |
| Normal, rolling | 19 | 0.44 | **0.001** | **0.003** | green (1) | **red (10)**, to Mar 2026 |
| Normal, EWMA | **32** | **< 0.001** | 0.68 | **0.002** | **yellow (5)** | yellow (8) |
| **FHS** | **16** | **0.97** | **0.57** | **0.85** | **green (1)** | **green (4)** |

![Exceptions by method](images/analysis/exceptions_by_method.png)

The lessons from the textbook show up in the data:
- **Fat tails:** the normal distribution underestimates extreme days. With EWMA volatility the *level* is right but the *shape* is wrong, so it breaks **twice** as often as it should.
- **Volatility clusters:** a 250-day standard deviation reacts too slowly. Its exceptions arrive in runs (after an exception, the next day is an exception 16% of the time, against about 1% otherwise), and it reached the Basel **red** zone in the February–March 2026 spike.
- **Historical simulation** counts right overall but is slow to react: its VaR is a step function that only moves when an extreme day enters or leaves the window (see the chart).
- **FHS** combines fat tails with today's volatility, and passes every test.

## 3. Expected Shortfall check

On exception days, compare the realised loss with the predicted ES. A ratio of 1 is right; above 1, ES is too small. The McNeil–Frey test is one-sided: a small p means ES is too small.

| Method | Mean loss ÷ mean ES on exception days | McNeil–Frey p |
|---|---|---|
| Historical simulation | 1.23 | 0.006 |
| Normal, rolling | 1.46 | < 0.001 |
| Normal, EWMA | 1.32 | < 0.001 |
| FHS | 1.27 | 0.007 |

**Every method understates how bad the bad days are.** VaR can pass while ES fails. This is why regulators moved from VaR to ES, and why the 2022 and 2026 stress scenarios must be modelled explicitly, not inferred from a quantile.

## 4. Ten-day VaR: Monte Carlo against the square-root-of-time rule

There are 158 non-overlapping 10-day blocks, so 1.6 exceptions are expected at 99%.

| Method | Exceptions | Kupiec p | Mean 10-day VaR |
|---|---|---|---|
| Monte Carlo paths (FHS shocks, EWMA variance updated along each path) | 5 | 0.03 | 42.9% |
| √10 × the 1-day FHS VaR | 4 | 0.10 | 46.5% |

- **Neither is reliable.** Both break 2.5–3 times as often as they should; the sample is small and the Kupiec test is weak with 158 blocks.
- **Updating volatility along each path changes the shape, not the coverage.** Paths that start with a large shock become more volatile, but the Monte Carlo VaR is *below* the √10 figure in half the blocks (52%). Its three extra exceptions (June 2023, May 2024, July 2024) all came in such blocks.
- **The February 2026 spike broke both.** The 10 days from 23 February lost 59%, against a VaR of about 32%. Three of the four 1-day methods also had their worst 250-day stretch end in March 2026; FHS's ended in August 2023, still in the green zone.

## 5. Worst days

| Day | Loss (price rise) | Historical VaR | EWMA normal VaR | FHS VaR |
|---|---|---|---|---|
| 20 Oct 2022 | **90.6%** | 53.5% ✗ | 67.2% ✗ | 93.1% ✓ |
| 2 Nov 2022 | 72.6% | 60.5% ✗ | 76.9% ✓ | 106.6% ✓ |
| 8 Sep 2022 | 43.7% | 60.5% ✓ | 31.5% ✗ | 40.9% ✗ |

These are within-day balancing prices, which can swing by tens of per cent in a day. A forward contract would move far less.

**Latest (22 November 2026):**
- EWMA volatility: 3.0% a day.
- 1-day 99% VaR: 7.5% (historical), 7.9% (FHS).

So on about 1 day in 100, tomorrow's gas costs more than 8% above today's.

## 6. Limitations, and what this means for Idea A

- **SAP is a spot balancing price.** A business's budget is usually exposed to **forward** prices, set months ahead. A budget-at-risk model needs a forward-curve source and a scenario model for horizons of months. Both are still open decisions.
- **One risk factor.** A real portfolio needs gas, power and their correlation, which rises in a crisis.
- **The ES and 10-day results argue for explicit stress scenarios** (2022, February–March 2026) next to any VaR figure, not a single quantile.

## 7. Reproducibility

```
python eda/var_backtest.py        # needs the national_gas_prices landing files; logs to MLflow, writes eda/out/market_risk.json
pytest eda/tests/test_market_risk.py
```

The tests cover:
- the EWMA recursion and the normal VaR and ES formulae, by hand;
- that no forecast uses its own day;
- Kupiec, including zero exceptions; Christoffersen on spread-out against clustered exceptions; the traffic-light zones;
- FHS calibrated, and the normal not, on simulated fat-tailed clustered data;
- the Monte Carlo horizon matching √10 exactly when volatility is constant;
- the ES check flagging an ES that is too small.
