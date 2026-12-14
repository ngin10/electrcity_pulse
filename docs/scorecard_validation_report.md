# Scorecard validation report: low-renewable days

| | |
|---|---|
| **Model** | Logit scorecard for P(tomorrow's renewable share < 30%) |
| **Built like** | A retail-credit PD scorecard: weight-of-evidence binning → logit GLM → points → rating grades |
| **Development** | 426 days, November 2023 – December 2024 (17.1% events) |
| **Out-of-time validation** | 674 days, January 2025 – November 2026 (15.1% events) |
| **Code** | [`eda/scorecard.py`](../eda/scorecard.py) (toolkit, unit-tested), [`eda/train_scorecard.py`](../eda/train_scorecard.py) (build and validation) |
| **Evidence** | MLflow experiment `low-renewable-scorecard` (tables and charts are logged as artifacts; regenerate locally into `eda/out/scorecard/`) |
| **Conclusion** | **Strong, stable discrimination; calibration fails out of time.** Usable for ranking days; probabilities need recalibration and a floor before they are used as probabilities. |

On a low-renewable day gas sets the price, so for an energy buyer it is the expensive kind of day. Nothing in the toolkit is specific to electricity, though. With "default" in place of "low-renewable day", these are the steps and tests applied to a bank's PD scorecard. The credit-risk terms used here (PD, master scale, Jeffreys test, margin of conservatism and others) are explained in the [credit-risk primer](credit_risk_primer.md).

## 1. Summary of findings

| # | Area | Finding | Severity |
|---|---|---|---|
| 1 | Discrimination | Out-of-time Gini **0.93** (95% CI 0.90–0.95) against 0.97 in development; between 0.84 and 0.98 in every quarter | – (strength) |
| 2 | Calibration | Hosmer–Lemeshow rejects out of time (p < 0.001). The safest grade is **overconfident**: 9 events in 527 days against 0.14% predicted. Middle grades under-predict badly. | **High** |
| 3 | Stability | Score PSI 0.34 ("shifted"), but it is **driven by missing data in development**: on complete development days it is 0.14 ("watch") | Medium |
| 4 | Data | 28% of development days have no weather data (the source starts February 2024) | Medium |
| 5 | Design | One characteristic (demand forecast) has non-monotonic WoE | Low |
| 6 | Benchmark | A gradient-boosting challenger reaches Gini 0.92: complexity adds nothing to the ranking | – (supports the simple model) |

## 2. Development

**Candidates:** nine features known at the 18:00 cutoff, binned into quintiles on the development sample, with missing values in their own bin.

**Selection:**
- keep features with information value (IV) of at least 0.10;
- drop any whose WoE correlates above 0.70 with a stronger feature already kept;
- fit the GLM, and drop features with the wrong sign (higher WoE must mean riskier) or p > 0.05.

| Feature | IV | Monotonic WoE | Decision |
|---|---|---|---|
| Physical share estimate from forecasts | 5.05 | yes | **kept** |
| Wind+solar forecast | 4.34 | yes | correlated with a stronger feature |
| Forecast wind speed, 100 m | 3.29 | yes | **kept** |
| Demand forecast | 0.40 | **no** | **kept** |
| Solar radiation | 0.33 | no | dropped in the GLM |
| Share two days earlier | 0.27 | yes | dropped in the GLM |
| Temperature | 0.12 | no | dropped in the GLM |
| Share a week earlier | 0.10 | no | IV below 0.10 |
| Weekend | 0.00 | yes | IV below 0.10 |

IVs above 0.5 would be called "suspiciously strong" in credit scoring. Here they are genuine: the share estimate is close to a forecast of the target itself.

**Logit GLM on WoE (development):**

| Term | Coefficient | Std. error | p |
|---|---|---|---|
| Constant | −2.31 | 0.41 | < 0.001 |
| Share estimate | 1.07 | 0.16 | < 0.001 |
| Wind speed | 0.79 | 0.17 | < 0.001 |
| Demand forecast | 1.50 | 0.47 | 0.001 |

**Points:** PDO 20 (20 points double the odds of a normal day), with 600 points at odds of 50:1. Scores run from 377 (riskiest) to 788 (safest). The full points table is in `scorecard_points.csv`.

**Grades:**

| Grade | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Probability | < 2% | 2–5% | 5–10% | 10–20% | 20–40% | ≥ 40% |

## 3. Discrimination

| | Development | Out of time | Challenger (boosting), out of time |
|---|---|---|---|
| AUC | 0.986 | 0.963 | 0.961 |
| **Gini** | 0.973 (0.95–0.99) | **0.925 (0.90–0.95)** | 0.923 |
| KS | 0.90 | 0.82 | 0.82 |

The confidence intervals come from a 14-day block bootstrap, because neighbouring days are related.

| Quarter | 25 Q1 | 25 Q2 | 25 Q3 | 25 Q4 | 26 Q1 | 26 Q2 | 26 Q3 | 26 Q4 |
|---|---|---|---|---|---|---|---|---|
| Events | 24 | 16 | 18 | 8 | 8 | 11 | 14 | 3 |
| Gini | 0.96 | 0.91 | 0.84 | 0.97 | 0.92 | 0.89 | 0.97 | 0.98 |

![ROC](images/analysis/roc.png)

## 4. Calibration (finding 2)

**Out of time, by grade.** The binomial and Jeffreys tests are one-sided; a small p means the model under-predicts.

| Grade | Days | Events | Observed | Predicted | Binomial p | Jeffreys p |
|---|---|---|---|---|---|---|
| A | 527 | 9 | 1.7% | 0.14% | < 0.001 | < 0.001 |
| B | 2 | 1 | 50% | 3.7% | 0.07 | 0.01 |
| C | 29 | 12 | 41% | 7.7% | < 0.001 | < 0.001 |
| D | 4 | 3 | 75% | 10% | 0.004 | < 0.001 |
| E | 17 | 5 | 29% | 28% | 0.53 | 0.42 |
| F | 95 | 72 | 76% | 83% | 0.98 | 0.97 |

![Calibration by grade](images/analysis/calibration_by_grade.png)

- **In development every grade passes** (Jeffreys p ≥ 0.17), and Hosmer–Lemeshow p = 0.99. **Out of time it fails** (HL χ² = 194, p < 0.001); the Brier score doubles, from 0.033 to 0.064.
- **Root cause: quasi-separation in development.**
  - The three highest bins of both the share estimate and wind speed had *no* event days. Their WoE therefore sits at the smoothing floor (−3.6), and the GLM learned that such days are almost never low-renewable.
  - Out of time, forecast misses produce 9 such days in 527. That's rare, but 12 times the predicted rate.
- **The scale is polarised:** 92% of days land in A or F, so the middle grades are thin and the model can't calibrate them reliably.
- **Recommendations:**
  1. **A probability floor or margin of conservatism** on grade A, e.g. its out-of-time rate of 1.7%, as regulators require for low-default portfolios.
  2. **Recalibrate the intercept** (calibration in the large) on a rolling recent window.
  3. **Coarser classing,** so no bin is empty of events.

## 5. Stability (findings 3 and 4)

| | PSI / CSI | Reading |
|---|---|---|
| Score, all development days | 0.34 | shifted |
| **Score, development days with every feature present** | **0.14** | watch |
| Share estimate (CSI) | 0.03 | stable |
| Demand forecast (CSI) | 0.09 | stable |
| Wind speed (CSI), missing values as a bin | **1.81** | shifted |
| **Wind speed (CSI), values present only** | **0.06** | stable |

![Score distribution](images/analysis/score_distribution.png)

- **The wind values themselves did not shift.** Their quarterly means are 27–37 km/h in both samples. Their **coverage** did: 28% of development days have no weather, because the source starts in February 2024, against 0% out of time.
- A PSI that mixes coverage and value changes would have led to the wrong action, rebuilding on the assumption the weather changed. The toolkit reports both (`psi(..., include_missing=False)`).
- **Recommendation:** redevelop on a sample with complete weather data, or treat the missing-weather bin explicitly as a data-quality segment.

## 6. Design (finding 5)

The demand forecast's WoE across its five bins, from low to high demand, is −1.14, +0.62, −0.67, −0.05 and +0.51: it rises, falls, then rises twice. Overall, high demand is riskier, but not monotonically. A reviewer would ask for monotonic coarse classing, merging adjacent bins until WoE moves one way, or for an economic reason for the shape. The plausible explanation is that demand acts through two channels: high demand dilutes the renewable share, while cold windy days raise demand *and* wind. That is an argument for an interaction, not for a non-monotonic bin.

## 7. Reproducibility

```
python eda/train_scorecard.py     # build, validate, log to MLflow; numbers in eda/out/scorecard.json
pytest eda/tests/test_scorecard.py
```

The unit tests check WoE by hand, AUC with ties, and Hosmer–Lemeshow on calibrated and biased models. They also check that the binomial and Jeffreys tests flag under-prediction, that PSI separates coverage changes from value changes, and that the points obey the PDO definition.
