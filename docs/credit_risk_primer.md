# Credit-risk vocabulary, and where Pulse uses the same ideas

A working glossary for the credit-risk side of risk modelling and model validation: each idea in plain words, a
small worked example, and where this project shows the same technique. Pulse forecasts electricity, not
defaults, so the mapping is to **techniques**. The scorecard, its validation tests, VaR and the backtests carry
over directly; the credit-specific quantities (LGD, EAD, capital) don't.

---

## 1. The three risk parameters

| Term | Meaning | Example |
|---|---|---|
| **PD**, probability of default | The chance a borrower defaults within a horizon, usually 12 months | 2% |
| **LGD**, loss given default | The share of the exposure lost if they default, after recoveries: LGD = 1 − recovery rate | 45% |
| **EAD**, exposure at default | How much is owed at the moment of default | £100,000 |

**EAD for a credit card or overdraft:** EAD = drawn + **CCF** × undrawn. The credit conversion factor (CCF) is the share of the unused limit a borrower typically draws before defaulting, because people in trouble max out their cards.
> £3,000 drawn on a £10,000 limit, with a CCF of 75% → EAD = 3,000 + 0.75 × 7,000 = £8,250.

**What counts as a default?** Usually **90 days past due**, or "unlikely to pay" (bankruptcy, restructuring). A defaulted borrower who catches up has **cured**.

## 2. Expected and unexpected loss

**Expected loss (EL)** = PD × LGD × EAD.
> 2% × 45% × £100,000 = **£900**. This is a *cost of doing business*, priced into the interest rate and covered by provisions.

**Unexpected loss (UL)** is the loss above the expected one in a bad year. It's covered by **capital**, not provisions.

```
 loss distribution of a loan book
 │▇
 │▇▇▇
 │▇▇▇▇▇▇▇▁▁
 │▇▇▇▇▇▇▇▇▇▇▁▁▁▁▁▁▁▁▁▁_____________________
 └──────┬────────────────────┬──────────────► loss
       EL                99.9% quantile
        └──── UL = capital ───┘
```

That is VaR again: **credit capital is a 99.9% one-year VaR of the loan book, minus EL.** Pulse's [market-risk report](market_risk_report.md) builds VaR and ES for a gas position. The idea is the same; only the risk factor and the horizon differ.

## 3. Regulatory capital: the Basel IRB formula

Under the internal-ratings-based (IRB) approach, banks plug their own PD, LGD and EAD into a formula derived from the **Vasicek one-factor model**: every borrower depends on one shared "state of the economy" factor, with correlation R.

```
K = LGD × [ N( (N⁻¹(PD) + √R · N⁻¹(0.999)) / √(1 − R) ) − PD ] × maturity adjustment
RWA = 12.5 × K × EAD          (risk-weighted assets; minimum capital ≈ 8% of RWA)
```

- N⁻¹(0.999) is the 99.9% quantile: the economy's 1-in-1,000-year state.
- The first term is the PD *in that bad state*; subtracting PD leaves only the unexpected part.
- R, the asset correlation, is set by regulation: for corporates it varies from 12% to 24% depending on PD; 15% for mortgages; 4% for qualifying revolving retail exposures such as credit cards.

> A corporate loan with PD 1%, LGD 45%, EAD £1m: the formula gives R = 19.3%, and a PD in the 1-in-1,000 state of 14.0%. So K = 0.45 × (0.140 − 0.010) = 5.9% before the maturity adjustment, which is about **£59k of capital** (RWA £0.73m).
> The borrower's *expected* default rate is 1%, but the capital assumes a year in which 14% of such borrowers default.

**Standardised approach:** fixed risk weights by exposure type and external rating, for banks without approved models.

## 4. Risk-adjusted performance: RAROC

**RAROC** = (revenue − costs − expected loss) ÷ economic capital

> Interest and fees £5,000, costs £1,500, EL £900, economic capital £20,000 → RAROC = 2,600 ÷ 20,000 = **13%**.
> If the bank's hurdle rate (its cost of equity) is 12%, the loan creates value; at 15% it destroys it.

RAROC lets a bank compare a low-risk, low-margin mortgage with a high-risk, high-margin credit card on one scale. **Pulse's analogue:** Idea A's hedging strategies are compared on expected cost against risk (budget VaR), which is the same "return per unit of risk" logic, applied to cost.

## 5. Rating and scoring models

| Term | Meaning |
|---|---|
| **Application scorecard** | Scores a new applicant from the application form and credit-bureau data. Usual Gini 0.4–0.6. |
| **Behavioural scorecard** | Scores an existing customer from their account behaviour (balances, missed payments). Usually stronger, Gini 0.6–0.8. |
| **Rating model** | For corporates: financial ratios plus expert judgement → a rating grade |
| **Master scale** | One table mapping grades to PD bands across all models, so "grade C" means the same everywhere |
| **WoE and IV** | Weight of evidence per bin, ln(%bads ÷ %goods) (or the reverse); information value ranks features. Rule of thumb: < 0.02 useless, 0.02–0.1 weak, 0.1–0.3 medium, > 0.5 suspicious (check for leakage) |
| **Points and PDO** | Scores scaled so a fixed number of points (the PDO, "points to double the odds") doubles the odds |
| **Reject inference** | Approved applicants are the only ones whose outcome is seen. Reject inference corrects for the rejected ones, whose outcome is never known. |
| **Low-default portfolio** | Too few defaults to estimate PD reliably (banks, sovereigns): conservative methods and margins |

**In Pulse:** the [low-renewable scorecard](scorecard_validation_report.md) follows these steps: WoE binning, an IV screen, a logit GLM, points (PDO 20) and a master scale of grades A–F.

## 6. PD flavours: TTC against PIT

| | Through-the-cycle (TTC) | Point-in-time (PIT) |
|---|---|---|
| Reflects | A long-run average, across good and bad years | Current conditions |
| Moves in a recession | Little | A lot |
| Used for | Regulatory capital (stable, not procyclical) | IFRS 9 provisions, pricing |

> In a recession a grade-C borrower's PIT PD might rise from 2% to 5%, while their TTC PD stays near 3%.

## 7. Accounting provisions: IFRS 9 expected credit loss

| Stage | When | Provision |
|---|---|---|
| **1** | Performing | **12-month** ECL |
| **2** | **Significant increase in credit risk** (SICR), e.g. PD up sharply since origination, or the 30-days-past-due backstop | **Lifetime** ECL |
| **3** | Credit-impaired / defaulted, typically 90+ days past due | Lifetime ECL on the impaired asset |

- **ECL** = Σ over time and scenarios of PD × LGD × EAD × discount factor, **weighted by the probability of each macroeconomic scenario** (e.g. base 60%, downside 30%, upside 10%).
- **Forward-looking:** PDs are conditioned on macro forecasts such as GDP, unemployment and rates. Pulse's analogue is the scenario engine planned for Idea A, and the stress tests in the market-risk report.

## 8. Portfolio and stress concepts

| Term | Meaning |
|---|---|
| **Rating migration matrix** | The probability of moving from each grade to each other grade over a year |
| **Vintage analysis** | Default rates by origination cohort over time on book. Pulse's practice set has the SQL pattern (cohorts, window functions). |
| **Roll rates** | The share of accounts moving from one arrears bucket to the next (30 → 60 → 90 days past due) |
| **Concentration risk** | Losses bunched in one name, sector or region; the IRB formula assumes a fine-grained portfolio |
| **Downturn LGD** | LGD under recession conditions, because recoveries fall when collateral values do |
| **Stress testing (ICAAP, Bank of England scenarios)** | Revalue PD, LGD and capital under severe scenarios. Idea B in this project is a loan-book energy-shock stress test. |
| **Wrong-way risk** | Exposure rises exactly when the counterparty weakens |

## 9. Model validation: what a validator checks

| Dimension | Question | Tests | In Pulse |
|---|---|---|---|
| **Discrimination** | Does the model rank risky above safe? | AUC, **Gini** (= 2·AUC − 1), KS, CAP curve | Scorecard: Gini 0.93 out of time, bootstrap CI, by quarter |
| **Calibration** | Do predicted PDs match observed default rates? | **Binomial** and **Jeffreys** tests per grade (the ECB's preferred test), Hosmer–Lemeshow, the traffic-light approach | Scorecard: Jeffreys per grade, HL. It fails out of time, with the root cause found. |
| **Stability** | Has the population changed since development? | **PSI** (score), **CSI** (per characteristic) | Scorecard: separates coverage change from value change; the champion's PSI/KS drift monitoring |
| **Backtesting** | Did the model's risk numbers hold up in reality? | Kupiec, Christoffersen, Basel traffic light | Market-risk report; the champion's interval |
| **Benchmarking** | Does a challenger do better? | Diebold–Mariano, challenger Gini | Gradient-boosting challenger; SARIMA and SARIMAX benchmarks |
| **Conceptual soundness** | Are the method, data and assumptions fit for purpose? | Review: sign checks, monotonic WoE, leakage, data lineage | Sign/p-value pruning; monotonicity flag; the cutoff rules |
| **Ongoing monitoring** | Is it still working? | Thresholds, alerts, retraining triggers | `ml.monitoring` and the retraining gate |

**Margin of conservatism (MoC):** an add-on to PD or LGD to cover data gaps, model weaknesses and estimation uncertainty. The scorecard report's "PD floor for grade A" recommendation is an MoC.

**Regulatory frameworks:**
- **UK:** PRA **SS1/23**, model risk management principles for banks, in force since May 2024.
- **EU:** the **ECB guide to internal models**, and the EBA guidelines on PD and LGD estimation.
- **US:** **SR 11-7**.

All three expect independent validation, a model inventory, tiering by materiality, and documented limitations. The format of this project's validation reports follows that expectation.

---

## Thirty-second answers

- **"What's EL against UL?"** EL = PD × LGD × EAD, the average loss: priced in and provisioned. UL is the bad-year loss above it, covered by capital at a 99.9% confidence level.
- **"Why Gini and not accuracy?"** Defaults are rare: a model that predicts "no default" for everyone is 98% accurate and useless. Gini measures *ranking*, which is what a scorecard is for.
- **"Your model has a high Gini but fails calibration. Is it usable?"** For ranking and cut-offs, yes. For pricing, provisions or capital, no: recalibrate first, and add an MoC.
- **"PSI went red. Rebuild?"** Not yet: find out *why*. In this project's scorecard, a PSI of 0.34 came from missing data in the development sample, not a changed population. With missing values excluded it was 0.14.
- **"TTC or PIT for IFRS 9?"** PIT and forward-looking, weighted over scenarios. Capital uses TTC-style PDs.
