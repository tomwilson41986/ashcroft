# racing² - UK/IE 2-year-old model: first reading

*Research only. Nothing here bets, records or serves. 1 December 2026.*

**Result:** the four 2yo feature blocks carry real information. Fitted on 2yo races alone they lose to the full
Ashcroft model. Pooled into the full model, fitted on every race (A3), they price 2yo races closer to the Betfair
SP than the full model does, on every rank band. The Betfair SP still beats every arm.

Sources:
- Every number below is from the `juvenile-research.yml` run on commit `b9105e0` (30 Nov 2026).
- The jobs are `sales` 142102581981, `arm` A0 142203437981, A1 142203437919, A2 142203438022 and `compare` 142248561528.
- The ledger entries are `juvenile-arms-1130` (preregistration, then result) in `reports/research_ledger.jsonl`.

## Sales data

The lots come from the Blandford sales store, through its public read route (`GET /api/sales/dam/<dam>`;
`juvenile/sources/sale_lots.py`). The route returns every lot out of each dam of a UK/IE 2-year-old that
ran since 2015.

| | |
|---|---:|
| Dams read | 21,218 (0 failed) |
| Lots | 178,466 |
| Sold / RNA / withdrawn | 120,642 / 26,515 / 30,260 |
| Yearling / HIT / foal / breeding / breeze-up lots | 75,869 / 41,533 / 25,159 / 22,709 / 13,196 |
| Sale years | 2014-2026 |
| Duplicate lots | 0 |

A lot is matched to a runner by its dam, sire and foaling year (`juvenile/match.py`). A lot counts in a
race only once it was public: from the month after the sale's latest month (`juvenile/calendar.py`,
each month cited in `juvenile/sale_calendar.csv`).

| | |
|---|---:|
| 2yo runner rows (28 Mar 2015 - 28 Nov 2026) | 150,089 |
| With a lot public before the race | 105,081 (70.0%) |
| Lot rows held back as not yet public | 67,494 |
| Ambiguous matches dropped | 0 |
| Null dam or sire | 0 |

From 2016 to 2026, 70-78% of rows match each year. 2015 is 10% (1,288 of 12,555), because the store's
lots start in 2014.

## The arms

The arms use the full Ashcroft feature matrix, with the quick recipe and quarterly walk-forward folds.
They are scored from 1 Mar 2022 to 1 Apr 2026, on 49,307 runners in 5,428 2yo races; the locked holdout
was not read. The error is |log(predicted / BFSP)|, with 90% race-bootstrap intervals.

- **A0** - the full model, fitted on every race.
- **A1** - the same features, fitted on 2yo races only.
- **A2** - A1 plus the four 2yo blocks: sales (`js_`), trainer 2yo record (`jt_`), course debut record (`jk_`) and race kind (`jr_`).

| | Error | Change in error | Brier skill change | Concordance change | Preregistered verdict |
|---|---:|---:|---:|---:|---|
| A1 vs A0 | 0.5167 → 0.5474 | +0.0307 (+0.0282 to +0.0329) | -0.0063 (-0.0087 to -0.0039) | -0.0038 (-0.0067 to -0.0010) | Fail |
| A2 vs A0 | 0.5167 → 0.5255 | +0.0089 (+0.0060 to +0.0114) | -0.0013 (-0.0041 to +0.0015) | -0.0001 (-0.0032 to +0.0030) | Fail |
| A2 vs A1 | 0.5474 → 0.5255 | -0.0218 (-0.0241 to -0.0193) | +0.0050 (+0.0024 to +0.0076) | +0.0037 (+0.0008 to +0.0064) | Pass |

- **What the blocks add.** Adding them to the 2yo-only fit cut the error by 4%, and the error fell in every rank band.
- **What the 2yo-only fit loses.** Fitting on 2yo races alone gives up more than the blocks win back.
- **The market.** A0's Brier skill against the market is -0.0548, so the SP is still the better forecast.
- **Top pick at flat stakes.** A0 -3.18%, A1 -5.58%, A2 -2.52% on 5,428 bets; every interval spans zero. This is reported, not decisive.

## The pooled arm (A3): pass

A3 is the full model fitted on every race, with the four 2yo blocks added. On the same 49,307 runners and 5,428 races, it prices 2yo races closer to the BSP than the full model alone. The test was preregistered as `juvenile-a3-1130`.

Source: run 46591194600 on commit `fe055334`, jobs `arm` A3 142491782977, A0 142491780429 (re-run once after its runner was lost) and `compare` 142523394207.

| | Error | Change in error | Brier skill change | Concordance change | Verdict |
|---|---:|---:|---:|---:|---|
| A3 vs A0 | 0.5167 → 0.4980 | -0.0186 (-0.0208 to -0.0166) | +0.0033 (+0.0009 to +0.0057) | +0.0039 (+0.0014 to +0.0066) | Pass |

- **Every rank band improves.** Rank 1 -0.0093, rank 2 -0.0120, rank 3 -0.0142, ranks 8 and over -0.0217, all with intervals below zero.
- **The market still prices 2yo races better.** A3's Brier skill against the market is -0.0515.
- **Top pick at flat stakes: no edge either way.** A0 returns -3.18% (-7.07 to +1.01) and A3 -3.41% (-7.01 to +0.57).
- **Not yet confirmed.** This pass is on the quick recipe, so it needs confirming on the served recipe before anything else is built on it.

## How the 2yo model does: ranks, debutants, staking, back-to-lay

Source:
- `juvenile-report.yml` run 46616839263, job 142536035528 (attempt 3), artifact `juvenile-report`.
- Predictions: A3 from research run 46591194600.
- Sample: 49,307 runners in 5,428 races, 26 Mar 2022 - 28 Mar 2026. Betfair prices are joined for 49,217.
- Returns are at the Betfair SP after 2% commission.
- The test was registered as `juvenile-report-1201` and amended before attempt 3. No strategy passes: the deflated Sharpe is 0.0 for all 728, with every one counted.

By the model's rank in the race:

| Rank | Win % | Place % | A/E vs BSP | Level ROI | To-win £100 ROI | Morning CLV |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 34.8 | 70.9 | 0.996 | -1.46% | -0.77% | +2.13% |
| 2 | 20.8 | 57.9 | 1.005 | -0.93% | -1.23% | +1.21% |
| 3 | 13.8 | 47.4 | 0.987 | -5.23% | -3.06% | +0.83% |
| 4 | 9.9 | 37.6 | 0.963 | -8.00% | -5.20% | -0.67% |
| 5-7 | 6.1 | 24.4 | 1.038 | -5.75% | +1.61% | -6.70% |
| 8+ | 2.1 | 9.3 | 1.035 | -6.91% | +0.68% | -29.44% |

Debutants (14,787 runners):
- **Overall:** A/E 0.998, level ROI -7.64%, to-win ROI -2.61%.
- **The model's top-rated debutant** (671 bets): wins 31.6%, level ROI -0.31% (-11.11 to +10.99).
- **By sale history:**
  - sold: A/E 0.991, ROI -1.08%;
  - never offered (homebred or private): A/E 1.018, ROI -20.09%;
  - bought back: A/E 0.972, ROI -24.49%.

Staking to win a set amount, against level stakes:
- **Model's top pick:** to win £100 -0.77% (-3.27 to +1.71), level -1.46% (-5.11 to +2.16).
- **Every runner:** to win £100 -0.03%, level -4.31%.

Morning price traded out at the SP (backed at the morning weighted price, taken 2% worse, and laid at the SP):

| Selection | Bets | ROI (90% interval) |
|---|---:|---:|
| Model price ≥20% shorter than the morning price | 15,040 | +8.67% (+7.64 to +9.70) |
| Model price ≥10% shorter | 18,268 | +6.66% (+5.78 to +7.54) |
| Model's top pick | 5,417 | +1.92% (+1.34 to +2.50) |
| Every runner | 48,200 | -7.77% (-8.23 to -7.30) |

- This is the strongest reading. It is still descriptive.
- The model reads no price from the race itself: its only market inputs, the `fw_mkt_` features, are earlier races' prices.
- The fills assume the morning volume could take the stake.
- It needs its own registered test, with a capacity cap and a fresh window, before anything trades on it.

Back-to-lay (back at the SP, a resting lay below it in running, unfilled bets run to the result) loses for every selection and target:

| Selection | Lay 2 ticks under | Lay 20% under | Lay 50% under |
|---|---:|---:|---:|
| Model's top pick | -16.92% (fill 80.8%) | -22.33% (60.6%) | -17.91% (30.5%) |
| Every runner | -27.81% (67.8%) | -30.63% (54.3%) | -34.01% (31.2%) |

- **The data supports this reading.**
  - In-play lows are missing for 0.18% of runners.
  - Winners fill at 2, 4 and 8 ticks under 99.4-99.6% of the time.
  - At 50% and 65% under, winners fill less often, because for short-priced horses the target sits at the ladder's floor and cannot fill.
- **Attempt 2 is withdrawn.** It closed unfilled lays at the SP, which requires knowing before the off that the lay will not fill. That variant showed a false +24% even on every runner.

## Stud fee at conception and the homebred value (A4): within noise

Arm A4 is A3 plus two blocks:
- `juv_studfee`: the sire's fee in the covering year, from the Blandford workbook and the stallion roster.
- `juv_value`: whether the horse sold, was bought back or never went through a ring, plus an estimated yearling value for every runner.

A4 was compared with A3 on the same 49,307 runners. The test was preregistered as `juvenile-a4-1201`.

Source: run on commit `b852c20d`, jobs `arm` A3 142527744625, A4 142527744572 and `compare` 142564165100.

| | Error | Change in error | Brier skill change | Concordance change | Verdict |
|---|---:|---:|---:|---:|---|
| A4 vs A3 | 0.4989 → 0.4964 | -0.0025 (-0.0045 to -0.0005) | +0.0018 (-0.0004 to +0.0038) | +0.0003 (-0.0020 to +0.0027) | Pass, at the noise bar |

- **The test passes, but the gain may be noise.**
  - The gain matches the quick recipe's noise bar of about 0.0025.
  - Every rank band's interval includes zero: rank 1 +0.0002, rank 2 -0.0017, rank 3 -0.0035, ranks 8 and over -0.0010.
  - A3 alone moved by 0.0009 between two runs a day apart.
- **Verdict:** stud fees and the homebred value add little, perhaps nothing. They count only once the served recipe confirms them.
- **The value estimate on its own** (sales job 142524246987):
  - It prices sold yearlings with a median absolute log error of 0.69-0.80 per season.
  - Using only the sire's median price gives 0.70-0.80, so it is better in 7 of 10 seasons, mostly narrowly.
- **Coverage:**
  - 36,811 of 44,055 runner keys have an estimate.
  - Fees cover 2,008 sire-years for 948 sires.
  - 15 sire-years where the roster and the workbook disagree by over 25% are listed in the summary, for checking.

## Not yet in

- **Breeze-up times** (the yearlingsales benchmark sheet): this needs a read token for that repository.
- **Exact sale dates:** no source holds them historically, so "days since sale" is a lower bound.
- **Timeform timefigures and FindHorses foaling dates.** The daily scraper's bucket is readable with the repository's keys; it was probed on this run.
- **A pooled fit with 2yo rows up-weighted.** It needs a sample-weight option in `evaluate_oos.py`. The unweighted pool (A3) runs first.
