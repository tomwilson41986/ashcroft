# racing² - UK/IE 2-year-old model: first reading

*Research only. Nothing here bets, records or serves. 1 December 2026.*

**Result:** the four 2yo feature blocks carry real information. Fitted on 2yo races alone they lose to the full model, but pooled into the full model (A3) they price 2yo races closer to the BSP than it does, on every rank band. The market still prices them best. Below, the first reading (a model fitted on 2yo races alone prices
them worse than the full Ashcroft model. The full model still prices 2yo races best, and the Betfair SP
still beats every arm. The next test (A3, preregistered as `juvenile-a3-1130`) adds the blocks to the
full model.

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

## Not yet in

- **Breeze-up times** (the yearlingsales benchmark sheet): this needs a read token for that repository.
- **Exact sale dates:** no source holds them historically, so "days since sale" is a lower bound.
- **Timeform timefigures and FindHorses foaling dates.** The daily scraper's bucket is readable with the repository's keys; it was probed on this run.
- **A pooled fit with 2yo rows up-weighted.** It needs a sample-weight option in `evaluate_oos.py`. The unweighted pool (A3) runs first.
