# The Tom US Model and p_combo - 9 December 2026

We have built the Tom US Model (`us/tom_model.py`), the third model p_combo (Tom + HRN + Cramer) and the three-way
comparison with the HRN + Cramer model (`us/compare_hrn_cramer_tom.py`). Two reads are registered in
`reports/research_ledger.jsonl`: `us-tom-model-1209` (the walk-forward against M0) and `us-compare-hc-tom-1209` (the
three-way comparison, read once at 1,600 joined races). Nothing has been fitted on the real starter table yet: S3
returns 403 here, so the fit runs on GitHub Actions from `us-tom-model.yml`, dispatched by hand.

The owner, 9 Dec 2026: "Lets have a HRN + Cramer Model. Then compare with a 'Tom US Model' using all of our historic
data and our Ashcroft Modelling techniques." then "Add a third model - HRN, Cramer + Ashcroft".

## The design and what matches the UK model

| Stage | US code | UK technique, by import | Fitted on |
|---|---|---|---|
| Members, market-blind | `lgb_logit`: LightGBM on the logit of the BSP chance | `au.model.PARAMS` (M0's recipe, from the UK BFSP target) | every row before the fold, less the 1-day purge |
| | `lgb_xent`: LightGBM on the within-race cross-entropy against the BSP book | `model.bfsp_model.race_xent_objective`, `RaceIndex`, `DEFAULT_PARAMS` | as above |
| | `lgb_win`: LightGBM binary on the winner | `model.probability_model.FundamentalModel.DEFAULT_PARAMS` | as above |
| Ensemble | log-linear pool, simplex weights, race cross-entropy against the BSP chance | the UK blend's log-linear form (`model/benter_blend.py`) | earlier folds' out-of-sample rows only |
| Calibration | isotonic on the winner, renormalised within the race: p_tom_blind | `model.calibration.IsotonicCalibrator` | earlier folds only |
| Benter stage | conditional logit of the winner on log p_tom_blind and log p_market: p_tom | `us.benter.fit` (the US form of `model/benter_blend.py`) | earlier folds only |
| p_combo | conditional logit on log p_tom_blind and log p_hc, ridge towards (1, 0); p_combo_mkt adds log p_market, ridge towards (0, 0, 1) | as above, penalised | 2026-12-05 to 2026-12-07, races with both inputs |
| Judged on | MAE of log chance against the BSP (pooled, weighted), winners' log loss, Benter gain beside the BSP | `model/evaluator.py`'s measures; `au.model._race_boot` | scored folds |
| Betting | none | `us/gate.py`, deflated Sharpe with every US trial counted | - |

Features are M0's (`us.leakcheck.build`, 58 columns on the stand-in run below) plus the chosen blocks' columns from the
export `us/blocks/batch12_1208/<block>.parquet`. XGBoost is not in `requirements.txt`, which is pinned on purpose
(the owner, 21 Nov 2026), so there is no XGBoost member.

The block list is config. By default it is the blocks with a passing read in `us-blocks-batch2-1208`'s result line.
That read has not run, so a run today falls back to every block in the export's manifest, and the report says so
under `blocks.rule`. A void batch gives no blocks.

The market for p_tom is the BSP in research. MORNINGWAP is refused in code: ledger `us-morningwap-check-1202` found it
comes from the next day's file. For a forward day, p_tom needs a pre-off price passed in by the caller. Without one,
p_tom is left empty and p_tom_blind is the forward price.

## What each stage is fitted on

| Item | Rows |
|---|---|
| Folds | six-month test windows from 2024-01 to 2026-12-07; the first (2024-01..06) is a warm-up fold, not scored |
| Members and M0 baseline | every starter row with a BSP dated before the fold, less the 1-day purge (`us/folds.py`) |
| Weights, calibrator, Benter stage | the out-of-sample rows of earlier folds only; the warm-up fold has equal weights and no stage |
| Frozen members | every row dated up to and including 2026-12-07 |
| Frozen weights, calibrator, Benter stage | every walk-forward out-of-sample row (all dated before 2026-12-08) |
| Frozen combo stage | races from 2026-12-05 (`us.panel.FORWARD_FROM`) to 2026-12-07 with p_tom_blind, p_hc and a Cramer file |
| Forward prices | each day from 2026-12-09: the day's pre-off starter columns, every earlier row as history, block sources cut before the day |

`us.folds.lockbox_guard` runs on the fit rows, the stage rows and the combo rows. Any row dated 2026-12-08 or later
raises. A race with no HRN, or no Cramer file, takes p_tom_blind as p_combo and is flagged `combo_fallback`.

## The comparison (us-compare-hc-tom-1209)

The common sample is US races from 2026-12-09 that are in the forward panel (Power Picks stamped before first post),
have a Cramer file held, have p_hc joined to every runner by `us/panel.py`'s name rules and p_tom_blind on every
runner, and have a BSP on every runner left once non-runners are dropped, with one winner.

The primary read is the winners' log loss a race, using a paired race bootstrap with a 90% interval and Holm across
two pairs at 0.10 two-sided:

- combo_vs_tom: does HRN + Cramer add to Ashcroft?
- tom_vs_hc.

The secondary reads are descriptive:

- each model's Benter gain beside the BSP, fitted on the earlier half of the dates and scored on the later half;
- top-pick win rate;
- level GBP1 at the BSP on the top pick and on p x BSP > 1.10, settled on market net at `us.config.COMMISSION_US`.

A separate secondary read covers races with no Cramer file: p_tom_blind against the HRN-only p_hc.

N is 1,600 joined races. I sized it from US_Data (`python -m us.compare_hrn_cramer_tom --power <clean.parquet>`, output `reports/us_tom_model_1209/power.json`).
On 33,370 races from 2023-01-01, two market-blind forecasts' paired winners' log loss differs with an sd of 0.5152
(last-3 mean chance against last run) and 0.6956 (last-3 mean chance against the race's odds chance). Taking 0.6956,
a 0.050-nat difference at Holm's first bar (0.05 two-sided) with 80% power needs 1,520 races, and I fixed N at 1,600.

| Qualifying races a night | Read due about |
|---:|---|
| 30 | 2027-01-31 |
| 65 | 2027-01-02 |
| 100 | 2026-12-24 |

The 30-100 range is the planning figure given on 9 Dec 2026, not a measured rate: Cramer files arrive by hand. The
result line's format is in the registration and in `result_line()`.

## Local checks

On fixtures, `tests/test_us_tom_model.py` has 17 tests. They cover:

- the stages see earlier folds only (a spy on the weight and Benter fits);
- the lockbox guard in the walk-forward, the frozen fit, the stage rows and the combo stage;
- predict's scramble test: the day's post-off columns and every later row scrambled, a fifth removed, and the day's
  prices do not move, with the usdata and pedigree blocks on the batch 1-2 fixtures;
- p_combo sums to one a race and falls back without HRN or Cramer;
- the comparison maths, the join, the sample, settlement and the power figures;
- the workflow guards.

The real stand-in run used US_Data clean (166,595 runners in 21,282 races, a fixed quarter of the races from
2023-01-01 to 2026-07-15; script `reports/us_tom_model_1209/standin.py`, report `reports/us_tom_model_1209/standin_run.json`).
The tote odds chance stood in for the BSP, so these figures say the pipeline runs on real rows and nothing about the
BSP:

- Settings: no blocks, 100 rounds, folds from 2025-01.
- Scored: 3,223 races from 2025-07-01 to 2026-07-15.
- Weighted error: p_tom_blind 0.65697 against M0 0.65898 (paired -0.002005, 90% -0.003092 to -0.000972).
- Winners' log loss: p_tom_blind 1.98715 against M0 1.9879 (difference -0.000745, 90% -0.002888 to +0.001422).
- Ensemble weights at the frozen fit: lgb_logit 0.293, lgb_xent 0.707, lgb_win 0.000.
- The combo stage was not fitted: no data found for p_hc here (`us/hrn_cramer_model.py` is not on the base branch).

## What still needs the Actions run

1. `us-starters.yml` run 48265935962 has to finish exporting the blocks (fresh_post is missing its DRF token).
2. Dispatch `us-tom-model.yml` once (inputs `hc: module`, `forward_to` blank). It fits from S3 and writes the scores
   against M0, the frozen model and the forward prices to `sources/us/tom_model/1209/`. Its read guard refuses a re-run.
3. p_combo needs `us/hrn_cramer_model.py` (ledger `us-hrn-cramer-model-1209`) on the branch the workflow runs from. I
   coded against its stated interface (`predict(day)` giving date, track, race, program, horse, p_hc, has_psr), which
   I have not seen run.
4. The comparison is read with `python -m us.compare_hrn_cramer_tom --read` once `--count` shows 1,600 qualifying
   races. No workflow is built for it yet.

## Unverified

- Run time on about 2.3m starter rows: four fits a fold over six folds plus three frozen fits. The job's limit is 355
  minutes.
- The forward days rebuild every chosen block over the whole history each day. Memory and time are not measured.
- M0 here is refitted on the thoroughbred starter rows, so it will not equal the ledger's 0.7235 (every breed, yearly
  folds).
- In the forward days, the field counts every listed runner, while in the fit it counts runners with a BSP.
- The combo window (2026-12-05 to 07) is three nights. The ridge of 50 races keeps p_combo close to p_tom_blind unless
  the data move it.
- The sd behind N is from tote-odds proxies on US_Data, not from p_hc and p_tom_blind themselves.
