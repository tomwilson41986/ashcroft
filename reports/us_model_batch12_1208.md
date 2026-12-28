# US model batch 1 and 2 - 8 December 2026

Eight blocks now sit in `us/feature_cache.py` BLOCKS on one branch, `claude/us-model-batch12-1208`: usdata, form,
connections, intent, class, speed, pedigree and fresh_post, 78 columns in all. Every block passes its scramble leak
check on fixtures in one test (`tests/test_us_blocks_batch12.py`) and on real proxy rows locally. None has been read
against a Betfair price or result. The batch read is registered as `us-blocks-batch2-1208` in
`reports/research_ledger.jsonl` and runs once, after `us-starters.yml` has built and exported the blocks on the real
starter table in S3.

The owner, 8 Dec 2026: "Full set of blocks and ensemble models for the US? We want a full automated quantitative
betting model for US Racing." then "start batch 1 and 2, use a workflow". Plan: `reports/us_model_review_1207.md`
section 3 (block table) and section 4 (validation).

## What was merged

| Branch | Commit | Block | Prefix | Columns | Sources |
|---|---|---|---|---:|---|
| claude/us-model-spine-1208 | dc7d7ba | usdata (spine adapter of us/blocks_usdata.py) | ud_ | 10 | usdata |
| claude/us-model-block-form-1208 | a41eab6 | form | fw_ | 10 | usdata |
| claude/us-model-block-connections-1208 | 72713ce | connections | cn_ | 10 | usdata |
| claude/us-model-block-intent-1208 | bf6ef4c | intent | it_ | 10 | usdata, hrn_history |
| claude/us-model-block-class-1208 | e91216a | class | cl_ | 10 | usdata, hrn_history |
| claude/us-model-block-speed-1208 | 5e42e4b | speed | sp_ | 10 | hrn_lastfig, cramer |
| claude/us-model-block-pedigree-1208 | 98a6a45 | pedigree | pd_ | 8 | usdata |
| claude/us-model-block-fresh_post-1208 | 21fe89f | fresh_post | fp_ | 10 | usdata, drf, hrn_post_bias |

Every block finished. The only conflicts were the BLOCKS registry and the SOURCES table in `us/feature_cache.py`;
both keep every entry.

Added on this branch:

- `us/feature_cache.py --export <prefix>` writes each block's columns of the matrix (one row a starter with a BSP,
  keyed market_id, selection_id) to `<prefix>/<block>.parquet`, with `<prefix>/manifest.json` (cache keys, rows,
  non-null counts, leak checks). Cache keys move with code and data; a registered read needs fixed paths. It refuses
  to write when any leak check or the duplicate check fails.
- `us-starters.yml` now builds all eight blocks by default, passes every source they read, runs every block test and
  exports to `us/blocks/batch12_1208`. fresh_post needs the DRF checkout; the step fails with "no data found" if it
  is missing, so the block is never built on a missing source.
- `tests/test_us_blocks_batch12.py`: the registry, every block's leak check in one test, the export, and the
  workflow's sources.

## What each block holds

Every column is built from rows dated strictly before the race's meeting_date, so each is available from the start
of race day. Same-day inputs are the starter table's pre_off columns only (`us/starters.py` COLUMN_SPEC: the HRN
card and DRF condition book).

| Block | What it holds | Today's inputs (pre_off) | Earlier rows read |
|---|---|---|---|
| usdata | runs, wins, shrunk win rate, days since run, debut, last-3 odds chance, purse change, trainer, jockey and sire A-E | none | US_Data to 2026-07-16 |
| form | win, place, normalised finish and A-E over last run, last 3/5, weighted 5 and career | usdata_horse_id | US_Data to 2026-07-16, then the starter table's Betfair rows |
| connections | trainer, jockey, owner, pair and trainer-at-track A-E over 30 and 365 days; trainer and jockey change | hrn_trainer, hrn_jockey | US_Data, Betfair starter rows |
| intent | layoff, second-up, class drop, surface switch, trainer change, debut, short turn; trainer A-E with those angles | hrn_trainer, hrn_surface, claim and purse (HRN, else DRF) | US_Data, HRN history, starter rows |
| class | purse, claim price and race family against the last run and last 3; record at this level; rivals' win rate | purse, claim, race class (HRN, else DRF, else Betfair) | US_Data, HRN history, starter rows |
| speed | HRN next-card speed figures (last, best 3, mean 4, in-race z), Cramer PSR and its rank | none | hrn_lastfig by known_date, Cramer by the date we first held the file |
| pedigree | sire A-E overall, on debut and at the distance band; dam win rate and A-E; age | distance_m, hrn_sire for a debut | US_Data |
| fresh_post | days since run against its own rhythm, runs in 60 and 120 days, post and its rank, field listed, HRN post bias | hrn_pp else cloth, distance, surface | US_Data, DRF, HRN post-bias reports |

## Coverage and leak checks on real rows

The Betfair starter table is in S3, which returns 403 from here. So every local run used stand-in starter rows built
from real data with no BSP: DRF results (`drf_results.sqlite`, 78,181 starters, 2026-06-14 to 2026-09-14), a 5%
sample of US_Data clean (seed 1208, 164,052 rows; the full file is 3,281,039 rows, 2014-12-31 to 2026-07-16) or HRN
cards. The figures are from each block branch's own run (script and `real_run.json` in that branch's scratchpad
folder, named in its report).

Share of rows with a value:

| Block | Stand-in | Coverage |
|---|---|---|
| usdata | DRF to 2026-07-17 (28,597 rows) | same-day US_Data match 20,817 of 27,499 = 75.7% |
| form | DRF on or before 2026-07-16 (27,499) | win_w5 0.733, plc_car 0.687, nfp_l1 0.244, ae_car 0.732 |
| form | US_Data sample 2016-2025 | win_w5 0.89-0.91; nfp_l1 0.60-0.73 to 2017, 0.085-0.26 from 2019 |
| connections | US_Data 1st and 15th of each month (223,626) | cn_tr_ae30 0.884-0.932 a year 2016-2025, 0.779 in 2015 |
| connections | DRF by month | cn_tr_ae30 Jun 0.767, Jul 0.833, Aug 0.359, Sep 0 |
| intent | DRF on or before 2026-07-16 | layoff 0.985, class_drop 0.801, trainer_change 0.638, ae_sum 0.757 |
| intent | US_Data sample 2016-2025 | layoff 0.991-1.0, class_drop and trainer_change 0.90-0.93, surface_switch 0 |
| class | DRF on or before 2026-07-16 | cl_purse 0.9997, cl_purse_last 0.816, cl_claim 0.571, cl_ae_up 0.731 |
| speed | HRN cards 18 Nov - 7 Dec 2026 (17,342) | sp_last 0.12% (20 rows), Cramer columns 0% |
| pedigree | US_Data sample 2016-2025 | sire and dam columns 90.8-93.0% a year |
| pedigree | DRF on or before 2026-07-16 | sire and dam 79.6%, pd_age 78.7% |
| fresh_post | DRF (78,181) | fp_days 0.877, fp_runs60 1.0, post and post bias 0 |
| fresh_post | HRN cards (16,904) | fp_post 0.996, fp_pb_win 0.135, freshness 0 |

Leak checks (`us.feature_cache.leak_check`: the day's results, every later starter and every source row on or after
the day scrambled; the day's features must not move). All pass:

| Block | Day | Rows on the day | Moved on the day | Later rows moved |
|---|---|---:|---:|---|
| usdata | 2026-06-20 | 1,498 | 0 | 15,961 of 18,347 |
| usdata | 2026-07-04 | 1,297 | 0 | 7,560 of 8,482 |
| form | 2026-07-12 | 1,050 | 0 | 30,591 of 42,172 |
| form | 2026-07-15 | 431 | 0 | 29,870 of 41,273 |
| connections | 2026-06-20 | 1,498 | 0 | 52,097 of 58,126 |
| connections | 2026-07-04 | 1,297 | 0 | 42,293 of 48,262 |
| intent | 2026-07-04 | 1,297 | 0 | 45,118 of 48,078 |
| intent | 2026-08-15 | 1,344 | 0 | 18,539 of 19,900 |
| class | 2026-07-04 | 1,297 | 0 | 47,846 of 47,846 |
| class | 2026-08-15 | 1,344 | 0 | 19,865 of 19,865 |
| speed | 2026-11-28 | 1,476 | 0 | 241 of 5,561 |
| speed | 2026-12-03 | 781 | 0 | 181 of 3,054 |
| pedigree | 2026-06-20 | 1,498 | 0 | 52,084 of 58,216 |
| pedigree | 2026-07-04 | 1,297 | 0 | 42,323 of 48,214 |
| pedigree | 2019-06-15 | 80 | 0 | 69,801 of 70,341 |
| pedigree | 2024-03-09 | 56 | 0 | 20,404 of 20,722 |
| fresh_post | 2026-07-10 | 1,265 | 0 | 43,871 of 44,227 |
| fresh_post | 2026-08-20 | 883 | 0 | 17,165 of 17,335 |
| fresh_post | 2026-12-03 | 763 | 0 | 3,012 of 3,012 |
| fresh_post | 2026-12-05 | 1,509 | 0 | 923 of 923 |

On this branch, `python -m pytest tests/ -q -k "us_ or workflow_guards or desk" --continue-on-collection-errors`
gives 651 passed, 5 skipped; `tests/test_us_blocks_batch12.py` runs all eight leak checks on fixtures (2016-03-02
and 2016-03-03).

## The registered read

`us-blocks-batch2-1208` (preregistration, n_rules 16): the eight blocks beside M0 through `us/block_batch.py`,
monthly expanding folds with a 1-day purge, test months 2024-07 to 2026-06, 400 rounds, lockbox from 2026-12-08,
noise and shuffled-date placebos for every block. Holm runs across all 16 M-model and Benter reads at 0.05 one-sided
(first bar 0.003125); the batch is void if any placebo clears that bar.

It supersedes `us-usdata-block-1208`. usdata is read in this batch, so that line is not read on its own and its two
hypotheses are counted once, here.

The harness reproduction `us-harness-1208` passed on run 48094184251 (workflow_dispatch, 8 Dec 2026, job reproduce
success). Its artifact `us_harness_reproduce.json` gives pooled MAE 0.723549 and weighted 0.567077 on 1,467,669
runners, 2018-01-01 to 2026-11-30, every check true. No result line for it is in the ledger yet.

A pass is a better forecast or a column beside the price. It is not a betting rule: any rule still needs
`us/gate.py`'s deflated Sharpe of at least 0.95 with every US trial counted.

## How to run it

1. Dispatch `us-starters.yml` with its defaults (blocks `usdata,form,connections,intent,class,speed,pedigree,fresh_post`,
   export `us/blocks/batch12_1208`). It builds `sources/us/starters.parquet` and its census, every block through the
   cache, each block's leak check on 2025-03-14, 2025-09-12 and 2026-06-12, and the fixed copies the read names.
   Check the census and `us_feature_matrix_report.json` (coverage by block, join rates, leak checks) before step 2.
2. Run `python -m us.block_batch --batch --read-tag us-blocks-batch2-1208` once, from a workflow_dispatch (first
   attempt; `us.benter.read_guard`). It reads the spec from the ledger line, not the command line.
3. Rerun `python -m us.block_batch --power` with `--tests 16` before step 2 to count the races the read needs.

## Unverified

- No block has run on the real Betfair starter table: S3 returns 403 here. Coverage, join rates, run time and memory
  on about 2.3m rows come from the `us-starters.yml` run.
- `us-harness.yml` only offers `--reproduce`. It has no input for `--batch --read-tag`, so step 2 needs a dispatch path
  added to it (or a new dispatch-only workflow) before the read can run on Actions.
- US_Data ends 2026-07-16 and DRF ends 2026-09-14. Test months to 2026-06 are inside US_Data; the last weeks of
  DRF-based freshness and the Betfair-only windows after mid-July are tested on fixtures only.
- speed and fresh_post's post-bias columns are close to empty in every test month: HRN figures start 18 Nov 2026,
  Cramer stamps are all 3 Dec 2026, post-bias reports start 29 Nov 2026. Their reads will sit near their placebos.
- The export is keyed by the starter table, which keeps thoroughbred markets only (`us/breed.py`) and canonical track
  names. Harness rows outside it get NaN block columns. The share is not measured.
- Name joins: US_Data may date a race a day early (44 of 78,181 DRF rows matched only on the day before); dam names
  are not unique; HRN figures join on name alone; person_key does not match initials to full names.
- Constants (shrinkage weights, half-lives, thresholds) were set by hand in each block and not tuned.
- HRN cards from the evening backfill (`hrn_card_from = evening`) are treated as pre_off; a late rider change on them
  is a mild same-day leak for connections and intent.
