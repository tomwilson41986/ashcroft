<!-- racing² - 2yo model (UK/IE): design and plan. Owner's brief 30 Nov 2026; research only. -->
# 2yo Model (UK/IE) - design and plan (research only)

## Context
The owner wants a betting model for UK/IE two-year-old races only. It uses the full Ashcroft feature matrix, then adds what drives juvenile form and what the main model does poorly:
- sales: price, vendor, sale, days since the sale;
- 2yo trainer patterns: first time out (FTO), improvement between runs, target races and tracks, jockey bookings;
- tracks where debutants can or cannot win.

The first deliverable is research only: a 2yo sub-model, a walk-forward test against the full model on 2yo races, and a report. No trader, no workflow that bets, nothing in the live jobs.

### What exists already
- **Sales in Ashcroft.** `data/external/timeform_sales.csv.gz` holds prices only: no vendor, sale or date, and nothing for 2024+ foals. Its block `model/blocks/sales.py` was cancelled for look-ahead (iteration 107).
- **The real sales DB.** It is in the Blandford backend (`Abiqb93/HorseRacesBackend`), MySQL table `sale_lots` (`sales/store.mjs`):
  - columns: company, sale_key/sale_name/sale_tier, region, year, sale_month, sale_type (foal/yearling/2yo/hit/breeding), lot, sire, dam, foaling_year, vendor, buyer, status (sold/rna/...), price_gbp;
  - the EU seed alone is about 70k lots for 2015-2025 (`sales/seed-manifest.json`);
  - runner matching is dam + sire + foaling year (`sales/runners.mjs runnerSales`).
- **Fields in `race_results` that support that match** (`scraper.py:140`): `stallion`, `dam`, `horse_age` (so foaled = race year - 2), `race_restrictions_age`, `race_name`, `race_type`, `career_runs`, `trainer`, `jockey_name`, `track`, `bfsp`.
- **Reusable 2yo and debut pieces:**
  - `connections.first_time_out`, `trainer_fto_apt`, `trainer_age_apt`;
  - blocks `debut.py`, `debut_market.py`, `exposure.py`, `improvement.py`, `sire_apt.py` (`sire_2yo_apt`), `sire_season.py`, `pedigree_bayes.py`, `dam_line.py`;
  - leak-safe helpers `model/lagsafe.py`, `race_shape.asof_decayed_mean`, `connections.prior_stats`/`shrink`.
- **Pipeline:**
  - `evaluate_oos.walk_forward_predict(..., train_code=...)` already restricts training rows while pricing all validation rows. A 2yo filter slots in the same way.
  - Feature cache: `model/feature_cache.py`.
  - Drop-in blocks: `model/blocks/` (adding a block never rebuilds the cache and is not served unless a model reads it).
  - Scoring: `scripts/compare_oos_runs.py` (`paired`, `skill`, `concordance`, `by_code`, `decide`).
  - Ledger: `reports/research_ledger.jsonl`, `research/overfit.py`.

## Data sources: every repo assessed (30 Nov 2026)
| Repo | Verdict | What it gives the 2yo model |
|---|---|---|
| Abiqb93/HorseRacesBackend + horses-website-deployed | **USE: core sales** | `sale_lots`: price_gbp, vendor, buyer, sale_key/tier, status (RNA). <br>EU yearling seed: `data/sales/seed/eu-master-*.ndjson.gz`, 70,771 rows 2015-2025, year only. <br>Live scrapers add foal, breeze-up and HIT lots with a month. <br>Matcher: `sales/runners.mjs` (dam+sire+foaled). <br>Sire juvenile history: `data/foals/history/juvenile-2014..2026.json` (rebuild as-of). |
| tomwilson41986/yearlingsales | **USE: breeze-ups, vendor method** | `data/breezeups/breeze_benchmark_sheet.csv`: 11,650 rows 2015-2026; times, strides, consignor, yearling and 2yo price. <br>`config/sire_breeze.csv`, `config/first_season_sires.json`, `config/precocity.csv`. <br>The vendor rating method; the file itself leaks, so recompute it as-of. |
| tomwilson41986/racing-speed-figures | **USE: performance** | Timeform archive `data/raw/timeform_2015..2026.7z`: horseCode, timefigure, beaten lengths. <br>Gives debut figures, run-to-run improvement and trainer FTO by figure. <br>Refit `src/speed_figures.py` standards walk-forward. |
| Abiqb93/daily-horse-scraper | **USE: ids, entries** | FindHorses: horseCode, foalingDate, sire, dam (exact foaling year). <br>Dated `s3://horse-racing-daily-records/raw/{date}/race_entries/` snapshots, which show first entry and target races, pre-race. <br>`bfMarketId`. |
| tomwilson41986/equineeconomics | MAYBE: backup | `Sales/<House>/*.json` (847 sales), `date_start` per sale (approximate). <br>Use it to seed the sale calendar and fill breeze-up and HIT gaps. |
| tomwilson41986/blandfordbreeze | MAYBE | Schema has real `sale_date_start` and consignor; whether the DB is populated is unknown. Check before relying on it. |
| tomwilson41986/dailybreezeupemail | MAYBE | 2026 Breeze Rating and Precocity sheet; exact sale dates in Racing Post URLs (current year only). |
| tomwilson41986/dailysectionalreports | MAYBE: code | `src/elite.py build_careers` (debut rating, improvement). <br>Sectionals cover only Apr-Nov 2026, too short to train on. <br>Snapshot study tables are priors only, never features. |
| tomwilson41986/nz_trial_figures | USE: method | Trainer adjustment (`compute_trainer_adjustments`: K=200 shrink, ±5 lb cap, 4-season window). <br>Template for "does this yard educate or win first time out". |
| tomwilson41986/pacemaps | MAYBE: code | `core/comments.py` comment parser: greenness and run-style for debut runs. |
| tomwilson41986/horsesintraining | MAYBE: code | `src/hit/metrics.py`. No UK/IE prices and no list of unraced horses by trainer. |
| tomwilson41986/deeppedigrees | MAYBE, low | Stud-fee scraper: sire fee at covering as a quality signal. |
| tomwilson41986/wiki | Design only | `quant-trading/raw/specs/2026-11-11-r2quant-frontier-build-prompt-v2.md` §17.1: cold-start priors for debutants. <br>Medium posts to ingest: First Season Sires 2024, Age of Foals, 2024 Pinhooking. |
| tomwilson41986/winchell_ea_ratings | Method | Leave-one-sale-out validation for sales features. US data only. |
| japanracefillies, usracingresultsdb, ultra-analytics, breezeupanalytics, wathnanracing, behaviouralmachines, gkpro, blandfordautomation (empty) | NOT USEFUL | Non-UK/IE data or unrelated work. |
| fab, showjumping, thursoltd, ecl_sportsdata | Not assessed | Access declined. |
| winchell-analytics, winchellanalytics | Not assessed | Could not be read (winchellanalytics looks empty). |

**Gap:** no source holds exact sale dates historically. Days since sale comes from a hand-built sale calendar `juvenile/sale_calendar.csv` (sale_key, year, start, end, source). It is seeded from equineeconomics `date_start`, the Tattersalls month constants and the house websites, each row with its source; anything unverified stays NaN.

## Design

### Universe
- Races where every runner is aged 2: `race_restrictions_age` is 2yo-only, falling back to all `horse_age == 2`.
- UK/IE, Flat and AW, from 2015 to match the sales coverage.
- The whole race is scored, because the book is normalised per race.

### Model
- Full Ashcroft cached matrix, plus four new drop-in blocks, with LightGBM on log(BFSP) trained on 2yo races only.
- Three arms against the baseline. All share the same folds (`evaluated_folds`) and are scored on the same 2yo rows:
  - **A0 (baseline):** the full model as served, scored on 2yo races.
  - **A1:** full features, trained on 2yo races only.
  - **A2:** A1 plus the 2yo blocks.
  - **A3:** all races, with the 2yo blocks and 2yo rows up-weighted. This tests whether pooling beats subsetting.
- Breakdowns: FTO, second run, exposed (3+ runs); maiden/novice, auction/median, nursery, Listed/Group; month.

### New feature blocks (in `model/blocks/`, prefixed, all as-of earlier days only)
1. **`juv_sales` (`js_`)**
   - Price:
     - log price in GBP for the last sale and for each stage (foal, yearling, breeze-up, HIT);
     - price z-score within the sale-year and within the sire's crop;
     - sale tier and company.
   - Sale history:
     - RNA or unsold flag;
     - pinhook (resold) and its multiple.
   - Days since the last sale, and days since the breeze-up. Dates come from the sale calendar. Unknown dates stay NaN and are never guessed.
   - Breeze-up figures from the yearlingsales benchmark sheet: overall, 1f and 2f times against the sale's own average, stride length, and gallop-out. Sire breeze averages and the precocity score sit alongside.
   - Vendor record: the vendor's earlier graduates' 2yo lbsc, A/E against BSP and FTO win rate, shrunk.
   - Buyer record: the same figures for the buyer's horses.
   - Price within today's race (rank, share).
   - Price against the trainer's usual 2yo purchase price, for a cheap horse in a dear yard.
   - **Leak rule:** a lot counts only if its sale date is before the race day. This matters most for breeze-ups and HIT sales held in-season.
2. **`juv_trainer` (`jt_`)**
   - Trainer's 2yo record by lbsc, nfp and A/E against BSP, and the same for FTO only.
   - Market's FTO view against the FTO result.
   - Actual improvement for the trainer's 2yos from run 1 to run 2 and from run 2 to run 3, in race-centred lbsc, shrunk.
   - Trainer x race subtype A/E (target races).
   - Trainer x track 2yo A/E, plus the debut-track signal: the share of the trainer's debutants started at this track, and how they did there.
   - Trainer-jockey 2yo combo A/E and lbsc, and a jockey-upgrade flag for debutants.
   - Trainer's usual 2yo debut month against this horse's.
   - Educate-or-win effect: the yard's debut run against its own second run, shrunk the nz_trial_figures way (K, cap, rolling seasons).
   - The same figures on the Timeform timefigure scale. These sit beside the lbsc, which stays the primary outcome.
3. **`juv_track` (`jk_`)**
   - Per track x distance band x race subtype:
     - FTO win rate;
     - FTO share of winners;
     - FTO A/E against BSP;
     - FTO lbsc against exposed runners.
   - All of the above shrunk into one debut-winnable index, which marks the tracks where it is possible or not to win first time out.
   - Track x early season (Mar-May against later).
4. **`juv_race` (`jr_`)**
   - Subtype parsed from `race_name`: maiden, novice, auction, median, sales race, conditions, nursery, Listed, Group.
   - Number and share of debutants; field exposure.
   - Price restriction (auction or median) against the horse's own sale price.

### Matching and data quality (sales to runners)
- Key: normalised dam + sire + foaling year, as in `runners.mjs`. Ambiguous matches are dropped and counted, never guessed.
- The foaling year comes from FindHorses `foalingDate` where it exists, else the race year minus 2.
- For breeze-up lots the foaling year is the sale year minus 2.
- Timeform rows join on horseCode, with a name+date+course bridge to `race_results`.
- Report per year:
  - 2yo runners in and matched;
  - by sale type;
  - duplicates;
  - nulls in key fields;
  - sale date coverage.

## Steps
0. **Data access, read-only.** Nothing is written to any other repo, DB or backend.
   - `sale_lots`: the backend's public GET `/api/sales/*` routes, or a nightly mirror to S3. The POST routes (fetch, import, seed, rebuild) are never called. Owner choice: a read-only MySQL user stored as GitHub secrets, or the seed files plus the API.
   - The seed parts and the breeze sheet: read through `gh api` with a read token.
   - Timeform archive: `racing-speed-figures/data/raw/*.7z`.
   - FindHorses and entries: the daily-horse-scraper S3 bucket (needs read keys for `horse-racing-daily-records`).
1. **Extract.** `juvenile/sources/` holds one module per source: `sale_lots.py`, `breeze.py`, `timeform.py`, `findhorses.py`, `entries.py`. Each fingerprints its input and logs rows in/out per sale-year or season, then writes Parquet. `juvenile/sale_calendar.csv` holds the sale dates with a source column.
2. **Matching:** `juvenile/match.py` matches lots to 2yo runners and writes a coverage report to `reports/juvenile/sales_coverage.json`.
3. **Pre-register** each arm and block test in `reports/research_ledger.jsonl` before it runs: question, design, reading, trials counted.
4. **Blocks:** build the four blocks with `scripts/new_block.py` and pass `pytest tests/test_feature_blocks.py -k juv` (the automatic lag, scramble and card tests). Add unit tests for matching, the sale-date cut and subtype parsing.
5. **Single-feature screens:** score on the race-centred lbsc first, with nfp beside it (the rule from 18 Nov), restricted to 2yo races. This answers "which tracks can be won at FTO", and gives each trainer's improvement figure, with intervals.
6. **Walk-forward arms A0-A3:**
   - `juvenile/evaluate.py` wraps `evaluate_oos` with a 2yo row filter (copying `train_code`) and adds `horse_age_num` and `career_runs` to the output.
   - Comparison through `compare_oos_runs.paired`, `skill`, `concordance` and `decide`, plus a 2yo `by_code`-style breakdown.
7. **Betting read (still research):**
   - Model-plus-market value against the morning VWAP and the BSP on held-out folds.
   - CLV reported with `scripts/clv_betfair.py`.
   - Flat-stake ROI with race-bootstrap intervals.
   - Deflated Sharpe with every trial counted (`research/overfit.dsr_check`).
8. **Report:** `reports/juvenile_model.md`, racing² branded. Every number cites its file or query, and missing data says "no data found".

## Constraints
- Nothing in `live-trade.yml`, `auto_trade.py`, `trading/`, the served model or `PRODUCTION_BLOCKS` changes. New code lives in `juvenile/`, and the blocks are research-only.
- Nothing new is pinned in `requirements.txt`. Any MySQL client is pinned in `juvenile/requirements.txt`.
- No real or paper bets, and no desk registry entry, until the owner asks.

## Verification
- `pytest tests/test_feature_blocks.py -k juv` and `pytest tests/test_juvenile_*.py` pass.
- `pytest tests/test_workflow_guards.py tests/test_desk.py` still pass.
- Coverage report shows rows in/out, match rate by year and sale type, dropped ambiguous matches, nulls and date range.
- `python -m juvenile.evaluate --arms A0,A1,A2,A3 --feature-cache .feature_cache` gives held-out paired BFSP error, Brier skill and concordance for each arm against A0, with `decide()` output and the deflated Sharpe on the betting read. Nothing is evaluated on training folds.
