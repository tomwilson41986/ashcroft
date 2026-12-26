# The US thoroughbred model

The owner's ask, 2 Dec 2026: "track these picks and build a US Betting Model using all of our data and existing
infrastructure", ashcroft, Blandford, the horse backend, the horse scraper and every relevant repository. The UK/IE
approach (market-blind metrics, walk-forward model, the closing-price model, backs at an early price laid at the SP)
rebuilt for US racing in its own package and jobs, like `au/`. The live UK/IE system is never changed for it
(CLAUDE.md, Rules; `tests/test_workflow_guards.py`): this package imports the UK/IE and AU code and never edits it.

Evidence before this: `reports/all_markets_priorities.md` (3 Oct 2026) dropped US win markets as too thin for a
GBP250-to-win rule; `reports/other_markets_and_stakes_1002.md` put a US runner's traded money at a few hundred pounds.
So the first gate is liquidity, at stakes far below the UK trader's.

## Stages and gates

Each gate is pass/fail. A fail stops the work, and the next stage costs nothing until the gate is passed.

| Stage | Who | What | Gate |
|---|---|---|---|
| 1. Data | Claude | BSP targets and the liquidity report from the US price files in our archive (`us/data.py`, workflow `us-data.yml`); joins with the US form we hold (below), with row counts | **A**: enough money trades before the off at a stake the owner names (the liquidity report, by track and price band) |
| 2. Paper tracking | Claude | Every pick of the HRN contest lines (winchell_ea_ratings `contests/`) scored at the BSP with commission, settled by the price files: profit, strike rate, CLV against the morning line | **B**: a line's paper return beats the BSP's own after commission over a period fixed before it is read |
| 3. Model | Claude | A walk-forward win model on the US form (morning line, speed figures, trainer and jockey records, HRN rank and reports, Beyers and sires) scored against the BSP, leak-tested | **C**: held-out error against the BSP beats the market-only model by a threshold the owner approves before it is read |
| 4. Books | Claude | US WIN books recorded on a runner free in US hours (a second runner, like `au-night`); the UK runner is the live trader's until 21:35 UK | **D**: stakes the owner names fill before the off |
| 5. Paper trading, then live | Claude, owner's go | Paper trading on the recorded books; live only with the owner's approval of stakes and limits, through `desk/` | Owner approves |

## The US data we hold (outside this repository)

| Source | Where | What |
|---|---|---|
| Betfair price files, USA win | `s3://$CAPTURE_BUCKET/betfair_prices_raw/` (this repo's archive) | BSP, result, matched money per runner, from 2018 |
| HRN Power Picks, Pro Reports, contest lines | `winchell_ea_ratings` `contests/` | HRN rank, score and lead; pace, post bias, first-timer ratings; our scored lines from 15 Nov 2026 |
| HRN entries and results feed | `winchell_ea_ratings` `contests/data/morning_lines.sqlite` | Morning line, last speed figure, trainer, jockey, sire, results and exotics, every HRN track from 18 Nov 2026 |
| DRF results archive | `usracingresultsdb` `data/drf_results.sqlite` | 10,988 races, 63 tracks, 14 Jun - 14 Sep 2026: Beyers, fractions, connections, claims, payoffs |
| Pedigree and sales | `HorseRacesBackend` | Sire and dam records (first-time starters) |
| Blandford sectionals, the horse scraper | this repo `blandford_*`, `daily-horse-scraper` | GB/IE only: not used for US races |

## What is here

- `config.py`: the jurisdiction's settings (price-file market, country codes, store keys, race times in UK hours,
  race-type families, US distance units), the commission rate (`COMMISSION_US`) and the bettor's switches.
- `data.py`: `--markets` lists the archived markets that look American; `--build` writes the BSP targets and the
  liquidity report to `s3://$CAPTURE_BUCKET/sources/us/` (workflow `us-data.yml`, daily).
- `model.py`, `morning_check.py`, `hrn_feed.py`, `hrn_parse.py`, `hrn_join.py`: the walk-forward BSP forecast (M0
  from Betfair's own history, M2 with HRN's morning line) and the HRN entries feed (`us-model.yml`, `us-hrn.yml`).
- `ml2026.py`: the morning line beside the BSP on the HRN months held, through `benter.py`; with `model.py`'s
  date-split read of M2 it runs once each from a manual dispatch of `us-ml2026.yml` (a push is a join count only).
- `power_picks.py`, `power_picks_parse.py`: the nightly HRN Power Picks download and the day's picks file for the
  bettor: entry 1 (line B) and entry 2 (line D), one row a horse a race (`us-power-picks.yml`).
- `stream_record.py`: the US Exchange Stream recorder (`us-stream.yml`, read-only), from 3 Dec 2026.
- `bettor.py`: the picks on Betfair (below).
- `backtest_picks.py`, `review_day.py`, `lay_study.py`: the picks at the BSP, a stream day read back, and laying at
  the BSP on Betfair's history (`us-picks-backtest.yml`, `us-review.yml`, `us-lay-study.yml`).
- `maker_tape.py`: a GBP2 back resting at the best lay from 5 minutes out to the turn, replayed on the stream tape
  with a queue-aware fill (`us-maker-tape.yml`, manual dispatch; ledger us-maker-tape-1217). No order route.
- `review_diag.py`: the read-only diagnostics of the US review of 17 Dec 2026 (`us-review-diag.yml`, manual dispatch;
  ledger `us-review-diag-1217`): the Tom model by fold, name clashes, picks against bets, the market census, the
  forecast against its replay. S3 read, never written; no Betfair.
- `benter.py`: the model-plus-market test (below).
- `hrn_cramer_model.py`: the HRN + Cramer win model, frozen in `hrn_cramer_model_1209.json` (ledger
  `us-hrn-cramer-model-1209`; `reports/us_hrn_cramer_model_1209.md`): a two-stage conditional logit on the morning
  line, the morning page's speed figure, Power Picks and Cramer's PSR, no price. `predict --day D` writes p_hc a runner.
- `latebook.py`: the last traded price before the off in the Betfair Historic BASIC bundle, against the BSP and
  beside M0 (below).
- `settle.py`, `gate.py`: how a bet is settled and what a pass is (below).
- `tom_model.py`, `compare_hrn_cramer_tom.py`: the Tom US Model (members on M0 plus the blocks, ensemble, calibration,
  Benter stage; p_tom_blind, p_tom, and p_combo with HRN + Cramer) and its three-way comparison with the HRN + Cramer
  model (`us-tom-model.yml`; ledger `us-tom-model-1209`, `us-compare-hc-tom-1209`; reports/us_tom_model_1209.md).

## The bettor (us/bettor.py), as the code stands on 26 Dec 2026

**On paper from 27 Dec 2026** (the owner, 26 Dec 2026: "fix all the findings and implement recommendations"; the
recommendation was to stop its real bets). `us-stream.yml` never gives it `--live` and sets `US_LIVE` to `no`,
whatever the repository variable says; the code sends a real order only with both. Its real bets lost: 880 settled
3-23 Dec at -GBP286.51 before commission (the settle lines of us-stream runs 47347662295 to 51598203745), and the 653
of 3-16 Dec had a CLV of -3.62% (95% -5.31 to -1.89; `reports/us_racing_review_1217.md` section 3). The recorder, the
settle of the day before (and of the one before that, if not settled yet) and every record below carry on. The way back is in the header of `us-stream.yml` and in
`desk/strategies/horse_racing/horse-us-picks.json` (`on_paper`), its registration. No edge is claimed for it.

- The bet: a back of GBP2 (`STAKE`, the owner, 5 Dec 2026; GBP5 on 3-4 Dec) on each pick in the race's WIN market,
  decided at the first book seen inside 2 minutes of the scheduled off (`TAKE_MINUTES`).
- `US_ORDER_MODE` unset or `take` (the default): a LIMIT back at the best back once it holds the stake, any part
  unmatched at the turn in play lapsed (`LIMIT_PERSISTENCE`, 7 Dec; taken at the BSP until then); with no price
  holding the stake by 1 minute out, the whole bet at the BSP.
- `US_ORDER_MODE=sp`: the whole stake at the BSP (one MARKET_ON_CLOSE back). Not verified live.
- No bet where the best back or Betfair's near SP is over 30-1 (`cap_ok`, `MAX_EARLY_PRICE` 31.0). The far SP counted
  too from 7 to 24 Dec (the owner: "Drop far SP"); it is still logged. In `sp` mode a horse with no back price to hold
  the cap against is not bet.
- The limits: every order passes `desk/risk.py`'s kernel (`us/guard.py`) at the owner's limits of 17 Dec in
  `horse-us-picks.json`: GBP4 worst case a market, GBP120 a day (every bet sent counts as lost until it is settled, so
  60 bets of GBP2), no bet on a book over 30 seconds old; no funds floor is set. The bettor's own day cap is unset
  (`MAX_DAY_STAKE` None, the owner, 3 Dec: "no cap"): beside the owner's limits, the ceiling is the number of bets the
  picks allow. The paper bets keep the same limits.
- Every ledger line carries the book as the bet was decided: best back and lay with their sizes, the top three
  levels each side, the runner's and the market's matched money, the near and far SP, and the best back when the horse
  was first seen inside 2 minutes. Each line is read back from the store.
- One order reference a bet (`usp-`), read back from Betfair before placing, so a restart does not bet twice; an order
  whose reply is lost is looked up under it (`us/reconcile.py`) and never sent again. The S3 objects `us/STOP` and
  `trading/STOP` stop new bets, paper ones too.
- The picks file is waited for and read again every 10 minutes: a track posted late is added, no pick is changed.
- `US_BETTOR_HARDEN` (unset: on for paper, off for live): decisions restored from the ledger after a restart, the
  catalogue read again every 300 seconds, the loop kept until every pick's market is off (or `--until`).
- The PLACE leg. The code still looks for a PLACE market on the pick's race and would back it the same way. Betfair
  has listed none on any US day we hold: the 3 Dec 2026 catalogue has 74 WIN markets and no PLACE market (run
  47317662083), and every `usaplace` price file for 15 Nov - 1 Dec 2026 has 0 rows (ledger `us-picks-bsp-1202`). In
  practice every bet is a WIN bet.

Its files, under `s3://$CAPTURE_BUCKET/sources/us/bets/`: real and paper bets never share a ledger.

| File | Holds |
|---|---|
| `<day>.jsonl` | the real bets, a line a decision; none is written from 27 Dec 2026 while it is on paper |
| `<day>_paper.jsonl` | the paper bets, the same line with `live` false and the status `PAPER` |
| `<day>_unbet.json`, `<day>_paper_unbet.json` | every matched pick left with no WIN bet, and why |
| `<day>_settled.json`, `<day>_bets_bsp.csv` | `--settle`, the day after: Betfair's settled record of the real bets under `usp-`, and each with its BSP. On a day with no real bets, 0 settled and an empty file |
| `<day>_decisions_bsp.csv` | `--settle`: both ledgers, told apart by the column `ledger` (`live` or `paper`), each decision beside its BSP |

`--settle` needs neither `--live` nor `US_LIVE`: it reads the live ledger and Betfair's record, so real bets are
settled after a switch to paper. Paper bets have a BSP there and no profit: nothing here settles them against a result.
`us/commission_check_us.py`, `us/sp_verify.py` and `us/programme_check.py` read the real bets only; `us/review_diag.py`
reads both ledgers and counts them apart. `us/review/bets_<day>.csv`, which `us/review_day.py` calls our bets, is made
by hand from a night's log: real bets only, so a paper day has none.

## Commission and settlement (us/config.py, us/settle.py)

`COMMISSION_US` is 2%, the account's rate on US markets, confirmed on 10 Dec 2026 from its settled bets
(us-execution-check.yml run 48525682868, `us/commission_check_us.py`: 461 bets on 308 markets, 104 charged, every
charged market's interval meets in [0.02, 0.02006]; ledger `us-commission-1203`). From 4 to 10 Dec 2026 the working
figure was an unconfirmed 5%: it is kept as `COMMISSION_US_UNCONFIRMED`, shown beside the 2%
(`COMMISSIONS_SHOWN`), and still used by the two reads registered and read at it (`us-tom-earlyprice-1209`,
`us-lay-bsp-1204`), whose figures stand. `COMMISSION_US_EARLIER` is the 2% of the first reads. `tests/test_workflow_guards.py` fails if a literal
rate appears in any other `us/*.py` file.

Betfair charges commission on a market's net winnings, not on each winning bet. `us/settle.py` settles a set of bets
market by market and day by day; `us/review_day.py` and `us/backtest_picks.py` use it for our own bets, because two
of our picks often run in one race. Discounts and the Expert Fee are not modelled.

## The gate (us/gate.py)

A pass needs the deflated Sharpe at 0.95 or more on at least 30 days of settled daily P&L, with every US trial
counted (`research/overfit.py`, imported unchanged). The count on 4 Dec 2026 is 286: 136 rules in the ledger's `us-`
lines and the 150 pick-rule variants searched to choose lines B and D (winchell_ea_ratings
`contests/scripts/eval_pick_rules.py`). `python -m us.gate --count` prints it. Nothing has been put through the gate
yet: no US rule has 30 days of settled P&L.

## Where each stage stands (4 Dec 2026; stage 5 and the BSP against the taken price, 26 Dec 2026)

Every figure is from `reports/research_ledger.jsonl`, under the tag given, or the run or report named.

| Stage | Stands | Source |
|---|---|---|
| 1. Data | Run daily. 2,328,320 runners with a BSP and a result, 18 Sep 2012 to 2 Dec 2026. Gate A (liquidity at a stake the owner names) has not been read | `us-lay-bsp-1204`, run 47308970259 |
| 2. Picks at the BSP | Descriptive only: 617 of 1,240 picks matched (15-30 Nov 2026), 524 at meetings Betfair did not list. No line passes anything | `us-picks-bsp-1202`, run 46844319864 |
| 3. Model | M0's error against the BSP is 0.7235 (last-run baseline 0.8564); its blend with the BSP gains 0.09 millinats a race, no tradable edge. M1 is void (MORNINGWAP is not a pre-off price). The year-split M2 read was closed unread (the HRN archive starts 6 Feb 2026). On the months held: M2's p_norm-weighted error on 7,767 HRN-covered races of Aug-Nov 2026 is 0.3966 against 0.5600 for M0 and 0.4148 for the morning line alone (pass); beside the BSP the line's coefficient is -0.10 (fail: no second opinion at the BSP) | `us-bsp-model-1202`, `us-morningwap-check-1202`, `us-bsp-m2-hrn-1202`, `us-m2-2026-1205`, `us-ml-benter-1205` |
| 4. Books | The stream is recorded from 3 Dec 2026. That night 61 of 74 markets ended CLOSED with a BSP and a winner | `us-b2l-stream-1203` diagnostic, run 47317662083 |
| 5. Trading | On paper from 27 Dec 2026. The picks were bet with real money 3-26 Dec, at GBP5 on 3-4 Dec and GBP2 from 5 Dec: 880 bets settled to 23 Dec at -GBP286.51 before commission; CLV -3.62% (95% -5.31 to -1.89) on the 653 of 3-16 Dec | us-stream runs 47347662295 to 51598203745; `reports/us_racing_review_1217.md` section 3 |
| Lay at the BSP | Fail: no cell of 103 is a candidate at 5% | `us-lay-bsp-1204` result, run 47308970259 |
| BSP against the taken price | Registered, forward, 30 days with bets from 5 Dec 2026, read once after the 30th; it reads the live and the paper ledger, so it carries on while the bettor is on paper. Not read as registered, but its rule of no interim look was broken (the day reviews and the review of 17 Dec) | `us-sp-vs-take-1205`; `reports/us_racing_review_1217.md` section 5 |

## The Benter test (us/benter.py)

The one gate that defines an edge: a conditional logit of the winner on log BSP chance plus one candidate block,
fitted on one fold and scored on the next, read as the change in the winners' log loss per race with a 90% race
bootstrap. Only whitelisted columns enter the fit, the join reads no result, and a read needs its registration
in `reports/research_ledger.jsonl` and runs once. Candidates live in `us/benter_inputs/` (README there);
`us/track_map.csv` maps DRF track codes to Betfair's track names. Workflow `us-benter.yml`: `join-only` on a push,
`read` for the one registered run.

First read, `us-benter-drf-v2` (4 Dec 2026, run 47319600756): the DRF form model's chance beside the BSP.
Underpowered as registered (2,117 scored races, minimum 2,500). Beta alone 0.9677, the model's weight -0.1167
(se 0.076), delta log loss -0.000121 a race (90% -0.001444 to +0.001214). 4,080 of 7,149 races joined whole
(57.1%): Betfair listed 26 of the 53 DRF tracks in 15 Jul - 14 Sep 2026. Reports in `reports/us_benter/`.

## The forward panel (us/panel.py)

One row a Betfair runner for every US race where we hold HRN Power Picks: rank dummies, the score's z within the
four, the lead, and Cramer's Projected Speed Rating over the whole field where a Cramer file is held. A card is used
only when its file was held before first post, and the builder reads no price and no result. Workflow
`us-panel.yml` builds it daily to `sources/us/panel/<date>.parquet` and prints counts only. The two blocks are
registered as `us-benter-hrn-psr-1205`: block `hrn` is read once at 2,000 joined forward races (cards from 5 Dec
2026), block `psr` once at 3,000; nothing is read before. History for the join-rate check: `us/panel_inputs/`.

Cramer PDFs arrive by hand. `python -m us.cramer_parse <folder> --store` parses a folder of
`<TRACK>_<YYYY-MM-DD>_full_pp.pdf` files and archives them to `sources/us/cramer/raw/<date>/` and
`sources/us/cramer/parsed/<date>.csv`, each row stamped with the time its file was first stored. No fetcher is
built. `us/power_picks.py` now writes the same first-stored stamp (`fetched_at_utc`) into its parsed table; the
picks file the bettor reads is unchanged.

## Thoroughbreds only, one name a track (`us/breed.py`, 4 Dec 2026)

The targets hold harness and quarter-horse racing: `us/data.py` drops harness on the race name, and Betfair writes
the breed in the track name ("Meadow (Harness)", "Remp (Qh)"). It also writes one track several ways ("Charlt",
"Charles Town"). `us/breed.py` is a filter a reader applies when asked; the stored targets are not changed.

- `--thoroughbred-only` on `us/model.py` and `us/lay_study.py` (off by default) drops the rows below and renames
  each merged spelling before anything else reads the table. `us/score.py --compare` sets such a run beside the
  stored baseline on the rows they share.
- `us/track_canon.csv` (every spelling, its canonical name, its breed, the evidence) and `us/breed_distance.csv`
  (short races by spelling and distance band) are written by `python -m us.breed --evidence` (workflow `us-breed.yml`, read-only) from
  `us/track_canon_proposed.csv`, the by-eye reading. A merge needs an unambiguous abbreviation or shared runners.

Rows of the targets of 18 Sep 2012 to 2 Dec 2026 (2,378,661; us-breed.yml run 47338651399,
`reports/us_breed/us_breed_evidence_run47338651399.json`):

| Dropped, by reason | rows |
|---|---:|
| harness: the track name carries (Harness) | 121,218 |
| harness: the word Harness without brackets | 740 |
| harness: an unmarked spelling proved on shared runners (9 spellings) | 2,514 |
| quarter horse: the track name carries (Qh) | 26,700 |
| quarter horse: an unmarked short race, proved on shared runners (29 spelling and band cells, 17 spellings) | 46,385 |
| kept | 2,181,104 |

97 spellings are merged into another name (1,171,178 rows renamed); 161 kept spellings become 65 names. Left as
Betfair wrote them: "Sunp" (fits Sunland Park and Sunray Park), "Sunrp", "Turf", "Indiana". Not removed: the
unmarked "Meadow" (803 of its runners' 3,217 nearest other runs are at harness-marked spellings: harness on some
days, thoroughbreds on others) and 17,580 rows under 850 m whose spelling and band do not reach the 90% bar (most
are 4-furlong thoroughbred races: "Charlt" 5,700; the nearest to the bar are "Deltad" 287 rows at 90% and "Turf
Paradise" 299 at 88%, both 250 to 450 m).

The registered read (ledger `us-bsp-model-tb-1205`; runs 47339125191, 47339431038 and 47344474535;
`reports/us_breed/us_compare_run47344474535.md`): on 1,393,572 thoroughbred runners in 184,777 races, 2018 to
30 Nov 2026, M0 refitted with the filter scores 0.5597 against the stored M0's 0.5615 on the MAE of log chance
weighted by the BSP chance, a difference of -0.0018 (90% -0.0019 to -0.0017). It passes, and it is small. The
flag stays off until the targets are rebuilt with the filter in a later change.
## The late book in the BASIC bundle (us/latebook.py)

The owner's Betfair Historic BASIC bundle holds the last traded price of every US WIN runner 60, 15 and 1 minute
before the scheduled off (the tables `au/historic.py` parsed), with no size, no offer and no time of the trade.
`latebook.py` builds one row a runner with those prices, their age (read from the bundle, the `au/staleness.py`
pass), the BSP, the result and M0's stored out-of-sample chance. Workflow `us-latebook.yml`: `step1` (descriptive,
no result read) on a push, `read` on a manual dispatch, once. S3 read-only.

Read `us-latebook-1205` (4 Dec 2026, run 47344315927), 27,425 scored races at T-1: beside the last traded price M0
improves the BSP forecast by 0.0005 of log chance (a pass by its rule, 0.26% of the price's error) and adds nothing
on the winner (coefficient -0.014, se 0.012: a fail). A last traded price is not a takeable price; nothing is bet
on this. Report `reports/us_latebook_1205.md`, run files in `reports/us_latebook/`.
## The HRN form block (us/form_history.py, us/form_features.py, us/form_read.py)

One row a starter from HRN's results, the card and the page headers; ten columns a runner from results dated
strictly before its race (last speed figure and best of three as z scores, days since, runs, last finish, surface
and distance switches, shrunk trainer and jockey win rates). Workflow `us-hrnform.yml`: a push runs the tests and a
counts-only build report with the scramble-a-day leak check; the read runs once from a dispatch.

Read once, `us-benter-hrnform-1205` (4 Dec 2026, run 47348315647): fail. Fitted on 7,170 races of 1 May - 31 Aug
2026 and scored on 5,846 of 1 Sep - 30 Nov, the block makes the winners' log loss 0.000447 a race worse beside the
BSP (90% -0.000441 to +0.001318); beta alone 0.9959. 17,695 of 20,014 Betfair races joined whole (88.4%; 99.9% at
tracks with an HRN slug). December 2026 onward is unread. Report: `reports/us_hrnform/us-benter-hrnform-1205.md`.
